"""
Type-aware re-scoring of the prompt ablation.

The name-only protocol asks "did the system find the right string?"; it is blind to
whether the entity was given a type the target schema actually defines. Since the
deliverable here is a *typed* knowledge graph, that distinction is the whole point of
ontology alignment, so both protocols are reported side by side:

  name-only  : fuzzy(>=80) match on the entity string
  type-aware : fuzzy(>=80) match on the string AND an exact match on the canonical type

Reads the cached ablation predictions; no API calls. CPU only.

Usage: python run_prompt_ablation_typed.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rapidfuzz import fuzz

from config import get_config
from modules.data_loader import load_dataset_split
from run_per_type_eval import canon_type

CONDITIONS = ["generic_ner", "minimal_schema", "schema_aligned"]
TAG = "gpt-oss-120b-medium"
THRESH = 80


def _match_block(pred, gt, type_aware, exact):
    """Greedy one-to-one matching within a single block of (name, type) pairs."""
    gt_used = set()
    tp = 0
    for pname, ptype in pred:
        best, bi = 0, -1
        for i, (gname, gtype) in enumerate(gt):
            if i in gt_used:
                continue
            if type_aware and canon_type(ptype) != canon_type(gtype):
                continue
            a, b = pname.lower().strip(), gname.lower().strip()
            s = 100 if a == b else (0 if exact else fuzz.ratio(a, b))
            if s > best:
                best, bi = s, i
        if best >= THRESH and bi >= 0:
            gt_used.add(bi)
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def score(pred, gt, type_aware, exact=False):
    """Pooled scoring: all documents flattened into one block.

    Kept only for comparison. Pooling allows a prediction from one document to be
    credited against a gold entity in a different document, which cannot decrease the
    true-positive count and therefore inflates every pooled figure. Per-document
    scoring below is the correct unit and is what the paper reports.
    """
    tp, fp, fn = _match_block(pred, gt, type_aware, exact)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def score_per_doc(pred_by_doc, gt_by_doc, type_aware, exact=False):
    """Correct scoring: match within each document, then micro-average."""
    TP = FP = FN = 0
    for pred, gt in zip(pred_by_doc, gt_by_doc):
        tp, fp, fn = _match_block(pred, gt, type_aware, exact)
        TP += tp; FP += fp; FN += fn
    p = TP / (TP + FP) if TP + FP else 0.0
    r = TP / (TP + FN) if TP + FN else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": TP, "fp": FP, "fn": FN}


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:100]

    out = {"n_docs": len(docs), "tag": TAG, "conditions": {}}
    print(f"{'condition':<16} {'#labels':>8} {'name-only F1':>13} {'type-aware F1':>14} {'typed P':>9} {'typed R':>9}")
    print("-" * 76)
    for cond in CONDITIONS:
        path = rd / f"prompt_abl_{cond}_{TAG}.jsonl"
        if not path.exists():
            print(f"{cond}: MISSING cache")
            continue
        by_idx = {}
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            idx = int(rec["key"].split(":")[1])
            by_idx[idx] = rec["result"].get("entities", [])

        pred, gt = [], []
        pred_by_doc, gt_by_doc = [], []
        labelset = set()
        for i, doc in enumerate(docs):
            pd = [(str(n), str(t)) for n, t in by_idx.get(i, [])]
            gd = [(e.name, e.type) for e in doc.entities_gt]
            pred_by_doc.append(pd); gt_by_doc.append(gd)
            pred.extend(pd); gt.extend(gd)
            for _, t in pd:
                labelset.add(canon_type(t))

        # Correct (per-document) scoring, fuzzy and exact.
        name_only = score_per_doc(pred_by_doc, gt_by_doc, type_aware=False)
        typed = score_per_doc(pred_by_doc, gt_by_doc, type_aware=True)
        name_only_exact = score_per_doc(pred_by_doc, gt_by_doc, type_aware=False, exact=True)
        typed_exact = score_per_doc(pred_by_doc, gt_by_doc, type_aware=True, exact=True)
        # Pooled scoring retained only to quantify the inflation it causes.
        pooled_name = score(pred, gt, type_aware=False)
        pooled_typed = score(pred, gt, type_aware=True)

        out["conditions"][cond] = {
            "name_only": name_only, "type_aware": typed,
            "name_only_exact": name_only_exact, "type_aware_exact": typed_exact,
            "pooled_name_only": pooled_name, "pooled_type_aware": pooled_typed,
            "n_distinct_type_labels": len(labelset)}
        print(f"{cond:<16} {len(labelset):>8} {name_only['f1']:>13.3f} {typed['f1']:>14.3f} "
              f"{typed['precision']:>9.3f} {typed['recall']:>9.3f}"
              f"   | exact typed {typed_exact['f1']:.3f}"
              f"   | pooled {pooled_name['f1']:.3f}/{pooled_typed['f1']:.3f}")

    if "schema_aligned" in out["conditions"] and "generic_ner" in out["conditions"]:
        a = out["conditions"]["schema_aligned"]
        g = out["conditions"]["generic_ner"]
        out["deltas"] = {
            "name_only_aligned_minus_generic": a["name_only"]["f1"] - g["name_only"]["f1"],
            "type_aware_aligned_minus_generic": a["type_aware"]["f1"] - g["type_aware"]["f1"],
        }
        print(f"\nAligned - Generic:  name-only {out['deltas']['name_only_aligned_minus_generic']:+.3f}"
              f"   type-aware {out['deltas']['type_aware_aligned_minus_generic']:+.3f}")

    p = rd / "prompt_ablation_typed.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {p.name}")


if __name__ == "__main__":
    main()
