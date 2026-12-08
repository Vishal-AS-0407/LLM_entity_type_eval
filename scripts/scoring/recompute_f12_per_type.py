"""
F12 — `tab:per_type` / `fig:per_type` are pooled, while `tab:prompt_ablation`'s caption
asserts per-document matching is "used everywhere in this paper".

`run_per_type_eval.py:compute_per_type_f1` flattens all 100 documents into one block
before matching, so a prediction from one document can be credited against a gold entity
in another. `run_prompt_ablation_typed.py`'s own docstring says this "cannot decrease the
true-positive count and therefore inflates every pooled figure".

This recomputes the whole table under both conventions, for SemantiGraph (cached
`extractions.json`) and for GLiNER-large. GLiNER is reported at BOTH its default 0.4 --
the operating point the shipped table uses -- and its swept-best SciERC threshold 0.1,
since the paper's own rule is to quote the baseline at its best.

Writes `data/results/v7_f12_per_type_perdoc.json`. Overwrites nothing.

Usage: python recompute_f12_per_type.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.getLogger().setLevel(logging.ERROR)

from rapidfuzz import fuzz

from config import get_config
from modules.data_loader import load_dataset_split
from run_per_type_eval import canon_type

THRESH = 80
TYPE_KEYS = ["task", "method", "metric", "material", "otherscientificterm", "generic"]


def match_block(pred_names, gt_names):
    """The shipped inner loop of `compute_per_type_f1`, unchanged."""
    matched_gt, matched_pred = set(), set()
    for pi, p in enumerate(pred_names):
        best, bi = 0, -1
        for gi, g in enumerate(gt_names):
            if gi in matched_gt:
                continue
            s = fuzz.ratio(p, g)
            if s > best:
                best, bi = s, gi
        if best >= THRESH and bi >= 0:
            matched_gt.add(bi)
            matched_pred.add(pi)
    return len(matched_gt), len(pred_names) - len(matched_pred), \
        len(gt_names) - len(matched_gt)


def per_type(pred_by_doc, gt_by_doc, pooled):
    """pred/gt are lists (per document) of (name, type) pairs."""
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])  # tp fp fn gt_count pred_count
    blocks = ([(sum(pred_by_doc, []), sum(gt_by_doc, []))] if pooled
              else list(zip(pred_by_doc, gt_by_doc)))
    for pred, gt in blocks:
        gt_by_type, pred_by_type = defaultdict(list), defaultdict(list)
        for n, t in gt:
            gt_by_type[canon_type(t)].append(n.lower().strip())
        for n, t in pred:
            pred_by_type[canon_type(t)].append(n.lower().strip())
        for t in set(gt_by_type) | set(pred_by_type):
            tp, fp, fn = match_block(pred_by_type.get(t, []), gt_by_type.get(t, []))
            a = agg[t]
            a[0] += tp; a[1] += fp; a[2] += fn
            a[3] += len(gt_by_type.get(t, [])); a[4] += len(pred_by_type.get(t, []))
    out = {}
    for t, (tp, fp, fn, ng, npd) in agg.items():
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[t] = {"precision": p, "recall": r,
                  "f1": 2 * p * r / (p + r) if p + r else 0.0,
                  "tp": tp, "fp": fp, "fn": fn, "gt_count": ng, "pred_count": npd}
    return out


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:100]
    gt = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]

    ex = json.load(open(rd / "extractions.json", encoding="utf-8"))
    by_id = {e["doc_id"]: e for e in ex}
    assert all(doc.doc_id in by_id for doc in docs), "extractions do not cover all 100 docs"
    sg = [[(e["name"], e.get("type", "")) for e in by_id[doc.doc_id]["entities"]]
          for doc in docs]

    systems = {"SemantiGraph": sg}
    for th in ("0.4", "0.1"):
        p = rd / f"preds_gliner_typed_scierc_th{th}.json"
        raw = json.load(open(p, encoding="utf-8"))
        assert len(raw) == len(docs), f"gliner th{th}: {len(raw)} != {len(docs)}"
        systems[f"GLiNER-large@{th}"] = [[(n, t) for n, t in doc] for doc in raw]

    out = {"n_docs": len(docs), "systems": {}}
    for name, preds in systems.items():
        out["systems"][name] = {"pooled": per_type(preds, gt, True),
                                "per_document": per_type(preds, gt, False)}

    print(f"{'type':<22}{'GT':>6}", end="")
    for name in systems:
        print(f"{name+' pool':>20}{name+' perdoc':>21}", end="")
    print()
    for t in TYPE_KEYS:
        gtc = out["systems"]["SemantiGraph"]["pooled"].get(t, {}).get("gt_count", 0)
        print(f"{t:<22}{gtc:>6}", end="")
        for name in systems:
            a = out["systems"][name]["pooled"].get(t, {}).get("f1", 0.0)
            b = out["systems"][name]["per_document"].get(t, {}).get("f1", 0.0)
            print(f"{a:>20.4f}{b:>21.4f}", end="")
        print()

    p = c.results_dir / "v7_f12_per_type_perdoc.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
