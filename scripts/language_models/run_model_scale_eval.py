"""
Model-scale study on SciERC: score every extraction variant under identical protocols.

Purpose: separate what the *framework* contributes from what raw model scale
contributes. If ontology-aligned prompting still beats a trained zero-shot NER model
when the backbone shrinks from 117B to 8B, the advantage cannot be attributed to
proprietary scale alone.

Protocols (identical code for every system):
  exact / fuzzy(80) / lenient  on entity strings, plus
  type-aware  (string fuzzy>=80 AND canonical type match) -- what a typed KG needs.

CPU only, reads cached extractions. Usage: python run_model_scale_eval.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import glob
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from rapidfuzz import fuzz

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics
from run_per_type_eval import canon_type

np.random.seed(42)

# Approximate active/total parameter counts for the scale narrative.
MODEL_META = {
    "gpt-oss-120b": ("gpt-oss-120b (open)", "117B total / 5.1B active"),
    "gpt-oss-20b": ("gpt-oss-20b (open)", "21B total / 3.6B active"),
    "llama-3.1-8b-instruct": ("Llama-3.1-8B-Instruct (open)", "8B dense"),
}


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def _typed_counts(pred_pairs, gt_pairs, thresh=80):
    """Greedy one-to-one typed matching within a single document."""
    used, tp = set(), 0
    for pname, ptype in pred_pairs:
        best, bi = 0, -1
        pc = canon_type(ptype)
        for i, (gname, gtype) in enumerate(gt_pairs):
            if i in used or pc != canon_type(gtype):
                continue
            s = fuzz.ratio(pname.lower().strip(), gname.lower().strip())
            if s > best:
                best, bi = s, i
        if best >= thresh and bi >= 0:
            used.add(bi); tp += 1
    return tp, len(pred_pairs) - tp, len(gt_pairs) - tp


def typed_score(pred_by_doc, gt_by_doc, thresh=80):
    """Type-aware F1, matched WITHIN each document and then micro-averaged.

    This previously pooled every document into one block before matching, which lets a
    prediction from one document be credited against gold in another and inflates the
    score. The rest of the paper matches per document, so pooling here also made the
    scale table incomparable with the prompt ablation.
    """
    TP = FP = FN = 0
    for pred, gt in zip(pred_by_doc, gt_by_doc):
        tp, fp, fn = _typed_counts(pred, gt, thresh)
        TP += tp; FP += fp; FN += fn
    p = TP / (TP + FP) if TP + FP else 0.0
    r = TP / (TP + FN) if TP + FN else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    gt_pairs_by_doc = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]
    nm = NERMetrics()

    rows = []
    for path in sorted(glob.glob(str(rd / "extractions_*.json"))):
        tag = Path(path).stem.replace("extractions_", "")
        base = re.sub(r"-(low|medium|high|none)$", "", tag)
        if base not in MODEL_META:
            continue
        with open(path, encoding="utf-8") as f:
            ex = json.load(f)
        if len(ex) < len(docs):
            print(f"  (skipping {tag}: only {len(ex)}/{len(docs)} docs)")
            continue
        by_id = {e["doc_id"]: e for e in ex}
        preds = [[en["name"] for en in by_id.get(doc.doc_id, {"entities": []})["entities"]]
                 for doc in docs]
        pairs_by_doc = [[(en["name"], en.get("type", ""))
                         for en in by_id.get(doc.doc_id, {"entities": []})["entities"]]
                        for doc in docs]
        name, params = MODEL_META[base]
        eff = tag[len(base)+1:] if len(tag) > len(base) else ""
        if eff and eff != "none":
            name = f"{name} [{eff}]"
        rows.append({
            "tag": tag, "model": name, "params": params,
            "n_pred": sum(len(p) for p in preds),
            "exact": micro(nm, preds, gts, "exact"),
            "fuzzy": micro(nm, preds, gts, "fuzzy"),
            "lenient": micro(nm, preds, gts, "contains"),
            "typed": typed_score(pairs_by_doc, gt_pairs_by_doc),
        })

    # GLiNER reference (cached predictions; no types stored -> name-only protocols)
    gl_path = rd / "preds_gliner_scierc.json"
    if gl_path.exists():
        with open(gl_path, encoding="utf-8") as f:
            gl = json.load(f)
        rows.append({"tag": "gliner", "model": "GLiNER-large v2.1 (trained)",
                     "params": "0.3B", "n_pred": sum(len(p) for p in gl),
                     "exact": micro(nm, gl, gts, "exact"),
                     "fuzzy": micro(nm, gl, gts, "fuzzy"),
                     "lenient": micro(nm, gl, gts, "contains"),
                     "typed": None})

    print(f"SciERC full test split: {len(docs)} docs, "
          f"{sum(len(g) for g in gt_pairs_by_doc)} GT entities\n")
    hdr = f"{'model':<30}{'params':<22}{'#pred':>7}{'exact':>8}{'fuzzy':>8}{'lenient':>9}{'typed':>8}"
    print(hdr); print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: -x["exact"]["f1"]):
        t = f"{r['typed']['f1']:.3f}" if r["typed"] else "  n/a"
        print(f"{r['model']:<30}{r['params']:<22}{r['n_pred']:>7}"
              f"{r['exact']['f1']:>8.3f}{r['fuzzy']['f1']:>8.3f}{r['lenient']['f1']:>9.3f}{t:>8}")

    with open(rd / "model_scale_eval.json", "w", encoding="utf-8") as f:
        json.dump({"n_docs": len(docs), "rows": rows}, f, indent=2)
    print("\nSaved -> model_scale_eval.json")


if __name__ == "__main__":
    main()
