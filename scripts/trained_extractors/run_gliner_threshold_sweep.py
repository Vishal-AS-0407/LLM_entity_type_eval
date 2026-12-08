"""
GLiNER confidence-threshold sensitivity on SciERC.

Fairness check for the central claim: is GLiNER's recall collapse on non-canonical
SciERC types (Material / OtherScientificTerm / Generic) an artifact of the 0.4
confidence threshold, or does it persist across the operating range? Sweeping the
threshold down raises recall for any detector; if the collapse survives, the
schema-coverage explanation stands.

CPU only. Usage: python run_gliner_threshold_sweep.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from baselines.gliner_baseline import GLiNERBaseline
from evaluation.ner_metrics import NERMetrics
from run_per_type_eval import compute_per_type_f1

logging.getLogger().setLevel(logging.ERROR)

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


def micro(nm, preds, gts, mode="fuzzy"):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def main():
    c = get_config()
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:100]
    gt_names = [[e.name for e in doc.entities_gt] for doc in docs]
    gt_typed = [(e.name, e.type) for doc in docs for e in doc.entities_gt]
    nm = NERMetrics()

    out = {}
    for th in THRESHOLDS:
        g = GLiNERBaseline(dataset="scierc", threshold=th)
        preds, typed = [], []
        for doc in docs:
            ents = g.extract_entities(doc.text)
            preds.append([n for n, _ in ents])
            typed.extend(ents)
        overall = micro(nm, preds, gt_names, "fuzzy")
        per_type = compute_per_type_f1(typed, gt_typed)
        out[str(th)] = {
            "n_predicted": len(typed),
            "overall_fuzzy": overall,
            "per_type": {k: {kk: v[kk] for kk in ("precision", "recall", "f1", "gt_count", "pred_count")}
                         for k, v in per_type.items()},
        }
        nc = ["material", "otherscientificterm", "generic"]
        msg = "  ".join(
            f"{t[:8]}:R={per_type.get(t, {}).get('recall', 0):.3f}/F1={per_type.get(t, {}).get('f1', 0):.3f}"
            for t in nc)
        print(f"th={th}: n_pred={len(typed):4d} overallF1={overall['f1']:.3f} "
              f"(P={overall['precision']:.3f} R={overall['recall']:.3f}) | non-canonical {msg}")

    path = c.results_dir / "scierc" / "gliner_threshold_sweep.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {path.name}")


if __name__ == "__main__":
    main()
