"""
Sweep the trained baseline's confidence threshold on DocRED.

The threshold correction was applied to SciERC and to all five CrossNER domains but not
to DocRED, and DocRED is precisely where it matters most: at the default threshold of 0.4
GLiNER's DocRED recall is 0.564, so it misses 8,519 of 19,528 gold entities while holding
precision at 0.731. A detector losing on recall is the case where lowering the threshold
helps most, and reporting our margin against the default operating point would apply the
fairness correction everywhere except where it could reduce our lead.

Runs GLiNER over the full 998-document development split at several thresholds, caches
predictions for later paired tests, and scores every threshold with the same per-document
matcher used for our own system.

CPU only, no API calls. Slow: roughly half an hour per threshold.
Usage: python run_docred_gliner_sweep.py [--thresholds 0.1,0.2,0.3]
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics

PROTOCOLS = ["exact", "fuzzy", "contains"]


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="0.1,0.2,0.3",
                    help="comma-separated; 0.4 is already cached as the default run")
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    c = get_config()
    rd = c.results_dir / "docred"
    d = load_dataset_split("docred", c.raw_dir, c.processed_dir)
    docs = d.test
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    nm = NERMetrics()

    out = {}
    # The existing default-threshold cache, so 0.4 need not be recomputed.
    default_cache = rd / "preds_gliner_docred.json"
    if default_cache.exists():
        preds = json.load(open(default_cache, encoding="utf-8"))
        out["0.4"] = {p: micro(nm, preds, gts, p) for p in PROTOCOLS}
        out["0.4"]["n_pred"] = sum(len(x) for x in preds)

    from baselines.gliner_baseline import GLiNERBaseline
    for th in ths:
        cache = rd / f"preds_gliner_docred_th{th}.json"
        if cache.exists():
            preds = json.load(open(cache, encoding="utf-8"))
        else:
            g = GLiNERBaseline(dataset="docred", threshold=th)
            preds = []
            for i, doc in enumerate(docs):
                preds.append([n for n, _ in g.extract_entities(doc.text)])
                if (i + 1) % 100 == 0:
                    print(f"  th={th}: {i+1}/{len(docs)}", flush=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(preds, f, ensure_ascii=False)
        out[str(th)] = {p: micro(nm, preds, gts, p) for p in PROTOCOLS}
        out[str(th)]["n_pred"] = sum(len(x) for x in preds)
        e = out[str(th)]["exact"]
        print(f"th={th}  n_pred={out[str(th)]['n_pred']}  "
              f"exact P={e['precision']:.4f} R={e['recall']:.4f} F1={e['f1']:.4f}", flush=True)

    print(f"\n{'threshold':<12}{'#pred':>8}{'exact F1':>11}{'fuzzy F1':>11}{'lenient F1':>12}")
    best = (None, -1.0)
    for k in sorted(out, key=float):
        v = out[k]
        print(f"{k:<12}{v['n_pred']:>8}{v['exact']['f1']:>11.4f}"
              f"{v['fuzzy']['f1']:>11.4f}{v['contains']['f1']:>12.4f}")
        if v["exact"]["f1"] > best[1]:
            best = (k, v["exact"]["f1"])
    out["best"] = {"threshold": best[0], "exact_f1": best[1]}
    print(f"\nbest exact F1 = {best[1]:.4f} at threshold {best[0]}")
    print("our pipeline scores 0.7752 exact under the identical matcher")

    p = rd / "gliner_threshold_sweep.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"Saved -> {p.name}")


if __name__ == "__main__":
    main()
