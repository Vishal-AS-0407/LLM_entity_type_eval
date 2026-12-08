"""
How much does a single decoding run vary?

Every extraction number in this paper comes from one pass over the corpus at temperature
0.1. The bootstrap intervals we report resample documents, so they capture variation in
which documents were drawn, not variation in what the model returns when asked again.
Those are different quantities, and a reader is entitled to know the second one before
trusting a margin of 0.05 F1.

This re-runs SciERC extraction several times with the identical prompt and settings and
reports the spread of the resulting scores. Sampling is stochastic even at low
temperature, so repeated runs are not identical.

Resumable: each repeat writes to its own cache (extractions_<tag>_repN.jsonl) and is
skipped if already complete. Interrupting and re-running costs only the unfinished
repeats. Roughly 100 API calls per repeat.

Usage:
  python run_decoding_variance.py --repeats 3
  python run_decoding_variance.py --repeats 3 --score-only   # no API calls
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import statistics
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics
from run_model_scale_eval import typed_score

BASE_TAG = "gpt-oss-120b-medium"


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--score-only", action="store_true",
                    help="score whatever repeats already exist; make no API calls")
    args = ap.parse_args()

    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    gt_pairs = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]
    nm = NERMetrics()

    # Repeat 0 is the run already reported in the paper.
    runs = [("original", rd / f"extractions_{BASE_TAG}.json")]

    for r in range(1, args.repeats):
        suffix = f"_rep{r}"
        out_json = rd / f"extractions_{BASE_TAG}{suffix}.json"
        if not out_json.exists() and not args.score_only:
            print(f"\n=== repeat {r}: extracting (this makes ~{len(docs)} API calls) ===",
                  flush=True)
            cmd = [sys.executable, "scripts/language_models/run_extract.py", "--dataset", "scierc",
                   "--workers", "6", f"--tag-suffix={suffix}"]
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"repeat {r}: extraction exited {rc}; scoring what exists", flush=True)
        if out_json.exists():
            runs.append((f"repeat {r}", out_json))
        else:
            print(f"repeat {r}: no output, skipped", flush=True)

    # Score on documents every repeat actually returned. A single hung request would
    # otherwise be scored as an empty document in one run only, which is not decoding
    # variance but a serving failure, and would inflate the spread we are trying to
    # measure.
    loaded = []
    for name, path in runs:
        ex = json.load(open(path, encoding="utf-8"))
        by = {e["doc_id"]: e for e in ex if e.get("entities")}
        loaded.append((name, by))
    common = set.intersection(*[set(by) for _, by in loaded]) if loaded else set()
    kept = [d for d in docs if d.doc_id in common]
    dropped = len(docs) - len(kept)
    if dropped:
        print(f"\n{dropped} document(s) missing from at least one repeat; "
              f"scoring the {len(kept)} common to all.")
    gts = [[e.name for e in doc.entities_gt] for doc in kept]
    gt_pairs = [[(e.name, e.type) for e in doc.entities_gt] for doc in kept]

    rows = []
    print(f"\n{'run':<12}{'#pred':>8}{'exact':>9}{'fuzzy':>9}{'lenient':>10}{'typed':>9}")
    print("-" * 57)
    for name, by in loaded:
        preds = [[en["name"] for en in by[doc.doc_id]["entities"]] for doc in kept]
        pairs = [[(en["name"], en.get("type", "")) for en in by[doc.doc_id]["entities"]]
                 for doc in kept]
        row = {"run": name, "n_pred": sum(len(p) for p in preds),
               "exact": micro(nm, preds, gts, "exact"),
               "fuzzy": micro(nm, preds, gts, "fuzzy"),
               "lenient": micro(nm, preds, gts, "contains"),
               "typed": typed_score(pairs, gt_pairs)["f1"]}
        rows.append(row)
        print(f"{name:<12}{row['n_pred']:>8}{row['exact']:>9.4f}{row['fuzzy']:>9.4f}"
              f"{row['lenient']:>10.4f}{row['typed']:>9.4f}")

    out = {"n_runs": len(rows), "n_docs_scored": len(kept),
           "n_docs_dropped": dropped, "runs": rows, "spread": {}}
    if len(rows) > 1:
        print()
        for metric in ["exact", "fuzzy", "lenient", "typed"]:
            vals = [r[metric] for r in rows]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            out["spread"][metric] = {"mean": statistics.mean(vals), "sd": sd,
                                     "min": min(vals), "max": max(vals),
                                     "range": max(vals) - min(vals)}
            print(f"{metric:<10} mean={statistics.mean(vals):.4f}  sd={sd:.4f}  "
                  f"range={max(vals)-min(vals):.4f}")
    else:
        print("\nonly one run available; re-run without --score-only to measure spread")

    p = rd / "decoding_variance.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {p.name}")


if __name__ == "__main__":
    main()
