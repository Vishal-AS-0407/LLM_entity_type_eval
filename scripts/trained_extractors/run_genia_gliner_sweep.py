"""
Sweep the trained baseline's confidence threshold on GENIA, and cache its predictions.

GENIA is the one benchmark in this study where our pipeline does not lead, and it is also
the only one where the baseline was never swept. Leaving it that way means the fairness
correction was applied everywhere except where it could not help us, which is not a
defensible position to publish. This closes that gap.

It also produces the artefact needed to fill the exact-match cell that Table VII reports
as "n/a": GLiNER predictions on GENIA were never cached, which is the only reason that
number was missing.

Resumable: each threshold writes its predictions to its own file and is skipped on a
re-run. Progress is printed per 250 sentences so an interrupted run can be resumed
without losing completed work. Roughly 40 minutes per threshold on CPU.

Usage:
  python run_genia_gliner_sweep.py                      # thresholds 0.1..0.5
  python run_genia_gliner_sweep.py --thresholds 0.2,0.3
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_genia_eval import load_genia_docs, GENIA_ENTITY_TYPES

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
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--max-docs", type=int, default=10**9)
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    c = get_config()
    rd = c.results_dir / "genia"
    rd.mkdir(parents=True, exist_ok=True)

    docs = load_genia_docs(max_docs=args.max_docs)
    gts = [[n for n, _ in d["entities"]] for d in docs]
    print(f"GENIA: {len(docs)} sentences, {sum(len(g) for g in gts)} GT entities", flush=True)

    nm = NERMetrics()
    out_path = rd / "gliner_threshold_sweep.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}

    from baselines.gliner_baseline import GLiNERBaseline

    for th in ths:
        key = str(th)
        cache = rd / f"preds_gliner_genia_th{th}.json"
        if cache.exists():
            preds = json.load(open(cache, encoding="utf-8"))
            print(f"th={th}: reusing cached predictions ({len(preds)} sentences)", flush=True)
        else:
            g = GLiNERBaseline(dataset="scierc", threshold=th)
            g.entity_types = GENIA_ENTITY_TYPES
            preds, t0 = [], time.time()
            for i, d in enumerate(docs):
                preds.append([n for n, _ in g.extract_entities(d["text"])])
                if (i + 1) % 250 == 0:
                    el = time.time() - t0
                    eta = el / (i + 1) * (len(docs) - i - 1)
                    print(f"  th={th}: {i+1}/{len(docs)}  elapsed {el/60:.1f}m  eta {eta/60:.1f}m",
                          flush=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(preds, f, ensure_ascii=False)
            print(f"  th={th}: wrote {cache.name}", flush=True)

        out[key] = {p: micro(nm, preds, gts, p) for p in PROTOCOLS}
        out[key]["n_pred"] = sum(len(x) for x in preds)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        e = out[key]["exact"]
        print(f"th={th}  n_pred={out[key]['n_pred']}  exact F1={e['f1']:.4f}  "
              f"fuzzy F1={out[key]['fuzzy']['f1']:.4f}", flush=True)

    print(f"\n{'threshold':<12}{'#pred':>8}{'exact':>10}{'fuzzy':>10}{'lenient':>10}")
    best = (None, -1.0)
    for k in sorted([x for x in out if x != "best"], key=float):
        v = out[k]
        print(f"{k:<12}{v['n_pred']:>8}{v['exact']['f1']:>10.4f}"
              f"{v['fuzzy']['f1']:>10.4f}{v['contains']['f1']:>10.4f}")
        if v["fuzzy"]["f1"] > best[1]:
            best = (k, v["fuzzy"]["f1"])
    out["best"] = {"threshold": best[0], "fuzzy_f1": best[1]}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nbest fuzzy F1 = {best[1]:.4f} at threshold {best[0]}")
    print("our pipeline: 0.6455 fuzzy, 0.6181 exact, 0.7854 lenient")
    print(f"Saved -> {out_path.name}")


if __name__ == "__main__":
    main()
