"""
Add GLiNER2 as a third trained zero-shot baseline, swept over its threshold.

GLiNER2 is the successor to the GLiNER architecture used as our primary baseline. It is
pip-installable, runs on CPU, and takes an arbitrary label list, so like NuNER Zero it
drops into the existing protocol unchanged. Including both means the comparison is
against the current generation of trained zero-shot extractors rather than a single
system.

Two details that a first attempt got wrong, recorded because they are easy to repeat:

  1. The return value is nested two levels, {"entities": {label: [span, ...]}}. Iterating
     the top-level values yields a dictionary rather than lists, so a naive parser
     silently collects nothing and the baseline scores zero. A baseline that appears to
     fail is worse than one that is absent, because it looks like a result.
  2. The package prints a non-Latin-1 glyph while loading, which raises UnicodeEncodeError
     on a Windows console at cp1252 and aborts before the model is usable. Standard
     output is reconfigured to UTF-8 below.

Resumable: predictions are cached per threshold. CPU only, no API calls.

Usage: python run_gliner2_baseline.py --dataset scierc
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics
from baselines.gliner_baseline import SCIERC_ENTITY_TYPES, DOCRED_ENTITY_TYPES

MODEL_ID = "fastino/gliner2-base-v1"
PROTOCOLS = ["exact", "fuzzy", "contains"]
MAX_CHARS = 4000


def parse_result(res):
    """Flatten {"entities": {label: [span, ...]}} into a list of span strings."""
    if not isinstance(res, dict):
        return []
    block = res.get("entities", res)
    names = []
    if isinstance(block, dict):
        for spans in block.values():
            if isinstance(spans, list):
                for x in spans:
                    names.append(x if isinstance(x, str) else x.get("text", ""))
    return [n for n in names if n]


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
    ap.add_argument("--dataset", default="scierc", choices=["scierc", "docred"])
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--max-docs", type=int, default=10**9)
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    c = get_config()
    rd = c.results_dir / args.dataset
    d = load_dataset_split(args.dataset, c.raw_dir, c.processed_dir)
    docs = d.test[:args.max_docs]
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    labels = SCIERC_ENTITY_TYPES if args.dataset == "scierc" else DOCRED_ENTITY_TYPES
    print(f"GLiNER2 on {args.dataset}: {len(docs)} docs, "
          f"{sum(len(g) for g in gts)} gold entities", flush=True)

    nm = NERMetrics()
    out_path = rd / "gliner2_threshold_sweep.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}

    model = None
    for th in ths:
        cache = rd / f"preds_gliner2_{args.dataset}_th{th}.json"
        preds = None
        if cache.exists():
            cached = json.load(open(cache, encoding="utf-8"))
            # A cache written by a --max-docs run covers fewer documents than the current
            # request. Reusing it silently would score a subset while reporting the full
            # split, so it is discarded rather than trusted.
            if len(cached) == len(docs):
                preds = cached
                print(f"th={th}: reusing cache ({len(preds)} docs)", flush=True)
            else:
                print(f"th={th}: cache covers {len(cached)} docs but {len(docs)} "
                      f"requested; recomputing", flush=True)
        if preds is None:
            if model is None:
                from gliner2 import GLiNER2
                print(f"loading {MODEL_ID} ...", flush=True)
                model = GLiNER2.from_pretrained(MODEL_ID)
            preds, t0 = [], time.time()
            for i, doc in enumerate(docs):
                try:
                    res = model.extract_entities((doc.text or "")[:MAX_CHARS],
                                                 labels, threshold=th)
                    preds.append(parse_result(res))
                except Exception:
                    preds.append([])
                if (i + 1) % 100 == 0:
                    el = time.time() - t0
                    print(f"  th={th}: {i+1}/{len(docs)}  elapsed {el/60:.1f}m  "
                          f"eta {el/(i+1)*(len(docs)-i-1)/60:.1f}m", flush=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(preds, f, ensure_ascii=False)

        out[str(th)] = {p: micro(nm, preds, gts, p) for p in PROTOCOLS}
        out[str(th)]["n_pred"] = sum(len(x) for x in preds)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        e = out[str(th)]["exact"]
        print(f"th={th}  n_pred={out[str(th)]['n_pred']}  exact F1={e['f1']:.4f}  "
              f"fuzzy F1={out[str(th)]['fuzzy']['f1']:.4f}", flush=True)

    print(f"\n{'threshold':<12}{'#pred':>8}{'exact':>10}{'fuzzy':>10}{'lenient':>10}")
    best = (None, -1.0)
    for k in sorted([x for x in out if x != "best"], key=float):
        v = out[k]
        print(f"{k:<12}{v['n_pred']:>8}{v['exact']['f1']:>10.4f}"
              f"{v['fuzzy']['f1']:>10.4f}{v['contains']['f1']:>10.4f}")
        if v["exact"]["f1"] > best[1]:
            best = (k, v["exact"]["f1"])
    out["best"] = {"threshold": best[0], "exact_f1": best[1]}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nbest exact F1 = {best[1]:.4f} at threshold {best[0]}")
    print(f"Saved -> {out_path.name}")


if __name__ == "__main__":
    main()
