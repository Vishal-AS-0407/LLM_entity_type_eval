"""
Add NuNER Zero as a second trained zero-shot baseline, swept over its threshold.

This study compared against a single modern trained zero-shot extractor, which is the
most substantive procedural objection available to a reviewer. NuNER Zero is the natural
addition: openly licensed, CPU-runnable, accepts an arbitrary label list exactly as
GLiNER does, and reported by its authors to improve on GLiNER-large v2.1 on the GLiNER
benchmark suite. It therefore drops into the existing protocol without changing anything
about how scoring works.

Two implementation details are load-bearing and were both wrong in a first attempt:

  1. NuNER Zero is a token classifier, not a span model. Its raw output returns a single
     entity as its constituent tokens, so "Multi-lingual Evaluation Task" arrives as
     three predictions. Without merging adjacent same-label spans the baseline scores
     near zero for reasons that have nothing to do with its ability.
  2. Like GLiNER, it is badly calibrated on SciERC's unfamiliar label set and emits very
     little at its default threshold. We therefore sweep it, as we do for GLiNER, and
     quote it at its most favourable operating point.

Resumable: predictions are cached per threshold and reused. CPU only, no API calls.

Usage:
  python run_nuner_baseline.py --dataset scierc
  python run_nuner_baseline.py --dataset scierc --thresholds 0.05,0.1,0.2,0.3,0.4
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

MODEL_ID = "numind/NuNER_Zero"
PROTOCOLS = ["exact", "fuzzy", "contains"]


def merge_entities(entities, text):
    """Join adjacent same-label spans into one entity."""
    if not entities:
        return []
    merged, cur = [], entities[0]
    for nxt in entities[1:]:
        gap = text[cur["end"]:nxt["start"]]
        if nxt["label"] == cur["label"] and (gap == "" or gap.isspace()):
            cur = {"text": text[cur["start"]:nxt["end"]].strip(),
                   "start": cur["start"], "end": nxt["end"], "label": cur["label"]}
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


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
    ap.add_argument("--thresholds", default="0.05,0.1,0.2,0.3,0.4")
    ap.add_argument("--max-docs", type=int, default=10**9)
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    c = get_config()
    rd = c.results_dir / args.dataset
    d = load_dataset_split(args.dataset, c.raw_dir, c.processed_dir)
    docs = d.test[:args.max_docs]
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    labels = SCIERC_ENTITY_TYPES if args.dataset == "scierc" else DOCRED_ENTITY_TYPES
    print(f"NuNER Zero on {args.dataset}: {len(docs)} docs, "
          f"{sum(len(g) for g in gts)} gold entities")
    print(f"labels: {labels}", flush=True)

    nm = NERMetrics()
    out_path = rd / "nuner_threshold_sweep.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}

    model = None
    for th in ths:
        cache = rd / f"preds_nuner_{args.dataset}_th{th}.json"
        preds = None
        if cache.exists():
            cached = json.load(open(cache, encoding="utf-8"))
            if len(cached) == len(docs):
                preds = cached
                print(f"th={th}: reusing cache ({len(preds)} docs)", flush=True)
            else:
                print(f"th={th}: cache covers {len(cached)} docs but {len(docs)} "
                      f"requested; recomputing", flush=True)
        if preds is None:
            if model is None:
                from gliner import GLiNER
                print(f"loading {MODEL_ID} ...", flush=True)
                model = GLiNER.from_pretrained(MODEL_ID)
            preds, t0 = [], time.time()
            for i, doc in enumerate(docs):
                raw = sorted(model.predict_entities(doc.text, labels, threshold=th),
                             key=lambda e: e["start"])
                preds.append([e["text"] for e in merge_entities(raw, doc.text)])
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
        print(f"th={th}  n_pred={out[str(th)]['n_pred']}  "
              f"exact F1={e['f1']:.4f}  fuzzy F1={out[str(th)]['fuzzy']['f1']:.4f}", flush=True)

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
