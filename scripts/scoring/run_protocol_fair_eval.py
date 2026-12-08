"""
Protocol-fair NER evaluation: every system scored on the SAME documents under the
SAME three matching protocols, with exact match reported as the primary metric.

This exists because mixing protocols across systems (e.g. our fuzzy F1 against another
system's span-level F1) is not a valid comparison. Here SemantiGraph, GLiNER and spaCy
are all run over the identical document set and scored by identical code, so every
number in the resulting table is directly comparable.

Baseline predictions are cached to JSON so reruns are cheap and interruption-safe.
CPU only (no GPU).

Usage:
  python run_protocol_fair_eval.py --dataset scierc
  python run_protocol_fair_eval.py --dataset docred
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics

logging.getLogger().setLevel(logging.ERROR)
np.random.seed(42)

PROTOCOLS = ["exact", "fuzzy", "contains"]
PROTOCOL_LABEL = {"exact": "Exact", "fuzzy": "Fuzzy(80)", "contains": "Lenient"}


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def bootstrap(nm, preds, gts, mode, n=2000):
    per = [nm.compute(p, g, match_mode=mode) for p, g in zip(preds, gts)]
    s = [(r["tp"], r["fp"], r["fn"]) for r in per]
    nd = len(s)
    f1s = []
    for _ in range(n):
        idx = np.random.randint(0, nd, size=nd)
        tp = sum(s[i][0] for i in idx); fp = sum(s[i][1] for i in idx); fn = sum(s[i][2] for i in idx)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.std(f1s)), float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))


def cached_predictions(name, docs, results_dir, fn):
    """Compute baseline predictions once and cache them to JSON."""
    path = results_dir / f"preds_{name}.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if len(data) == len(docs):
            print(f"  [{name}] loaded {len(data)} cached predictions")
            return data
    print(f"  [{name}] computing predictions for {len(docs)} docs ...")
    from tqdm import tqdm
    data = [fn(d) for d in tqdm(docs, desc=name)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scierc", "docred"])
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    c = get_config()
    results_dir = c.results_dir / args.dataset
    d = load_dataset_split(args.dataset, c.raw_dir, c.processed_dir)
    docs = d.test
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    print(f"{args.dataset}: {len(docs)} documents (FULL official split), "
          f"{sum(len(g) for g in gts)} GT entities")

    # SemantiGraph (gpt-oss) predictions from the cached extraction
    with open(results_dir / "extractions.json", encoding="utf-8") as f:
        ex = json.load(f)
    by_id = {e["doc_id"]: e for e in ex}
    sg_preds = [[en["name"] for en in by_id.get(doc.doc_id, {"entities": []})["entities"]]
                for doc in docs]

    systems = {"SemantiGraph (gpt-oss-120b)": sg_preds}

    if not args.skip_baselines:
        from baselines.gliner_baseline import GLiNERBaseline
        g = GLiNERBaseline(dataset=args.dataset, threshold=0.4)
        systems["GLiNER-large v2.1"] = cached_predictions(
            f"gliner_{args.dataset}", docs, results_dir,
            lambda doc: [n for n, _ in g.extract_entities(doc.text)])

        try:
            from baselines.spacy_baseline import SpaCyBaseline
            # Prefer the large model when it is available, and label the row with the
            # model that was actually loaded. The label used to be hardcoded as
            # "en_core_web_lg" while the class default loaded "en_core_web_sm", so the
            # table named a model that never ran.
            import importlib
            spacy_model = "en_core_web_sm"
            try:
                importlib.import_module("en_core_web_lg")
                spacy_model = "en_core_web_lg"
            except Exception:
                pass
            sp = SpaCyBaseline(model_name=spacy_model)
            systems[f"spaCy {spacy_model}"] = cached_predictions(
                f"spacy_{spacy_model}_{args.dataset}", docs, results_dir,
                lambda doc: [n for n, _ in sp.extract_entities(doc.text)])
        except Exception as e:
            print(f"  [spacy] skipped: {e}")

    nm = NERMetrics()
    out = {"dataset": args.dataset, "n_docs": len(docs),
           "n_gt_entities": sum(len(g) for g in gts), "systems": {}}

    print(f"\n{'System':<30} " + " ".join(f"{PROTOCOL_LABEL[p]:>22}" for p in PROTOCOLS))
    print("-" * 100)
    for sysname, preds in systems.items():
        row = {}
        cells = []
        for p in PROTOCOLS:
            m = micro(nm, preds, gts, p)
            sd, lo, hi = bootstrap(nm, preds, gts, p)
            row[p] = {**m, "f1_std": sd, "ci_low": lo, "ci_high": hi}
            cells.append(f"{m['f1']:.3f}+-{sd:.3f}")
        out["systems"][sysname] = row
        print(f"{sysname:<30} " + " ".join(f"{c:>22}" for c in cells))

    path = results_dir / "protocol_fair_eval.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {path.name}")
    print("Primary protocol for the paper: EXACT (strictest; identical code for all systems).")


if __name__ == "__main__":
    main()
