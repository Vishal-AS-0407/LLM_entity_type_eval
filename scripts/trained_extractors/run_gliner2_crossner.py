"""
Run GLiNER2 on the CrossNER domains, so the stronger baseline is applied everywhere.

Adding GLiNER2 and NuNER Zero to SciERC alone would leave the study reporting three
trained baselines on the benchmark where we lead comfortably and one on the benchmarks
where the margin is thinnest. That asymmetry is the same selective-fairness pattern this
paper criticises elsewhere, and a reviewer would read it as choosing where to be rigorous.
CrossNER carries our smallest margin (+0.064 against GLiNER-large at its best threshold),
so it is the benchmark most likely to change and the one that most needs the check.

Each domain is given its own label set, exactly the labels used in our prompt and for
GLiNER, and the threshold is swept as it is for every other baseline in the study.

Resumable: predictions cached per domain and threshold. CPU only, no API calls.

Usage: python run_gliner2_crossner.py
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
from evaluation.ner_metrics import NERMetrics
from run_crossner_multidomain import load_crossner_domain, DOMAINS
from run_gliner2_baseline import parse_result, MODEL_ID

DOMAIN_LIST = ["ai", "literature", "music", "politics", "science"]


def micro(nm, preds, gts, mode="fuzzy"):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5")
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    c = get_config()
    cn = c.results_dir / "crossner_multidomain"
    cn.mkdir(parents=True, exist_ok=True)
    nm = NERMetrics()
    out_path = cn / "gliner2_crossner_sweep.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}

    # Our own scores, from the completed multi-domain run, for direct comparison.
    ours = {"ai": 0.8464, "literature": 0.8565, "music": 0.9178,
            "politics": 0.8681, "science": 0.8420}

    model = None
    for dom in DOMAIN_LIST:
        docs = load_crossner_domain(dom, None)
        gts = [[n for n, _ in d["entities"]] for d in docs]
        labels = DOMAINS[dom]["entity_types_for_prompt"]
        print(f"\n=== {dom}: {len(docs)} sentences, {sum(len(g) for g in gts)} gold, "
              f"{len(labels)} labels ===", flush=True)
        out.setdefault(dom, {})
        for th in ths:
            key = str(th)
            cache = cn / f"preds_gliner2_{dom}_th{th}.json"
            preds = None
            if cache.exists():
                cached = json.load(open(cache, encoding="utf-8"))
                if len(cached) == len(docs):
                    preds = cached
                    print(f"  th={th}: cache reused", flush=True)
            if preds is None:
                if model is None:
                    from gliner2 import GLiNER2
                    print(f"loading {MODEL_ID} ...", flush=True)
                    model = GLiNER2.from_pretrained(MODEL_ID)
                preds, t0 = [], time.time()
                for i, d in enumerate(docs):
                    try:
                        preds.append(parse_result(
                            model.extract_entities(d["text"], labels, threshold=th)))
                    except Exception:
                        preds.append([])
                    if (i + 1) % 200 == 0:
                        el = time.time() - t0
                        print(f"    {i+1}/{len(docs)} elapsed {el/60:.1f}m", flush=True)
                with open(cache, "w", encoding="utf-8") as f:
                    json.dump(preds, f, ensure_ascii=False)
            f1 = micro(nm, preds, gts)
            out[dom][key] = {"fuzzy_f1": f1, "n_pred": sum(len(x) for x in preds)}
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            print(f"  th={th}: fuzzy F1={f1:.4f}", flush=True)

    print(f"\n{'domain':<12}{'GLiNER2 best':>14}{'th':>6}{'ours':>9}{'margin':>9}")
    tot_b = tot_o = 0.0
    for dom in DOMAIN_LIST:
        if dom not in out or not out[dom]:
            continue
        best_th = max(out[dom], key=lambda k: out[dom][k]["fuzzy_f1"])
        b = out[dom][best_th]["fuzzy_f1"]
        tot_b += b; tot_o += ours[dom]
        print(f"{dom:<12}{b:>14.4f}{best_th:>6}{ours[dom]:>9.4f}{ours[dom]-b:>+9.4f}")
    n = len(DOMAIN_LIST)
    out["_summary"] = {"gliner2_best_avg": tot_b / n, "ours_avg": tot_o / n,
                       "margin_vs_gliner2": (tot_o - tot_b) / n}
    print(f"{'AVERAGE':<12}{tot_b/n:>14.4f}{'':>6}{tot_o/n:>9.4f}{(tot_o-tot_b)/n:>+9.4f}")
    print("\nfor reference, margin over GLiNER-large at its best: +0.064")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path.name}")


if __name__ == "__main__":
    main()
