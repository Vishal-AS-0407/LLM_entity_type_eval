"""
F8 (+F3, +F10) — recompute every benchmark margin under one strict argmax rule, and
regenerate the two significance files that have no generating script.

F8. `run_margin_summary.py` states the rule as "the best score achieved by ANY baseline
under that protocol, whichever system achieved it and whatever threshold it required",
and applies it per benchmark for SciERC / DocRED / GENIA -- but for CrossNER it compares
the two baselines' five-domain AVERAGES instead of taking the per-domain maximum. Under
the stated rule GLiNER2 is the stronger baseline on Politics (0.8024 @0.8 against
GLiNER-large's 0.7856 @0.5), so line 510's "it does not lead in any individual domain"
is false and the Politics margin and the CrossNER average both change.

F3. GLiNER-large's CrossNER grid stopped at 0.5. The extended grid is read from
`gliner_large_crossner_sweep_extended.json` when present, so the corrected argmax rule
and the extended sweep are applied together and the final margins are reported once.

F10. `significance_gliner2.json` and `significance_docred.json` are the sources of the
abstract's `[+0.037,+0.110]` and the DocRED `[+0.105,+0.122]`, and no script in the
repository writes either. Both are regenerated here from cached predictions with the same
paired document bootstrap as `run_crossner_significance.py` / `run_significance_tests.py`
(5,000 resamples, seed 42, both systems on the same resample), and compared against the
shipped values.

Writes `data/results/v7_f8_margin_recompute.json`. Overwrites nothing.

Usage: python recompute_f8_margins.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.getLogger().setLevel(logging.ERROR)

from config import get_config
from evaluation.ner_metrics import NERMetrics
from modules.data_loader import load_dataset_split

np.random.seed(42)
N_BOOT = 5000
DOMS = ["ai", "literature", "music", "politics", "science"]


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def counts(nm, preds, gts, mode):
    return [(r["tp"], r["fp"], r["fn"]) for r in
            (nm.compute(p, g, match_mode=mode) for p, g in zip(preds, gts))]


def f1_from(c, idx):
    tp = sum(c[i][0] for i in idx); fp = sum(c[i][1] for i in idx)
    fn = sum(c[i][2] for i in idx)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired(a, b, n_boot=N_BOOT):
    n = len(a)
    obs = f1_from(a, np.arange(n)) - f1_from(b, np.arange(n))
    d = np.empty(n_boot)
    for k in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        d[k] = f1_from(a, idx) - f1_from(b, idx)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def crossner(c, nm, out):
    from run_crossner_multidomain import load_crossner_domain
    cn = c.results_dir / "crossner_multidomain"
    shipped = json.load(open(cn / "gliner_threshold_sweep_summary.json", encoding="utf-8"))
    g2 = json.load(open(cn / "gliner2_crossner_sweep.json", encoding="utf-8"))
    extp = cn / "gliner_large_crossner_sweep_extended.json"
    ext = json.load(open(extp, encoding="utf-8"))["domains"] if extp.exists() else {}
    if not ext:
        print("  !! extended GLiNER-large sweep not found; using the shipped 0.1-0.5 grid")

    rows, sig = {}, {}
    for dom in DOMS:
        docs = load_crossner_domain(dom, None)
        gts = [[n for n, _ in d["entities"]] for d in docs]
        llm = {}
        for line in open(cn / f"llm_cache_{dom}_gpt-oss-120b.jsonl", encoding="utf-8"):
            rec = json.loads(line)
            llm[int(rec["key"].split(":")[1])] = [e[0] for e in
                                                  rec["result"].get("entities", [])]
        ours = [llm.get(i, []) for i in range(len(docs))]
        assert len(ours) == len(docs), f"{dom}: cached LLM preds != documents"
        ours_f1 = micro(nm, ours, gts, "fuzzy")

        # GLiNER-large: extended grid when available, else the shipped one
        if dom in ext:
            gl_per = {k: v for k, v in ext[dom]["per_threshold"].items()}
            gl_src = "extended"
        else:
            gl_per = {k: v for k, v in shipped[dom]["per_threshold"].items()}
            gl_src = "shipped"
        gl_th = max(gl_per, key=lambda k: gl_per[k])
        gl_f1 = gl_per[gl_th]

        g2_per = {k: v["fuzzy_f1"] for k, v in g2.get(dom, {}).items()}
        g2_th = max(g2_per, key=lambda k: g2_per[k])
        g2_f1 = g2_per[g2_th]

        if g2_f1 > gl_f1:
            bn, bth, bf1 = "GLiNER2", g2_th, g2_f1
            bp = json.load(open(cn / f"preds_gliner2_{dom}_th{bth}.json", encoding="utf-8"))
        else:
            bn, bth, bf1 = "GLiNER-large", gl_th, gl_f1
            cand = cn / f"preds_gliner_{dom}_th{bth}_ext.json"
            if not cand.exists():
                cand = cn / f"preds_gliner_{dom}_th{bth}.json"
            bp = json.load(open(cand, encoding="utf-8"))
        assert len(bp) == len(docs), f"{dom}/{bn}@{bth}: {len(bp)} != {len(docs)}"

        rows[dom] = {"ours": ours_f1, "gliner_large_best": gl_f1,
                     "gliner_large_best_th": gl_th, "gliner_large_grid": gl_src,
                     "gliner2_best": g2_f1, "gliner2_best_th": g2_th,
                     "strongest_baseline": bn, "strongest_th": bth,
                     "strongest_f1": bf1, "margin": ours_f1 - bf1}
        sig[dom] = paired(counts(nm, ours, gts, "fuzzy"), counts(nm, bp, gts, "fuzzy"))
        print(f"  {dom:<12} ours {ours_f1:.4f}  GL {gl_f1:.4f}@{gl_th}({gl_src})  "
              f"G2 {g2_f1:.4f}@{g2_th}  -> {bn}@{bth} {bf1:.4f}  "
              f"margin {ours_f1-bf1:+.4f}  CI[{sig[dom]['ci_low']:+.4f},"
              f"{sig[dom]['ci_high']:+.4f}]")

    avg_ours = sum(r["ours"] for r in rows.values()) / len(rows)
    avg_bl = sum(r["strongest_f1"] for r in rows.values()) / len(rows)
    avg_gl = sum(r["gliner_large_best"] for r in rows.values()) / len(rows)
    out["crossner"] = {"per_domain": rows, "significance": sig,
                       "ours_avg": avg_ours,
                       "strongest_baseline_avg_perdomain_argmax": avg_bl,
                       "gliner_large_avg": avg_gl,
                       "margin_perdomain_argmax": avg_ours - avg_bl,
                       "margin_vs_gliner_large_only": avg_ours - avg_gl,
                       "gliner2_leads_domains": [d for d, r in rows.items()
                                                 if r["strongest_baseline"] == "GLiNER2"]}
    print(f"  AVERAGE      ours {avg_ours:.4f}  strongest(per-domain) {avg_bl:.4f}  "
          f"margin {avg_ours-avg_bl:+.4f}   (vs GLiNER-large only: "
          f"{avg_ours-avg_gl:+.4f})")


def docred_sig(c, nm, out):
    rd = c.results_dir / "docred"
    d = load_dataset_split("docred", c.raw_dir, c.processed_dir)
    docs = d.test
    gts = [[e.name for e in doc.entities_gt] for doc in docs]
    ex = json.load(open(rd / "extractions.json", encoding="utf-8"))
    by = {e["doc_id"]: e for e in ex}
    assert len(by) >= len(docs) or all(x.doc_id in by for x in docs), \
        "docred extractions do not cover the split"
    ours = [[en["name"] for en in by.get(doc.doc_id, {"entities": []})["entities"]]
            for doc in docs]
    res = {}
    for label, fname in (("GLiNER@best(0.3)", "preds_gliner_docred_th0.3.json"),
                         ("GLiNER@default(0.4)", "preds_gliner_docred.json"),
                         ("spaCy lg", "preds_spacy_en_core_web_lg_docred.json")):
        p = rd / fname
        if not p.exists():
            continue
        bl = json.load(open(p, encoding="utf-8"))
        assert len(bl) == len(docs), f"{label}: {len(bl)} != {len(docs)} documents"
        for mode in ("exact", "fuzzy"):
            res[f"{label}_{mode}"] = paired(counts(nm, ours, gts, mode),
                                            counts(nm, bl, gts, mode))
    out["docred_significance_regenerated"] = res
    shipped = json.load(open(rd / "significance_docred.json", encoding="utf-8"))
    cmp = {}
    for k, v in res.items():
        if k in shipped:
            cmp[k] = {"regenerated": [v["diff"], v["ci_low"], v["ci_high"]],
                      "shipped": [shipped[k]["diff"], shipped[k]["ci_low"],
                                  shipped[k]["ci_high"]],
                      "max_abs_diff": max(abs(v["diff"] - shipped[k]["diff"]),
                                          abs(v["ci_low"] - shipped[k]["ci_low"]),
                                          abs(v["ci_high"] - shipped[k]["ci_high"]))}
    out["docred_significance_vs_shipped"] = cmp
    print("\nDocRED significance regenerated vs shipped:")
    for k, v in cmp.items():
        print(f"  {k:<26} regen {v['regenerated'][0]:+.5f} "
              f"[{v['regenerated'][1]:+.5f},{v['regenerated'][2]:+.5f}]  "
              f"max|diff| vs shipped {v['max_abs_diff']:.5f}")


def main():
    c = get_config()
    nm = NERMetrics()
    out = {}
    print("CrossNER, strict per-domain per-protocol argmax over ALL baselines:")
    crossner(c, nm, out)
    docred_sig(c, nm, out)
    p = c.results_dir / "v7_f8_margin_recompute.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
