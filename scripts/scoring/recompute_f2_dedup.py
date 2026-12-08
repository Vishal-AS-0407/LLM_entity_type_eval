"""
F2 (+F10, +F13) — symmetrise the SciERC deduplication and re-derive the headline margin.

The defect. `modules/data_loader.py:256-278` deduplicates SciERC gold to 1,509 distinct
surface strings, justified on the ground that "every system compared here emits a set of
unique entity strings per document". That premise is false: `baselines/gliner_baseline.py`
and `baselines/spacy_baseline.py` dedupe with a `seen` set, but `run_nuner_baseline.py`
and `run_gliner2_baseline.py` do not. Since `NERMetrics._exact_match` is a strict
one-to-one assignment, every duplicate prediction of a correctly found string is an
unconvertible false positive, charged only to the two strongest baselines.

This script scores every system under all four combinations of

    gold  in {deduplicated (1,509), mention-level (1,685)}
    pred  in {raw (as shipped), deduplicated per document}

with identical code (`evaluation/ner_metrics.NERMetrics`, the paper's own scorer), sweeps
every baseline to its own best threshold *within each convention*, and reports the margin
over the strongest baseline plus a paired document bootstrap (5,000 resamples, seed 42 —
the same procedure as `run_significance_tests.py:paired_test`).

It also counts duplicate prediction instances per system on SciERC, DocRED, GENIA and the
five CrossNER domains, so the claim that the defect is confined to SciERC can be checked
rather than assumed (F2 scope), and reports NuNER's lenient F1 at every swept threshold
(F13).

Writes `data/results/v7_f2_dedup_recompute.json`. Overwrites nothing shipped.

Usage: python recompute_f2_dedup.py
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

np.random.seed(42)
N_BOOT = 5000
MODES = ["exact", "fuzzy", "contains"]

NUNER_THS = ["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.3", "0.4"]
GLINER2_THS = ["0.1", "0.2", "0.3", "0.4", "0.5"]
GLINER_THS = ["0.1", "0.2", "0.3", "0.4", "0.5"]


def dedup_docs(preds):
    """Per-document first-occurrence dedup on the lower-cased string."""
    out = []
    for p in preds:
        seen, keep = set(), []
        for n in p:
            k = str(n).lower().strip()
            if k not in seen:
                seen.add(k)
                keep.append(n)
        out.append(keep)
    return out


def n_dupes(preds):
    tot = 0
    for p in preds:
        seen = set()
        for n in p:
            k = str(n).lower().strip()
            if k in seen:
                tot += 1
            else:
                seen.add(k)
    return tot


def micro(nm, preds, gts, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        r = nm.compute(p, g, match_mode=mode)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def per_doc_counts(nm, preds, gts, mode):
    return [(r["tp"], r["fp"], r["fn"]) for r in
            (nm.compute(p, g, match_mode=mode) for p, g in zip(preds, gts))]


def f1_from(counts, idx):
    tp = sum(counts[i][0] for i in idx)
    fp = sum(counts[i][1] for i in idx)
    fn = sum(counts[i][2] for i in idx)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired_test(a_counts, b_counts, n_boot=N_BOOT):
    n = len(a_counts)
    all_idx = np.arange(n)
    obs = f1_from(a_counts, all_idx) - f1_from(b_counts, all_idx)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        diffs[k] = f1_from(a_counts, idx) - f1_from(b_counts, idx)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(min(p, 1.0)), "significant": bool(lo > 0 or hi < 0)}


def load_scierc_gold(dedup: bool):
    """Reload SciERC honouring SCIERC_DEDUP_GT; the loader reads it at parse time."""
    os.environ["SCIERC_DEDUP_GT"] = "1" if dedup else "0"
    for mod in list(sys.modules):
        if mod.startswith("modules.data_loader"):
            del sys.modules[mod]
    from modules.data_loader import load_dataset_split
    c = get_config()
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test
    return docs, [[e.name for e in doc.entities_gt] for doc in docs]


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    nm = NERMetrics()

    # ---- predictions, exactly as shipped ---------------------------------------
    ex = json.load(open(rd / "extractions.json", encoding="utf-8"))
    by_id = {e["doc_id"]: e for e in ex}

    systems = {}   # name -> {threshold_label: preds}
    gliner_typed = {}
    for th in GLINER_THS:
        p = rd / f"preds_gliner_typed_scierc_th{th}.json"
        if p.exists():
            gliner_typed[th] = [[n for n, _ in doc]
                                for doc in json.load(open(p, encoding="utf-8"))]
    systems["GLiNER-large v2.1"] = gliner_typed
    systems["NuNER Zero"] = {
        th: json.load(open(rd / f"preds_nuner_scierc_th{th}.json", encoding="utf-8"))
        for th in NUNER_THS if (rd / f"preds_nuner_scierc_th{th}.json").exists()}
    systems["GLiNER2"] = {
        th: json.load(open(rd / f"preds_gliner2_scierc_th{th}.json", encoding="utf-8"))
        for th in GLINER2_THS if (rd / f"preds_gliner2_scierc_th{th}.json").exists()}
    sp = rd / "preds_spacy_en_core_web_lg_scierc.json"
    systems["spaCy en_core_web_lg"] = {"-": json.load(open(sp, encoding="utf-8"))}

    out = {"n_boot": N_BOOT, "seed": 42, "conventions": {}, "duplicate_counts": {},
           "nuner_lenient_sweep": {}}

    for gold_dedup in (True, False):
        docs, gts = load_scierc_gold(gold_dedup)
        n_docs, n_gold = len(docs), sum(len(g) for g in gts)
        ours_raw = [[en["name"] for en in by_id.get(d.doc_id, {"entities": []})["entities"]]
                    for d in docs]
        assert len(ours_raw) == n_docs, "SemantiGraph prediction count != document count"
        for name, thmap in systems.items():
            for th, preds in thmap.items():
                assert len(preds) == n_docs, \
                    f"{name}@{th}: cached {len(preds)} != {n_docs} documents"

        if gold_dedup:
            out["duplicate_counts"]["scierc"] = {
                "SemantiGraph": {"n_pred": sum(len(p) for p in ours_raw),
                                 "dupes": n_dupes(ours_raw)}}
            for name, thmap in systems.items():
                for th, preds in thmap.items():
                    out["duplicate_counts"]["scierc"][f"{name}@{th}"] = {
                        "n_pred": sum(len(p) for p in preds), "dupes": n_dupes(preds)}
            for th, preds in systems["NuNER Zero"].items():
                out["nuner_lenient_sweep"][th] = micro(nm, preds, gts, "contains")["f1"]

        for pred_dedup in (False, True):
            key = ("gold=dedup" if gold_dedup else "gold=mention") + \
                  ("/pred=dedup" if pred_dedup else "/pred=raw")
            ours = dedup_docs(ours_raw) if pred_dedup else ours_raw
            blk = {"n_docs": n_docs, "n_gold": n_gold, "systems": {}, "margins": {}}
            blk["systems"]["SemantiGraph"] = {
                "best": {m: {"threshold": "-", **micro(nm, ours, gts, m)} for m in MODES},
                "per_threshold": {}}
            for name, thmap in systems.items():
                per_th, best = {}, {m: None for m in MODES}
                for th, raw in thmap.items():
                    preds = dedup_docs(raw) if pred_dedup else raw
                    per_th[th] = {m: micro(nm, preds, gts, m) for m in MODES}
                    for m in MODES:
                        if best[m] is None or per_th[th][m]["f1"] > best[m]["f1"]:
                            best[m] = {"threshold": th, **per_th[th][m]}
                blk["systems"][name] = {"best": best, "per_threshold": per_th}

            for m in MODES:
                cand = [(nm_, blk["systems"][nm_]["best"][m])
                        for nm_ in systems]
                bl_name, bl = max(cand, key=lambda x: x[1]["f1"])
                ours_f1 = blk["systems"]["SemantiGraph"]["best"][m]["f1"]
                bl_raw = systems[bl_name][bl["threshold"]]
                bl_preds = dedup_docs(bl_raw) if pred_dedup else bl_raw
                sig = paired_test(per_doc_counts(nm, ours, gts, m),
                                  per_doc_counts(nm, bl_preds, gts, m))
                blk["margins"][m] = {
                    "ours": ours_f1, "best_baseline": bl["f1"],
                    "baseline_name": bl_name, "threshold": bl["threshold"],
                    "margin": ours_f1 - bl["f1"], "paired_bootstrap": sig}
            out["conventions"][key] = blk
            print(f"\n=== {key}  ({n_docs} docs, {n_gold} gold) ===")
            for nm_ in ["SemantiGraph"] + list(systems):
                b = out["conventions"][key]["systems"][nm_]["best"]
                print(f"  {nm_:<22} " + "  ".join(
                    f"{m}:{b[m]['f1']:.4f}@{b[m]['threshold']}" for m in MODES))
            for m in MODES:
                mg = blk["margins"][m]
                print(f"  MARGIN {m:<9} {mg['margin']:+.4f} over {mg['baseline_name']}"
                      f"@{mg['threshold']}  CI[{mg['paired_bootstrap']['ci_low']:+.4f},"
                      f"{mg['paired_bootstrap']['ci_high']:+.4f}]"
                      f" p={mg['paired_bootstrap']['p_value']:.4f}")

    # ---- scope check: duplicates on the other benchmarks -----------------------
    os.environ["SCIERC_DEDUP_GT"] = "1"
    dr = c.results_dir / "docred"
    scope = {}
    dex = json.load(open(dr / "extractions.json", encoding="utf-8"))
    dpred = [e.get("entities", []) for e in dex]
    dnames = [[x["name"] for x in e] for e in dpred]
    scope["docred/SemantiGraph"] = {"n_pred": sum(len(p) for p in dnames),
                                    "dupes": n_dupes(dnames)}
    for f in sorted(dr.glob("preds_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        if d and isinstance(d[0], list):
            names = [[x[0] if isinstance(x, list) else x for x in doc] for doc in d]
            scope[f"docred/{f.stem}"] = {"n_pred": sum(len(p) for p in names),
                                         "dupes": n_dupes(names)}
    gn = c.results_dir / "genia"
    for f in sorted(gn.glob("preds_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        names = [[x[0] if isinstance(x, list) else x for x in doc] for doc in d]
        scope[f"genia/{f.stem}"] = {"n_pred": sum(len(p) for p in names),
                                    "dupes": n_dupes(names)}
    cn = c.results_dir / "crossner_multidomain"
    for f in sorted(cn.glob("preds_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        names = [[x[0] if isinstance(x, list) else x for x in doc] for doc in d]
        n = n_dupes(names)
        if n:
            scope[f"crossner/{f.stem}"] = {"n_pred": sum(len(p) for p in names),
                                           "dupes": n}
    out["duplicate_counts"]["other_benchmarks"] = scope

    print("\n=== duplicate prediction instances, SciERC ===")
    for k, v in out["duplicate_counts"]["scierc"].items():
        if v["n_pred"]:
            print(f"  {k:<28} {v['n_pred']:>6} preds  {v['dupes']:>5} dupes "
                  f"({100*v['dupes']/v['n_pred']:.1f}%)")
    print("\n=== duplicates elsewhere (non-zero only shown for crossner) ===")
    for k, v in scope.items():
        pct = 100 * v["dupes"] / v["n_pred"] if v["n_pred"] else 0
        if v["dupes"]:
            print(f"  {k:<48} {v['n_pred']:>7} preds {v['dupes']:>5} dupes ({pct:.2f}%)")
    print("\n=== F13: NuNER lenient (contains) F1 by threshold, dedup gold, raw preds ===")
    for th, f1 in out["nuner_lenient_sweep"].items():
        print(f"  th={th:<7} {f1:.4f}")

    p = c.results_dir / "v7_f2_dedup_recompute.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
