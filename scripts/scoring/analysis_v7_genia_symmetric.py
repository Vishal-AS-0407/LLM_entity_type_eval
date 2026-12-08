"""
GENIA re-scored under the paper's stated symmetric protocol.

The shipped `genia_eval_*.json` and `gliner_threshold_sweep.json` were produced by two
different code paths: our own predictions were collapsed to distinct strings per sentence,
GLiNER's were not. That is the same asymmetry corrected for SciERC in F2, and on GENIA it
runs the other way -- it *understates* the baseline. This script applies the collapse to
both sides, sweeps GLiNER over its full grid, and writes the corrected figures.

No inference, no API, no GPU: it re-scores cached predictions only.

  python analysis_v7_genia_symmetric.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import json
from difflib import SequenceMatcher
from pathlib import Path

import analysis_common as ac

THRESHOLDS = ["0.1", "0.2", "0.3", "0.4", "0.5"]
OUT = Path("data/results/v7_genia_symmetric.json")


def dedup(docs):
    """Collapse each document to distinct normalised strings, preserving order."""
    out = []
    for d in docs:
        seen, keep = set(), []
        for x in d:
            n = ac.norm(x)
            if n not in seen:
                seen.add(n)
                keep.append(x)
        out.append(keep)
    return out


def match(x, y, mode):
    if mode == "exact":
        return x == y
    if mode == "fuzzy":
        return SequenceMatcher(None, x, y).ratio() >= 0.8
    return x in y or y in x


def score(pred_docs, gold_docs, mode):
    """Greedy one-to-one matching, micro-averaged over documents."""
    tp = fp = fn = 0
    for p, g in zip(pred_docs, gold_docs):
        p = [ac.norm(v) for v in p]
        g = [ac.norm(v) for v in g]
        used, hits = set(), 0
        for x in p:
            for j, y in enumerate(g):
                if j not in used and match(x, y, mode):
                    used.add(j)
                    hits += 1
                    break
        tp += hits
        fp += len(p) - hits
        fn += len(g) - hits
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"precision": pr, "recall": rc, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main():
    modes = ["exact", "fuzzy", "lenient"]

    b0 = ac.load_genia(threshold=THRESHOLDS[0])
    gold_raw = ac.gold_names(b0)
    gold = dedup(gold_raw)
    ours_raw = ac.ours_names(b0)
    ours = dedup(ours_raw)

    counts = {
        "gold_mentions": sum(len(d) for d in gold_raw),
        "gold_distinct": sum(len(d) for d in gold),
        "ours_raw": sum(len(d) for d in ours_raw),
        "ours_distinct": sum(len(d) for d in ours),
        "n_sentences": len(gold),
    }

    ours_scores = {m: score(ours, gold, m) for m in modes}

    sweep = {}
    for th in THRESHOLDS:
        b = ac.load_genia(threshold=th)
        base_raw = ac.base_names(b)
        base = dedup(base_raw)
        sweep[th] = {
            "n_pred_raw": sum(len(d) for d in base_raw),
            "n_pred_distinct": sum(len(d) for d in base),
            "duplicate_rate": 1 - (sum(len(d) for d in base) / max(1, sum(len(d) for d in base_raw))),
            **{m: score(base, gold, m) for m in modes},
        }

    best = {}
    for m in modes:
        th = max(THRESHOLDS, key=lambda t: sweep[t][m]["f1"])
        best[m] = {
            "threshold": th,
            "baseline_f1": sweep[th][m]["f1"],
            "ours_f1": ours_scores[m]["f1"],
            "margin": ours_scores[m]["f1"] - sweep[th][m]["f1"],
            "interior": th not in (THRESHOLDS[0], THRESHOLDS[-1]),
        }

    payload = {
        "dataset": "genia_jnlpba",
        "protocol": "symmetric per-document dedup, greedy one-to-one, micro-averaged",
        "counts": counts,
        "ours": ours_scores,
        "gliner_large_sweep": sweep,
        "best_per_mode": best,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"sentences {counts['n_sentences']:,}  gold {counts['gold_mentions']:,} "
          f"-> {counts['gold_distinct']:,} distinct")
    print(f"ours      {counts['ours_raw']:,} -> {counts['ours_distinct']:,} distinct\n")
    print(f"{'mode':9s} {'ours':>7s} {'GLiNER':>7s} {'theta':>6s} {'margin':>8s}")
    for m in modes:
        bm = best[m]
        print(f"{m:9s} {bm['ours_f1']:7.4f} {bm['baseline_f1']:7.4f} "
              f"{bm['threshold']:>6s} {bm['margin']:+8.4f}"
              + ("" if bm["interior"] else "   [grid edge]"))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
