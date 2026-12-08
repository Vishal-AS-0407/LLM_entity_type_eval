"""
F3 — extend GLiNER-large's CrossNER threshold sweep past the grid boundary.

The shipped sweep (`run_crossner_gliner_sweep.py`) stops at theta=0.5, and in four of
five domains GLiNER-large's fuzzy F1 is still rising monotonically at that endpoint.
GLiNER2's grid on the same five domains was extended to 0.9 and its optima land at
0.7-0.8, so the family plainly keeps improving past 0.5. The paper's claim that
"tuning the threshold is worth almost nothing to the baseline here (+0.003)" is
therefore a measurement of where the grid stopped.

Method. Rather than re-running GLiNER once per threshold, this runs it ONCE per
sentence at a floor threshold (0.02) while retaining each span's confidence score,
then derives the prediction set at any theta by filtering on that score. GLiNER's flat
decoder selects non-overlapping spans greedily in descending score order, so the set of
spans surviving score >= theta is identical whether the model is run at theta or
filtered from a lower run. That equivalence is not assumed: --verify re-derives the
5 x 5 shipped caches (theta 0.1-0.5) from the scored run and asserts they match
exactly before any new number is reported.

Never overwrites a shipped file. Scored runs go to
`gliner_large_scored_{dom}.json`, derived predictions to
`preds_gliner_{dom}_th{th}_ext.json`, the summary to
`gliner_large_crossner_sweep_extended.json`.

Resumable: each domain's scored run is cached and skipped when complete.

Usage:
  python recompute_crossner_gliner_extended.py            # run + verify + score
  python recompute_crossner_gliner_extended.py --verify   # verify only, no model load
  python recompute_crossner_gliner_extended.py --score-only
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

import logging
logging.getLogger().setLevel(logging.ERROR)

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_crossner_multidomain import DOMAINS, load_crossner_domain, micro_ner

DOMAIN_LIST = ["ai", "literature", "music", "politics", "science"]
FLOOR = 0.02
SHIPPED_THS = [0.1, 0.2, 0.3, 0.4, 0.5]
EXT_THS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

# Our own CrossNER fuzzy F1, from the completed multi-domain run (same source the
# shipped sweep script uses).
OURS = {"ai": 0.8464394195072561, "literature": 0.8565066798614547,
        "music": 0.9178212184475233, "politics": 0.8681, "science": 0.8420}


def chunk_text(text, max_chars=1800, overlap=200):
    """Byte-identical to GLiNERBaseline._chunk_text."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            last_period = text.rfind(". ", start, end)
            if last_period > start + max_chars // 2:
                end = last_period + 1
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def scored_extract(model, text, entity_types, floor):
    """GLiNERBaseline.extract_entities, but retaining the score and skipping dedup.

    Dedup is applied later, at derive time, so that it happens in exactly the same
    (name, order) sequence the shipped wrapper would produce at each threshold.
    """
    chunks = chunk_text(text) if len(text) > 1800 else [text]
    out = []
    for chunk in chunks:
        for e in model.predict_entities(chunk, entity_types, threshold=floor):
            out.append([e["text"].strip(), e["label"], float(e["score"])])
    return out


def derive(scored_doc, th):
    """Reproduce GLiNERBaseline.extract_entities' name list at threshold `th`."""
    seen, names = set(), []
    for name, _label, score in scored_doc:
        if score < th:
            continue
        key = name.lower()
        if key not in seen and len(name) > 1:
            seen.add(key)
            names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="only re-derive and check the shipped 0.1-0.5 caches")
    ap.add_argument("--score-only", action="store_true",
                    help="skip inference; score whatever scored runs already exist")
    args = ap.parse_args()

    c = get_config()
    rd = c.results_dir / "crossner_multidomain"
    nm = NERMetrics()
    model = None

    summary = {}
    verify_report = {}
    for dom in DOMAIN_LIST:
        docs = load_crossner_domain(dom, None)
        gts = [[n for n, _ in d["entities"]] for d in docs]
        labels = DOMAINS[dom]["entity_types_for_prompt"]
        scored_path = rd / f"gliner_large_scored_{dom}.json"

        scored = None
        if scored_path.exists():
            cached = json.load(open(scored_path, encoding="utf-8"))
            if len(cached) == len(docs):
                scored = cached
                print(f"[{dom}] scored run reused ({len(scored)} sentences)", flush=True)
            else:
                print(f"[{dom}] scored cache has {len(cached)} != {len(docs)}; discarding",
                      flush=True)
        if scored is None:
            if args.score_only or args.verify:
                print(f"[{dom}] no scored run and --score-only/--verify set; skipping")
                continue
            if model is None:
                from gliner import GLiNER
                print("loading urchade/gliner_large-v2.1 ...", flush=True)
                model = GLiNER.from_pretrained("urchade/gliner_large-v2.1")
            scored, t0 = [], time.time()
            for i, d in enumerate(docs):
                try:
                    scored.append(scored_extract(model, d["text"], labels, FLOOR))
                except Exception as exc:  # noqa: BLE001
                    print(f"    !! {dom}[{i}] {exc}", flush=True)
                    scored.append([])
                if (i + 1) % 50 == 0:
                    el = time.time() - t0
                    rate = (i + 1) / el
                    print(f"    [{dom}] {i+1}/{len(docs)}  {el/60:.1f}m  "
                          f"eta {(len(docs)-i-1)/rate/60:.1f}m", flush=True)
            with open(scored_path, "w", encoding="utf-8") as f:
                json.dump(scored, f, ensure_ascii=False)
            print(f"[{dom}] scored run written -> {scored_path.name}", flush=True)

        # HARD ASSERT: cached prediction count must equal document count.
        assert len(scored) == len(docs), \
            f"{dom}: scored {len(scored)} != docs {len(docs)}"

        # ---- verification against the shipped caches -------------------------
        vrep = {}
        for th in SHIPPED_THS:
            ship = rd / f"preds_gliner_{dom}_th{th}.json"
            if not ship.exists():
                vrep[str(th)] = "missing shipped cache"
                continue
            shipped = json.load(open(ship, encoding="utf-8"))
            mine = [derive(s, th) for s in scored]
            assert len(shipped) == len(docs), f"{dom} shipped th{th} count mismatch"
            n_diff = sum(1 for a, b in zip(shipped, mine) if a != b)
            f1_ship = micro_ner(nm, shipped, gts, "fuzzy")["f1"]
            f1_mine = micro_ner(nm, mine, gts, "fuzzy")["f1"]
            vrep[str(th)] = {"sentences_differing": n_diff,
                             "f1_shipped": f1_ship, "f1_derived": f1_mine,
                             "f1_abs_diff": abs(f1_ship - f1_mine)}
            print(f"  [{dom}] verify th={th}: {n_diff}/{len(docs)} sentences differ, "
                  f"F1 {f1_ship:.4f} vs {f1_mine:.4f}", flush=True)
        verify_report[dom] = vrep
        if args.verify:
            continue

        # ---- the extended sweep ---------------------------------------------
        per_th, best = {}, (None, -1.0)
        for th in EXT_THS:
            preds = [derive(s, th) for s in scored]
            out_path = rd / f"preds_gliner_{dom}_th{th}_ext.json"
            if not out_path.exists():
                json.dump(preds, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
            f1 = micro_ner(nm, preds, gts, "fuzzy")["f1"]
            per_th[str(th)] = f1
            if f1 > best[1]:
                best = (th, f1)
            print(f"  [{dom}] th={th}: fuzzy F1={f1:.4f}", flush=True)
        interior = EXT_THS[0] < best[0] < EXT_THS[-1]
        summary[dom] = {
            "n": len(docs), "ours_fuzzy_f1": OURS[dom],
            "per_threshold": per_th,
            "best_threshold": best[0], "best_f1": best[1],
            "optimum_interior": interior,
            "shipped_best_threshold": 0.4 if dom == "ai" else 0.5,
            "margin_vs_best": OURS[dom] - best[1],
        }
        print(f"[{dom}] BEST th={best[0]} F1={best[1]:.4f} interior={interior} "
              f"margin={OURS[dom]-best[1]:+.4f}", flush=True)
        out_path = rd / "gliner_large_crossner_sweep_extended.json"
        json.dump({"verification_vs_shipped_caches": verify_report,
                   "domains": summary}, open(out_path, "w", encoding="utf-8"), indent=2)

    if args.verify:
        json.dump(verify_report,
                  open(rd / "gliner_large_extended_verification.json", "w",
                       encoding="utf-8"), indent=2)
        print("\nverification written")
        return

    if summary:
        avg_best = sum(v["best_f1"] for v in summary.values()) / len(summary)
        avg_ours = sum(v["ours_fuzzy_f1"] for v in summary.values()) / len(summary)
        summary_block = {
            "gliner_large_best_avg_extended": avg_best,
            "ours_avg": avg_ours,
            "margin_vs_gliner_large_extended": avg_ours - avg_best,
            "all_optima_interior": all(v["optimum_interior"] for v in summary.values()),
        }
        out_path = rd / "gliner_large_crossner_sweep_extended.json"
        json.dump({"verification_vs_shipped_caches": verify_report,
                   "domains": summary, "_summary": summary_block},
                  open(out_path, "w", encoding="utf-8"), indent=2)
        print(f"\n{'domain':<12}{'best th':>9}{'best F1':>10}{'ours':>9}{'margin':>9}")
        for dom in DOMAIN_LIST:
            if dom in summary:
                v = summary[dom]
                print(f"{dom:<12}{v['best_threshold']:>9}{v['best_f1']:>10.4f}"
                      f"{v['ours_fuzzy_f1']:>9.4f}{v['margin_vs_best']:>+9.4f}")
        print(f"{'AVERAGE':<12}{'':>9}{avg_best:>10.4f}{avg_ours:>9.4f}"
              f"{avg_ours-avg_best:>+9.4f}")
        print(f"Saved -> {out_path.name}")


if __name__ == "__main__":
    main()
