"""Re-score the R4 cell-line guidance experiment under the paper's own protocol.

R4 was scored mention-level: every one of the 8,662 GENIA gold mentions counts,
with no collapse. The shipped GENIA table (tab:genia) uses the symmetric collapse
of Section~\\ref{sec:protocol} -- gold and every system reduced to distinct strings
per sentence, 8,373 of them. Reporting the R4 deltas next to that table without
re-scoring would put two protocols in one section, which is the exact failure this
paper is built to avoid.

No new inference: both prompt conditions and the GLiNER baseline are already cached.

Writes data/results/genia/v7_r4_symmetric.json
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import json
import sys
from pathlib import Path

# Deliberately does NOT set HF_HOME. The GoLLIE scripts point it at D:\hf_cache for
# the model weights; the GENIA dataset is cached under the default HF home, and
# overriding it here makes load_dataset fail under the offline flags.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import analysis_common as ac  # noqa: E402
from run_genia_eval import load_genia_docs  # noqa: E402

G = Path("data/results/genia")
OUT = G / "v7_r4_symmetric.json"
GENIA_TYPES = ["protein", "DNA", "RNA", "cell_line", "cell_type"]


def dedup_typed(pairs):
    seen, out = set(), []
    for n, t in pairs:
        k = ac.norm(n)
        if k in seen:
            continue
        seen.add(k)
        out.append((n, t))
    return out


def dedup_names(names):
    seen, out = set(), []
    for n in names:
        k = ac.norm(n)
        if k in seen:
            continue
        seen.add(k)
        out.append(n)
    return out


def load_cache_entities(path):
    """Keyed by integer sentence index, same convention as run_r4_genia_cellline."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            res = rec.get("result") or {}
            out[int(rec["key"])] = [(e[0], e[1] if len(e) > 1 else "")
                                    for e in res.get("entities", []) or []]
    return out


def canon(t):
    """`cell type` from GLiNER and `cell_type` from the corpus are the same label."""
    return "".join(ch for ch in str(t).lower() if ch.isalnum())


def typed_score(pred_typed, gold_typed, mode="exact"):
    """Align on names, then require the canonical type to agree. Same order of
    operations as every other type-aware figure in the paper."""
    tp = fp = fn = 0
    confusion = {}
    for p, g in zip(pred_typed, gold_typed):
        pn = [ac.norm(s) for s, _ in p]
        gn = [ac.norm(s) for s, _ in g]
        if not pn and not gn:
            continue
        if not pn:
            fn += len(gn); continue
        if not gn:
            fp += len(pn); continue
        pairs, up, ug = (ac.match_exact(pn, gn) if mode == "exact"
                         else ac.match_fuzzy(pn, gn))
        for i, j in pairs:
            pt, gt = canon(p[i][1]), canon(g[j][1])
            if pt and pt == gt:
                tp += 1
            else:
                fp += 1
                fn += 1
                k = f"{g[j][1]} -> {p[i][1]}"
                confusion[k] = confusion.get(k, 0) + 1
        fp += len(up)
        fn += len(ug)
    r = ac.prf(tp, fp, fn)
    r["top_confusions"] = dict(sorted(confusion.items(), key=lambda x: -x[1])[:10])
    return r


def recall_by_type(pred_names, gold_typed, mode="fuzzy"):
    hit, tot = {}, {}
    for p, g in zip(pred_names, gold_typed):
        gn = [ac.norm(n) for n, _ in g]
        gt = [t for _, t in g]
        for t in gt:
            tot[t] = tot.get(t, 0) + 1
        pn = [ac.norm(n) for n in p]
        if not pn or not gn:
            continue
        pairs, _, _ = (ac.match_exact(pn, gn) if mode == "exact"
                       else ac.match_fuzzy(pn, gn))
        for _, j in pairs:
            hit[gt[j]] = hit.get(gt[j], 0) + 1
    return {t: {"gold": tot.get(t, 0), "found": hit.get(t, 0),
                "recall": hit.get(t, 0) / tot[t] if tot.get(t) else 0.0}
            for t in GENIA_TYPES if t in tot}


def main():
    docs = load_genia_docs(3856)
    n = len(docs)
    print(f"[genia] {n} sentences")

    mention_total = sum(len(d["entities"]) for d in docs)
    gold_typed = [dedup_typed(d["entities"]) for d in docs]
    gold_names = [[s for s, _ in g] for g in gold_typed]
    n_gold = sum(len(g) for g in gold_names)
    print(f"[gold] {mention_total} mentions -> {n_gold} distinct strings per sentence")

    systems = {}
    for label, path in [("before_shipped_prompt",
                         G / "llm_cache_gpt-oss-120b-medium.jsonl"),
                        ("after_cellline_guidance",
                         G / "v7_llm_cache_cellline_gpt-oss-120b-medium.jsonl")]:
        cache = load_cache_entities(path)
        assert len(cache) >= n, f"{label}: {len(cache)} cached < {n} scored"
        print(f"[{label}] {len(cache)} cached")
        systems[label] = [dedup_names([s for s, _ in cache[i]]) for i in range(n)]

    gl = json.load(open(G / "preds_gliner_genia_th0.4.json", encoding="utf-8"))
    assert len(gl) >= n, f"gliner preds {len(gl)} < {n}"
    systems["gliner_large_v2.1@0.4"] = [dedup_names(list(p)) for p in gl[:n]]

    # Typed predictions, for the conformance comparison (R2 Finding 1). These must
    # be scored under the same collapse as the detection figures above, or the
    # section would mix protocols.
    typed = {}
    for label, path in [("before_shipped_prompt",
                         G / "llm_cache_gpt-oss-120b-medium.jsonl"),
                        ("after_cellline_guidance",
                         G / "v7_llm_cache_cellline_gpt-oss-120b-medium.jsonl"),
                        ("gliner_large_v2.1@0.4",
                         G / "v7_preds_typed_gliner_genia_th0.4.jsonl")]:
        cache = load_cache_entities(path)
        assert len(cache) >= n, f"{label} typed: {len(cache)} < {n}"
        typed[label] = [dedup_typed(cache[i]) for i in range(n)]
    # the typed re-cache must reproduce the name-only predictions it was derived from
    for label in systems:
        a = [sorted(ac.norm(s) for s in p) for p in systems[label]]
        b = [sorted(ac.norm(s) for s, _ in p) for p in typed[label]]
        same = sum(1 for x, y in zip(a, b) if x == y)
        print(f"[reproduction] {label}: {same}/{n} sentences identical to name-only")

    out = {"experiment": "R4 cell-line guidance, re-scored under the symmetric "
                         "collapse of the shipped GENIA table",
           "n_sentences": len(docs), "n_gold_distinct": n_gold,
           "protocol": "gold and every system collapsed to distinct strings per "
                       "sentence; identical to tab:genia",
           "systems": {}}
    print()
    print(f"{'system':28s} {'#pred':>7s} {'exact':>8s} {'fuzzy':>8s} {'lenient':>8s}")
    print("-" * 64)
    for label, preds in systems.items():
        rec = {"n_pred": sum(len(p) for p in preds)}
        for m in ("exact", "fuzzy", "lenient"):
            rec[m] = ac.score(preds, gold_names, m)
        rec["recall_by_gold_type"] = recall_by_type(preds, gold_typed, "fuzzy")
        rec["type_aware_exact"] = typed_score(typed[label], gold_typed, "exact")
        rec["type_aware_fuzzy"] = typed_score(typed[label], gold_typed, "fuzzy")
        out["systems"][label] = rec
        print(f"{label:28s} {rec['n_pred']:7d} "
              + " ".join(f"{rec[m]['f1']:8.4f}" for m in
                         ("exact", "fuzzy", "lenient")))

    B = out["systems"]["before_shipped_prompt"]
    A = out["systems"]["after_cellline_guidance"]
    Gl = out["systems"]["gliner_large_v2.1@0.4"]
    out["deltas"] = {m: {"before": B[m]["f1"], "after": A[m]["f1"],
                         "gliner": Gl[m]["f1"],
                         "after_minus_before": A[m]["f1"] - B[m]["f1"],
                         "deficit_before": B[m]["f1"] - Gl[m]["f1"],
                         "deficit_after": A[m]["f1"] - Gl[m]["f1"]}
                     for m in ("exact", "fuzzy", "lenient")}
    print()
    print(f"{'protocol':10s}{'before':>9}{'after':>9}{'delta':>9}"
          f"{'GLiNER':>9}{'defic.B':>10}{'defic.A':>10}")
    for m in ("exact", "fuzzy", "lenient"):
        d = out["deltas"][m]
        print(f"{m:10s}{d['before']:>9.4f}{d['after']:>9.4f}"
              f"{d['after_minus_before']:>+9.4f}{d['gliner']:>9.4f}"
              f"{d['deficit_before']:>+10.4f}{d['deficit_after']:>+10.4f}")

    print()
    print(f"{'type':<12}{'gold':>7}{'before':>9}{'after':>9}{'delta':>9}{'GLiNER':>9}")
    rb, ra, rg = (B["recall_by_gold_type"], A["recall_by_gold_type"],
                  Gl["recall_by_gold_type"])
    for t in GENIA_TYPES:
        if t not in rb:
            continue
        print(f"{t:<12}{rb[t]['gold']:>7}{rb[t]['recall']:>9.4f}"
              f"{ra[t]['recall']:>9.4f}{ra[t]['recall'] - rb[t]['recall']:>+9.4f}"
              f"{rg[t]['recall']:>9.4f}")

    # The GENIA baseline threshold sweep, under the same collapse. tab:genia quotes
    # GLiNER at its own best threshold per mode and the text names those optima, so
    # they have to be derived under the protocol the table uses, not a legacy one.
    sweep = {}
    for th in ["0.1", "0.2", "0.3", "0.4", "0.5"]:
        p = G / f"preds_gliner_genia_th{th}.json"
        if not p.exists():
            continue
        raw = json.load(open(p, encoding="utf-8"))
        preds = [dedup_names(list(x)) for x in raw[:n]]
        sweep[th] = {"n_pred": sum(len(x) for x in preds)}
        for m in ("exact", "fuzzy", "lenient"):
            sweep[th][m] = ac.score(preds, gold_names, m)["f1"]
    best = {m: max(sweep, key=lambda t: sweep[t][m]) for m in
            ("exact", "fuzzy", "lenient")}
    out["gliner_threshold_sweep"] = sweep
    out["gliner_best_threshold"] = {
        m: {"theta": float(best[m]), "f1": sweep[best[m]][m],
            "interior": best[m] not in ("0.1", "0.5")} for m in best}
    print()
    print("GENIA GLiNER-large threshold sweep, same collapse")
    print(f"{'theta':>6s} {'#pred':>7s} {'exact':>9s} {'fuzzy':>9s} {'lenient':>9s}")
    for th, r in sweep.items():
        print(f"{th:>6s} {r['n_pred']:7d} "
              + " ".join(f"{r[m]:9.4f}" for m in ("exact", "fuzzy", "lenient")))
    for m in ("exact", "fuzzy", "lenient"):
        b = out["gliner_best_threshold"][m]
        print(f"  best {m:8s}: theta={b['theta']} f1={b['f1']:.4f} "
              f"interior={b['interior']}")

    print()
    print("type-aware F1 under the same collapse (R2 Finding 1)")
    print(f"{'system':28s} {'typ-exact':>10s} {'typ-fuzzy':>10s}")
    for label in out["systems"]:
        s = out["systems"][label]
        print(f"{label:28s} {s['type_aware_exact']['f1']:10.4f} "
              f"{s['type_aware_fuzzy']['f1']:10.4f}")
    gl_conf = out["systems"]["gliner_large_v2.1@0.4"]["type_aware_fuzzy"]["top_confusions"]
    print("GLiNER top type confusions (fuzzy):")
    for k, v in list(gl_conf.items())[:6]:
        print(f"    {k}: {v}")

    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
