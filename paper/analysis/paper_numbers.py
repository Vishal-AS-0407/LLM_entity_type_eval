"""Every number the rewritten paper prints, for both models, computed from the stored replies.

    python paper/analysis/paper_numbers.py [--nboot 5000] [--only A F G H I K L M N Q]

Run from the repository root after tools/get_data.py. The main model's replies are read from
outputs/qwen3.8-27b/, the second model's from data/results/ and outputs/gpt-oss-120b_resent/. Nothing is read from a
precomputed analysis file. 
Writes numbers.json (full precision) next to this file. NUMBERS.md is written by make_numbers_md.py.
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                                  # the repository root
QDIR = ROOT / "outputs" / "qwen3.8-27b"
GO = ROOT / "outputs" / "gpt-oss-120b_resent"
G3 = GO / "g3"
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ROOT / "analysis" / "tools"))
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
os.chdir(ROOT)

import consolidate as C          # noqa: E402
import analysis_common as ac     # noqa: E402
from fix_type_canonicalisation import make_canon  # noqa: E402

RES = ROOT / "data" / "results"
MODELS = ("qwen", "gptoss")
MODES = ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy")
KEEP = {"task", "method", "metric"}                       # the three type prompt (tier 1 canon)
CATCH_SCIERC = ["Material", "OtherScientificTerm", "Generic"]
ENUM = {"task", "method", "metric", "material", "other scientific term", "generic term"}
DOMAINS = ["ai", "literature", "music", "politics", "science"]
NB = 5000
ISSUES = []


# ── reading replies ─────────────────────────────────────────────────────────

def read_jsonl(path, key=lambda k: k):
    """{key: [(name, type)]} for answered items (score_more.read_results / score.load_cache rule)."""
    by = {}
    if not Path(path).exists():
        return by
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        res = r.get("result")
        if isinstance(res, dict) and isinstance(res.get("entities"), list) and not res.get("__error__"):
            by[key(r["key"])] = C.as_pairs(res["entities"])
    return by


def idx_key(k):
    return int(str(k).split(":")[-1])


def aligned(by, keys, what):
    """Index-aligned list; an item never answered is scored as an empty prediction (recorded)."""
    miss = [k for k in keys if k not in by]
    if miss:
        ISSUES.append(f"{what}: {len(miss)} of {len(keys)} units unanswered, scored empty")
    return [list(by.get(k, [])) for k in keys], len(miss)


def check_alignment(raw_path, ids, what):
    n = 0
    if Path(raw_path).exists():
        for line in open(raw_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            m = r.get("meta") or {}
            if "idx" in m and "doc_id" in m and m["idx"] < len(ids):
                assert str(ids[m["idx"]]) == str(m["doc_id"]), f"{what}: idx {m['idx']} misaligned"
                n += 1
    return n


def extractions(path, ids):
    ex = {e["doc_id"]: e for e in json.load(open(path, encoding="utf-8"))}
    return [C.as_pairs(ex.get(i, {"entities": []})["entities"]) for i in ids]


# ── scoring helpers ─────────────────────────────────────────────────────────

def r6(x):
    return round(float(x), 6) if isinstance(x, (float, np.floating)) else x


def summ(c, n=None):
    o = {m: {k: r6(v) for k, v in C.f1_from(a).items()} for m, a in c.items()}
    if n is not None:
        o["n_pred"] = n
    if "conf_fuzzy" in c:
        tpd, tpc = int(c["det_fuzzy"][:, 0].sum()), int(c["conf_fuzzy"][:, 0].sum())
        o["type_acc_given_det"] = r6(tpc / tpd) if tpd else None
        tpe, tpce = int(c["det_exact"][:, 0].sum()), int(c["conf_exact"][:, 0].sum())
        o["type_acc_given_det_exact"] = r6(tpce / tpe) if tpe else None
    return o


def diff(a, b, m, nb=None):
    return {k: r6(v) for k, v in C.bootstrap_diff(a[m], b[m], nb or NB).items()}


def score(preds, gold, canon=None, canon_g=None, typed=True):
    canon = canon or C.CANON_SCIERC
    return C.score_system(preds, gold, canon, canon_g or canon, typed)


def diff_of_diffs(a1, b1, a2, b2, nb=None):
    """Bootstrap of (F1(a1) - F1(b1)) - (F1(a2) - F1(b2)) with the paired resampling of bootstrap_diff."""
    nb = nb or NB
    n = a1.shape[0]
    rng = np.random.default_rng(C.SEED)
    out, done = [], 0
    while done < nb:
        bs = min(500, nb - done)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=bs).astype(np.float64)
        out.append((C.f1_rows(W, a1) - C.f1_rows(W, b1)) - (C.f1_rows(W, a2) - C.f1_rows(W, b2)))
        done += bs
    d = np.concatenate(out)
    obs = (C.f1_from(a1)["f1"] - C.f1_from(b1)["f1"]) - (C.f1_from(a2)["f1"] - C.f1_from(b2)["f1"])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": r6(obs), "ci_low": r6(lo), "ci_high": r6(hi), "p_value": r6(min(p, 1.0)), "n_boot": nb}


def labels_stats(preds, canon, gold):
    """Distinct labels: lowercased, trimmed type strings before any map.
    inside_schema: share of labels whose tier 1 form (the scorer's map) is one of the gold types' tier 1 forms.
    inside_six_literal: share written exactly as one of the six SciERC list strings (SciERC only)."""
    labs = [str(t).strip().lower() for d in preds for _, t in d if t is not None]
    types = {canon(t) for g in gold for _, t in g}
    out = {"n_labels": len(labs), "distinct_labels": len(set(labs)),
           "inside_schema": r6(sum(canon(x) in types for x in labs) / len(labs)) if labs else None,
           "schema_types_canon": sorted(types), "top_labels": Counter(labs).most_common(12)}
    if types == {C.CANON_SCIERC(x) for x in ENUM}:
        out["inside_six_literal"] = r6(sum(x in ENUM for x in labs) / len(labs)) if labs else None
    return out


# ── loading both models ─────────────────────────────────────────────────────

_LS = {}


def label_set(ls):
    if ls not in _LS:
        if ls == "scierc":
            _LS[ls] = C.load_scierc()
        elif ls == "docred":
            _LS[ls] = C.load_docred()
        elif ls == "genia":
            _LS[ls] = C.load_genia()
        else:
            _LS[ls] = C.load_crossner(ls.split("_", 1)[1])
    return _LS[ls]


def scierc_conditions(model):
    S = label_set("scierc")
    n = len(S["gold"])
    keys = list(range(n))
    P, miss = {}, {}
    if model == "qwen":
        files = {c: QDIR / "scierc" / f"{c}.jsonl" for c in
                 ("no_schema", "names_only", "full_schema", "restricted", "enum_no_schema", "enum_full_schema")}
        for c, f in files.items():
            nck = check_alignment(f.with_suffix(".raw.jsonl"), S["ids"], f"qwen scierc {c}")
            P[c], miss[c] = aligned(read_jsonl(f, idx_key), keys, f"qwen scierc {c}")
            assert nck > 0, f"no alignment metadata for qwen scierc {c}"
        mb = read_jsonl(QDIR / "scierc" / "main.jsonl", idx_key)
        P["main"], miss["main"] = aligned(mb, keys, "qwen scierc main")
        for r in ("rep1", "rep2"):
            f = QDIR / "scierc" / f"main_{r}.jsonl"
            if f.exists():
                P[f"main_{r}"], miss[f"main_{r}"] = aligned(read_jsonl(f, idx_key), keys, f"qwen scierc main_{r}")
    else:
        rd = RES / "scierc"
        files = {"no_schema": "prompt_abl_generic_ner_gpt-oss-120b-medium.jsonl",
                 "names_only": "prompt_abl_minimal_schema_gpt-oss-120b-medium.jsonl",
                 "full_schema": "prompt_abl_schema_aligned_gpt-oss-120b-medium.jsonl",
                 "restricted": "v7_prompt_abl_restricted_schema_gpt-oss-120b-medium.jsonl",
                 "enum_no_schema": "constrained_generic.jsonl",
                 "enum_full_schema": "constrained_schema_aligned.jsonl"}
        for c, f in files.items():
            P[c], miss[c] = aligned(read_jsonl(rd / f, idx_key), keys, f"gpt-oss scierc {c}")
        P["main"], miss["main"] = [list(x) for x in S["ours"]], 0
        for r in ("rep1", "rep2"):
            P[f"main_{r}"], miss[f"main_{r}"] = extractions(rd / f"extractions_gpt-oss-120b-medium_{r}.json", S["ids"]), 0
    return P, miss


def main_preds(model, ls):
    S = label_set(ls)
    if model == "gptoss":
        return [list(x) for x in S["ours"]], 0
    if ls == "scierc":
        return aligned(read_jsonl(QDIR / "scierc" / "main.jsonl", idx_key), list(range(len(S["gold"]))), "qwen scierc main")
    if ls == "docred":
        return aligned(read_jsonl(QDIR / "docred" / "main.jsonl"), S["ids"], "qwen docred main")
    if ls == "genia":
        return aligned(read_jsonl(QDIR / "genia" / "main.jsonl"), [str(i) for i in range(len(S["gold"]))], "qwen genia main")
    d = ls.split("_", 1)[1]
    return aligned(read_jsonl(QDIR / "crossner" / f"{d}.jsonl"), [f"{d}:{i}" for i in range(len(S["gold"]))], f"qwen crossner {d}")


def genia_guided(model):
    S = label_set("genia")
    if model == "gptoss":
        return [list(x) for x in S["llm_extra"]["with convention paragraph"]], 0
    f = QDIR / "genia" / "cellline.jsonl"
    if not f.exists():
        return None, None
    by = read_jsonl(f)
    keys = [str(i) for i in range(len(S["gold"]))]
    if len(by) < len(keys):
        return None, len(keys) - len(by)            # run not finished: do not score a part
    return aligned(by, keys, "qwen genia cellline")


def docred_ablation_preds(model):
    S = label_set("docred")
    out = {}
    for c, f in (("no_schema", "generic_ner"), ("full_schema", "schema_aligned")):
        if model == "qwen":
            by = read_jsonl(QDIR / "docred" / f"{c}.jsonl")
        else:
            by = read_jsonl(RES / "docred" / f"prompt_abl_{f}_docred.jsonl")
            extra = read_jsonl(G3 / f"docred_abl_{c}.jsonl")
            assert not set(by) & set(extra), "G3 overlaps the first 250 documents"
            by.update(extra)
        out[c] = aligned(by, S["ids"], f"{model} docred {c}")[0]
    return out


# ── sections ────────────────────────────────────────────────────────────────

def sec_A_to_E():
    """SciERC schema conditions, contrasts, retained vs other types, three type prompt, allowed labels."""
    S = label_set("scierc")
    gold = S["gold"]
    canon = C.CANON_SCIERC
    retained_gold = [[(x, t) for x, t in g if canon(t) in KEEP] for g in gold]
    other_gold = [[(x, t) for x, t in g if canon(t) not in KEEP] for g in gold]
    out = {"n_docs": len(gold), "n_gold_raw": sum(len(g) for g in gold),
           "n_gold_collapsed": sum(len(C.collapse(g)) for g in gold),
           "n_gold_retained": sum(len(C.collapse(g)) for g in retained_gold)}
    for model in MODELS:
        P, miss = scierc_conditions(model)
        cnt, M = {}, {"missing": miss, "conditions": {}, "contrasts": {}, "per_type": {}}
        for c, preds in P.items():
            cc, n, pt = score(preds, gold)
            cnt[c] = cc
            M["conditions"][c] = {**summ(cc, n), **labels_stats(preds, C.CANON_SCIERC, gold)}
            M["per_type"][c] = {t: dict(v) for t, v in pt.items()}
        # B: schema contrasts
        for a, b in (("full_schema", "no_schema"), ("names_only", "no_schema"), ("full_schema", "names_only"),
                     ("main", "full_schema")):
            M["contrasts"][f"{a}-{b}"] = {m: diff(cnt[a], cnt[b], m) for m in MODES}
        M["contrasts"]["full_schema-no_schema"]["conf_minus_det_fuzzy"] = diff_of_diffs(
            cnt["full_schema"]["conf_fuzzy"], cnt["no_schema"]["conf_fuzzy"],
            cnt["full_schema"]["det_fuzzy"], cnt["no_schema"]["det_fuzzy"])
        # C: where the extra correctly typed mentions come from, full minus none, by gold type
        tc = {c: {t: v.get("type_correct", 0) for t, v in M["per_type"][c].items()} for c in ("no_schema", "full_schema")}
        extra = {t: tc["full_schema"].get(t, 0) - tc["no_schema"].get(t, 0) for t in tc["full_schema"]}
        M["extra_type_correct_full_minus_none"] = {
            "by_type": extra, "total": sum(extra.values()),
            "retained_types": sum(v for t, v in extra.items() if canon(t) in KEEP),
            "other_types": sum(v for t, v in extra.items() if canon(t) not in KEEP)}
        for grp, g in (("retained", retained_gold), ("other", other_gold)):
            ca, _, _ = score(P["full_schema"], g)
            cb, _, _ = score(P["no_schema"], g)
            M.setdefault("type_acc_by_group", {})[grp] = {
                c: summ(x)["type_acc_given_det"] for c, x in (("full_schema", ca), ("no_schema", cb))}
        # D: three type prompt on the retained gold
        P["full_schema_type_filtered"] = [[(x, t) for x, t in d if canon(t) in KEEP] for d in P["full_schema"]]
        rc, R = {}, {}
        for c in ("no_schema", "full_schema", "restricted", "full_schema_type_filtered"):
            cc, n, pt = score(P[c], retained_gold)
            rc[c] = cc
            R[c] = {**summ(cc, n), "recall_by_type": {t: r6(v.get("aligned", 0) / v["gold"]) for t, v in pt.items() if v.get("gold")}}
        for a, b in (("restricted", "full_schema"), ("restricted", "no_schema"), ("restricted", "full_schema_type_filtered")):
            d = {m: diff(rc[a], rc[b], m) for m in ("det_exact", "det_fuzzy", "det_lenient")}
            pa, pb = C.f1_from(rc[a]["det_fuzzy"]), C.f1_from(rc[b]["det_fuzzy"])
            d["delta_precision_fuzzy"] = r6(pa["precision"] - pb["precision"])
            d["delta_recall_fuzzy"] = r6(pa["recall"] - pb["recall"])
            R[f"{a}-{b}"] = d
        # recall by gold type over all six types, three type prompt vs full and none (the drop)
        rec = {c: {t: (v.get("aligned", 0), v["gold"]) for t, v in M["per_type"][c].items()}
               for c in ("no_schema", "full_schema", "restricted")}
        drop = {}
        for base in ("full_schema", "no_schema"):
            for grp, sel in (("retained", lambda t: canon(t) in KEEP), ("deleted", lambda t: canon(t) not in KEEP)):
                hb = sum(rec[base][t][0] for t in rec[base] if sel(t))
                hr = sum(rec["restricted"][t][0] for t in rec["restricted"] if sel(t))
                drop[f"vs_{base}_{grp}"] = r6(1 - hr / hb) if hb else None
            drop[f"vs_{base}_by_type"] = {t: r6(1 - rec["restricted"][t][0] / rec[base][t][0])
                                          for t in rec[base] if rec[base][t][0]}
        R["recall_drop"] = drop
        R["recall_by_type_all_six"] = {c: {t: r6(a / g) for t, (a, g) in rec[c].items()} for c in rec}
        M["three_types"] = R
        # E: allowed labels
        E = {}
        for a, b in (("enum_full_schema", "full_schema"), ("enum_no_schema", "no_schema"),
                     ("names_only", "enum_no_schema"), ("enum_full_schema", "enum_no_schema")):
            E[f"{a}-{b}"] = {m: diff(cnt[a], cnt[b], m) for m in MODES}
        M["allowed_labels"] = E
        # O: decoding variance (three runs of the main prompt), same scorer
        runs = [c for c in ("main", "main_rep1", "main_rep2") if c in P and not miss.get(c)]
        if len(runs) == 3:
            V = {}
            for m in MODES:
                vals = [C.f1_from(cnt[c][m])["f1"] for c in runs]
                V[m] = {"values": [r6(v) for v in vals], "mean": r6(statistics.mean(vals)),
                        "sd": r6(statistics.stdev(vals)), "range": r6(max(vals) - min(vals))}
            M["decoding_variance"] = V
        else:
            M["decoding_variance"] = {"status": f"runs available: {runs}; missing counts {[miss.get(c) for c in ('main_rep1', 'main_rep2')]}"}
        out[model] = M
    return out


def sec_F():
    """DocRED, all 998 dev documents: no schema vs full schema."""
    S = label_set("docred")
    gold = S["gold"]
    cd = C.CANON_DOCRED
    out = {"n_docs": len(gold), "n_gold_collapsed": sum(len(C.collapse(g)) for g in gold),
           "gold_mean_tokens": r6(np.mean([len(x.split()) for g in gold for x, _ in C.collapse(g)]))}
    for model in MODELS:
        P = docred_ablation_preds(model)
        cnt, M = {}, {}
        for c, preds in P.items():
            cc, n, pt = score(preds, gold, cd)
            cnt[c] = cc
            M[c] = {**summ(cc, n), **labels_stats(preds, cd, gold),
                    "mean_tokens_per_pred": r6(np.mean([len(x.split()) for d in preds for x, _ in C.collapse(d)])),
                    "concept_labels": sum(str(t).strip().lower() == "concept" for d in preds for _, t in d),
                    "per_type": {t: dict(v) for t, v in pt.items()}}
        M["full_schema-no_schema"] = {m: diff(cnt["full_schema"], cnt["no_schema"], m) for m in MODES}
        M["full_schema-no_schema"]["conf_minus_det_fuzzy"] = diff_of_diffs(
            cnt["full_schema"]["conf_fuzzy"], cnt["no_schema"]["conf_fuzzy"],
            cnt["full_schema"]["det_fuzzy"], cnt["no_schema"]["det_fuzzy"])
        out[model] = M
    return out


def sec_G_H():
    """Main prompt vs the strongest trained extractor on 8 label sets; SciERC all systems; per type."""
    out = {}
    for ls in ["scierc", "docred", "genia"] + [f"crossner_{d}" for d in DOMAINS]:
        S = label_set(ls)
        block = {"n_units": len(S["gold"]), "n_gold_collapsed": sum(len(C.collapse(g)) for g in S["gold"])}
        for model in MODELS:
            preds, nm = main_preds(model, ls)
            S2 = dict(S)
            S2["ours"] = preds
            S2["llm_extra"] = dict(S["llm_extra"]) if (ls == "scierc" and model == "qwen") else ({} if model == "qwen" else S["llm_extra"])
            res, _ = C.run_label_set(S2, NB)
            ent = {"n_missing_scored_empty": nm, "ours": {m: {k: r6(v) for k, v in e.items()} for m, e in res["ours"].items() if isinstance(e, dict)},
                   "n_pred": res["ours"]["n_pred"],
                   "margins": {m: {k: r6(v) for k, v in d.items()} for m, d in res["margins"].items()},
                   "per_type": res["ours_per_type"]}
            cc, _, _ = score(preds, S["gold"], S["canon"])
            ent["type_acc_given_det"] = summ(cc)["type_acc_given_det"]
            if model == "gptoss":
                ent["llm_extra"] = {k: {**{m: {kk: r6(vv) for kk, vv in e.items()} for m, e in v.items()
                                           if isinstance(e, dict) and m in MODES}, "n_pred": v["n_pred"]}
                                    for k, v in res["llm_extra"].items()}
                ent["llm_extra_margins"] = {k: {m: {kk: r6(vv) for kk, vv in d.items()} for m, d in v.items()}
                                            for k, v in res.get("llm_extra_margins", {}).items()}
            block[model] = ent
            if model == "gptoss":                    # the trained extractors are the same for both models
                block["systems"] = {s: {th: {**{m: {k: r6(v) for k, v in e[m].items()} for m in MODES if m in e},
                                             "n_pred": e["n_pred"], "typed": e["typed"],
                                             **({"per_type": e["per_type"]} if "per_type" in e else {})}
                                        for th, e in by.items()} for s, by in res["systems"].items()}
                block["strongest"] = res["strongest"]
        out[ls] = block
    return out


def sec_H_offsets():
    """SciERC token-offset span F1 (first occurrence and every occurrence) for every system."""
    import run_span_protocol_eval as sp
    gold = sp.load_gold()
    order = list(gold.keys())
    S = label_set("scierc")
    assert order == [str(i) for i in S["ids"]] or order == S["ids"], "SciERC order differs"

    def as_map(preds):
        return {order[i]: [x for x, _ in preds[i]] for i in range(len(order))}
    systems = {}
    for model in MODELS:
        systems[model] = {"-": as_map(main_preds(model, "scierc")[0])}
    for s, by in S["baselines"].items():
        systems[s] = {th: as_map(p) for th, p in by.items()}
    for s, p in S["llm_extra"].items():
        systems[s] = {"-": as_map(p)}
    out = {}
    for mode in ("first", "all"):
        for s, by in systems.items():
            per = {th: sp.score(p, gold, mode) for th, p in by.items()}
            best = max(per, key=lambda t: per[t]["f1"])
            out.setdefault(mode, {})[s] = {"best_threshold": best, **{k: r6(v) for k, v in per[best].items()}}
    return out


def sec_I():
    """Matched inputs on SciERC: names-only prompt vs extractors given names; full prompt vs GLiNER2 with definitions."""
    S = label_set("scierc")
    gold = S["gold"]
    names_ex = ["GLiNER2", "NuNER Zero", "GLiNER-large", "spaCy"]
    base = {}
    for s, by in S["baselines"].items():
        for th, p in by.items():
            typed = th in S["typed"].get(s, set())
            base[(s, th)] = score(p, gold, C.CANON_SCIERC, C.CANON_SCIERC, typed)[0]

    def best(systems, m):
        c = [(s, th) for (s, th), x in base.items() if s in systems and m in x]
        return max(c, key=lambda k: C.f1_from(base[k][m])["f1"])
    out = {}
    for model in MODELS:
        P, _ = scierc_conditions(model)
        M = {}
        for label, cond, systems in (("names_only_vs_names_extractors", "names_only", names_ex),
                                     ("full_schema_vs_gliner2_definitions", "full_schema", ["GLiNER2 (descriptions)"]),
                                     ("names_only_vs_gliner2_definitions", "names_only", ["GLiNER2 (descriptions)"])):
            co = score(P[cond], gold)[0]
            M[label] = {}
            for m in ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"):
                k = best(systems, m)
                M[label][m] = {"baseline": k[0], "threshold": k[1], "baseline_f1": r6(C.f1_from(base[k][m])["f1"]),
                               "ours_f1": r6(C.f1_from(co[m])["f1"]), **diff(co, base[k], m)}
        out[model] = M
    # what definitions add to GLiNER2 (best conformance threshold), per label set
    return out


def sec_K():
    """GENIA recall by type, with and without the cell line paragraph; the named-line split."""
    S = label_set("genia")
    gold = S["gold"]
    NEW = ["u937", "thp-1", "thp1", "k562", "hl-60", "hl60"]
    OLD = ["hela", "jurkat", "nih 3t3", "nih3t3"]

    def recall_split(preds, names):
        hit, tot = Counter(), Counter()
        for p, g in zip(preds, gold):
            pc, gc = C.collapse(p), C.collapse(g)
            pn, gn = [x for x, _ in pc], [x for x, _ in gc]
            matched = {j for _, j in (ac.MATCHERS["fuzzy"](pn, gn)[0] if pn and gn else [])}
            for j, (x, t) in enumerate(gc):
                if C.squash(t) != "cellline":
                    continue
                grp = "names" if any(nm in x for nm in names) else "other"
                tot[grp] += 1
                hit[grp] += j in matched
        return {k: {"gold": tot[k], "recovered": hit[k], "recall": r6(hit[k] / tot[k])} for k in tot}
    out = {"n_sentences": len(gold), "n_empty_gold": sum(1 for g in gold if not g),
           "gold_by_type": dict(Counter(t for g in gold for _, t in C.collapse(g)))}
    for model in MODELS:
        M = {}
        runs = {"original": main_preds(model, "genia")[0]}
        gp, gm = genia_guided(model)
        if gp is None:
            M["status"] = f"cell line run not complete ({gm} missing)" if gm else "cell line run not started"
        else:
            runs["with_paragraph"] = gp
        cnt = {}
        for name, preds in runs.items():
            cc, n, pt = score(preds, gold, C.squash)
            cnt[name] = cc
            M[name] = {**summ(cc, n),
                       "recall_by_type": {t: r6(v.get("aligned", 0) / v["gold"]) for t, v in pt.items() if v.get("gold")},
                       "typed_recall_by_type": {t: r6(v.get("type_correct", 0) / v["gold"]) for t, v in pt.items() if v.get("gold")},
                       "type_acc_by_type": {t: r6(v["type_correct"] / v["aligned"]) for t, v in pt.items() if v.get("aligned")}}
            M[name]["cell_line_split_new_names"] = recall_split(preds, NEW)
            M[name]["cell_line_split_any_named"] = recall_split(preds, NEW + OLD)
        if "with_paragraph" in cnt:
            M["with_paragraph-original"] = {m: diff(cnt["with_paragraph"], cnt["original"], m) for m in MODES}
        out[model] = M
    return out


def sec_L():
    """Scoring choices: label maps; repeated mentions; extractor default threshold; DocRED every surface form."""
    out = {}
    sc_gold, dr_gold = label_set("scierc")["gold"], label_set("docred")["gold"]
    maps = {"tier0": (make_canon("scierc", 0), make_canon("docred", 0)),
            "tier1": (C.CANON_SCIERC, C.CANON_DOCRED),
            "tier2": (make_canon("scierc", 2), make_canon("docred", 2)),
            "raw": (C.squash, C.squash)}
    for model in MODELS:
        P, _ = scierc_conditions(model)
        D = docred_ablation_preds(model)
        M = {"label_map_schema_effect_conf_fuzzy": {}}
        for name, (cs, cdr) in maps.items():
            row = {}
            for ls, preds, gold, cn in (("scierc", P, sc_gold, cs), ("docred", D, dr_gold, cdr)):
                a = score(preds["full_schema"], gold, cn)[0]
                b = score(preds["no_schema"], gold, cn)[0]
                row[ls] = {"full": r6(C.f1_from(a["conf_fuzzy"])["f1"]), "none": r6(C.f1_from(b["conf_fuzzy"])["f1"]),
                           **diff(a, b, "conf_fuzzy")}
            M["label_map_schema_effect_conf_fuzzy"][name] = row
        out[model] = M
    # repeated-mention conventions, SciERC exact margin over the strongest extractor under each convention
    bsc = ac.load_scierc("nuner", "0.01")
    S = label_set("scierc")
    gold_mention = [[(" ".join(d.tokens[s:e + 1]), t) for s, e, t in d.gold_spans] for d in bsc.docs]

    def conv(preds, cp, cg, mode="exact"):
        rows = []
        for p, gd, gm in zip(preds, S["gold"], gold_mention):
            pp = C.collapse(p) if cp else C.no_collapse(p)
            gg = C.collapse(gd) if cg else C.no_collapse(gm)
            pn, gn = [x for x, _ in pp], [x for x, _ in gg]
            tp = len(ac.MATCHERS[mode](pn, gn)[0]) if pn and gn else 0
            rows.append((tp, len(pn) - tp, len(gn) - tp))
        return np.array(rows, dtype=np.int64)
    out["n_gold_every_occurrence"] = sum(len(g) for g in gold_mention)
    for label, cp, cg in (("both collapsed", True, True), ("gold collapsed only", False, True),
                          ("predictions collapsed only", True, False), ("neither collapsed", False, False)):
        best = None
        for s, by in S["baselines"].items():
            for th, p in by.items():
                f = C.f1_from(conv(p, cp, cg))["f1"]
                if best is None or f > best[2]:
                    best = (s, th, f)
        for model in MODELS:
            of = C.f1_from(conv(main_preds(model, "scierc")[0], cp, cg))["f1"]
            out[model].setdefault("repeat_conventions_exact", {})[label] = {
                "ours": r6(of), "baseline": best[0], "threshold": best[1], "baseline_f1": r6(best[2]), "margin": r6(of - best[2])}
    # extractor library default threshold (GLiNER-large at 0.5) on SciERC, exact detection
    gl05 = score(S["baselines"]["GLiNER-large"]["0.5"], S["gold"], typed=False)[0]
    for model in MODELS:
        co = score(main_preds(model, "scierc")[0], S["gold"])[0]
        out[model]["gliner_default_0.5_exact"] = {"gliner_f1": r6(C.f1_from(gl05["det_exact"])["f1"]), **diff(co, gl05, "det_exact")}
    # DocRED gold built from every surface form of every entity
    D = label_set("docred")
    raw = json.load(open(ROOT / "data" / "raw" / "docred" / "dev.json", encoding="utf-8"))
    assert len(raw) == len(D["gold"])
    gold_all = [[(m.get("name", ""), m.get("type", "UNK")) for v in d.get("vertexSet", []) for m in v] for d in raw]
    out["docred_n_gold_every_form"] = sum(len(C.collapse(g)) for g in gold_all)
    bases = {}
    for s, by in D["baselines"].items():
        cp = D["canon_by_system"].get(s, C.CANON_DOCRED)
        for th, p in by.items():
            typed = th in D["typed"].get(s, set())
            bases[(s, th)] = score(p, gold_all, cp, C.CANON_DOCRED, typed)[0]
    for model in MODELS:
        co = score(main_preds(model, "docred")[0], gold_all, C.CANON_DOCRED)[0]
        R = {}
        for m in ("det_exact", "det_fuzzy", "conf_fuzzy"):
            k = max((k for k, x in bases.items() if m in x), key=lambda k: C.f1_from(bases[k][m])["f1"])
            R[m] = {"baseline": k[0], "threshold": k[1], "baseline_f1": r6(C.f1_from(bases[k][m])["f1"]),
                    "ours_f1": r6(C.f1_from(co[m])["f1"]), **diff(co, bases[k], m)}
        out[model]["docred_every_surface_form"] = R
    return out


def sec_M():
    """Grounding: share of predicted strings found verbatim in the text given to the model."""
    loaders = [("scierc", lambda: ac.load_scierc("nuner", "0.01")), ("docred", lambda: ac.load_docred("spacy")),
               ("genia", lambda: ac.load_genia("0.4"))] + [(f"crossner_{d}", (lambda d=d: ac.load_crossner(d))) for d in DOMAINS]
    out = {}
    for ls, fn in loaders:
        b = fn()
        S = label_set(ls)
        assert len(b.docs) == len(S["gold"]), ls
        if ls in ("scierc", "docred"):
            assert [d.doc_id for d in b.docs] == S["ids"], ls
        row = {"gold_not_in_source": sum(g[0].lower() not in d.text.lower() for d in b.docs for g in d.gold),
               "n_gold": sum(len(d.gold) for d in b.docs)}
        for model in MODELS:
            preds = main_preds(model, ls)[0]
            gr = ung = uc = 0
            for d, p in zip(b.docs, preds):
                tl = d.text.lower()
                gn = {ac.norm(g[0]) for g in d.gold}
                for name, _ in p:
                    if str(name).lower() in tl:
                        gr += 1
                    else:
                        ung += 1
                        uc += ac.norm(name) in gn
            row[model] = {"n_pred": gr + ung, "grounded": gr, "grounded_rate": r6(gr / (gr + ung)) if gr + ung else None,
                          "ungrounded_correct": uc}
        out[ls] = row
    for model in MODELS:
        out[f"{model}_total"] = {"n_pred": sum(out[ls][model]["n_pred"] for ls, _ in loaders),
                                 "ungrounded_correct": sum(out[ls][model]["ungrounded_correct"] for ls, _ in loaders),
                                 "grounded_rate_min": min(out[ls][model]["grounded_rate"] for ls, _ in loaders),
                                 "grounded_rate_max": max(out[ls][model]["grounded_rate"] for ls, _ in loaders)}
    return out


def sec_N(G):
    """SciERC margins without the documents that contain the span-rule illustration of the main prompt."""
    S = label_set("scierc")
    bsc = ac.load_scierc("nuner", "0.01")
    excl = [i for i, d in enumerate(bsc.docs) if "morphological analysis" in " ".join(d.tokens).lower()]
    keep = [i for i in range(len(bsc.docs)) if i not in excl]
    sub = lambda L: [L[i] for i in keep]  # noqa: E731
    out = {"excluded_docs": excl, "n_docs": len(keep)}
    for model in MODELS:
        co = score(sub(main_preds(model, "scierc")[0]), sub(S["gold"]))[0]
        R = {}
        for m in MODES:
            st = G["scierc"]["strongest"][m]
            typed = st["threshold"] in S["typed"].get(st["system"], set())
            cb = score(sub(S["baselines"][st["system"]][st["threshold"]]), sub(S["gold"]),
                       S["canon_by_system"].get(st["system"], C.CANON_SCIERC), C.CANON_SCIERC, typed)[0]
            R[m] = {"baseline": st["system"], "threshold": st["threshold"], **diff(co, cb, m)}
        out[model] = R
    return out


def sec_K2():
    """What type definitions add to GLiNER2 (best conformance threshold) on SciERC, DocRED, GENIA."""
    out = {}
    for ls in ("scierc", "docred", "genia"):
        S = label_set(ls)
        row = {}
        for s in ("GLiNER2", "GLiNER2 (descriptions)"):
            best = None
            for th in S["typed"].get(s, set()):
                cc = score(S["baselines"][s][th], S["gold"], S["canon"])[0]
                f = C.f1_from(cc["conf_fuzzy"])["f1"]
                if best is None or f > best[1]:
                    best = (th, f)
            row[s] = {"threshold": best[0], "conf_fuzzy": r6(best[1])}
        row["gain"] = r6(row["GLiNER2 (descriptions)"]["conf_fuzzy"] - row["GLiNER2"]["conf_fuzzy"])
        out[ls] = row
    return out


def sec_R():
    """Checks asked for by review round 1, all from stored replies.
    oracle: the no schema labels mapped to the gold type they most often align with (fuzzy), fitted on the
      same outputs (in sample) and on the other units only (cross fitted); an upper bound on what the
      model's own labels could give without a schema.
    labels: distinct no schema labels as written, after removing spaces/hyphens/underscores, after tier 1 map.
    genia_without_new_names: the paragraph effect with every gold and predicted string that contains a line
      name first given in the paragraph (U937, THP-1, K562, HL-60) removed.
    docred_every_form: the DocRED schema effect with every name of an entity as gold.
    deleted_type_hits: predictions aligned with gold mentions of the three deleted types (SciERC, all gold)."""
    out = {}
    canon_g = {"scierc": C.CANON_SCIERC, "docred": C.CANON_DOCRED}

    def pairs_by_unit(preds, gold, cg):
        res = []
        for p, g in zip(preds, gold):
            pc, gc = C.collapse(p), C.collapse(g)
            pn, gn = [x for x, _ in pc], [x for x, _ in gc]
            al = ac.MATCHERS["fuzzy"](pn, gn)[0] if pn and gn else []
            res.append([(C.squash(pc[i][1]) if pc[i][1] is not None else "", cg(gc[j][1])) for i, j in al])
        return res

    def fit(units):
        cnt = {}
        for u in units:
            for lab, gt in u:
                cnt.setdefault(lab, Counter())[gt] += 1
        return cnt

    def best(cnt):
        return {lab: c.most_common(1)[0][0] for lab, c in cnt.items() if c}

    for model in MODELS:
        P, _ = scierc_conditions(model)
        D = docred_ablation_preds(model)
        M = {}
        for ls, preds, gold in (("scierc", P, label_set("scierc")["gold"]), ("docred", D, label_set("docred")["gold"])):
            cg = canon_g[ls]
            pu = pairs_by_unit(preds["no_schema"], gold, cg)
            total = fit(pu)
            omap = best(total)
            ins = score(preds["no_schema"], gold, lambda t: omap.get(C.squash(t), "__none__"), cg)[0]
            # cross fitted: each unit scored with a map fitted on all other units
            rows = np.zeros((len(gold), 3), dtype=np.int64)
            for k, (p, g) in enumerate(zip(preds["no_schema"], gold)):
                loo = {lab: Counter(c) for lab, c in total.items()}
                for lab, gt in pu[k]:
                    loo[lab][gt] -= 1
                lm = best({lab: +c for lab, c in loo.items()})
                rows[k] = score([p], [g], lambda t: lm.get(C.squash(t), "__none__"), cg)[0]["conf_fuzzy"][0]
            full = score(preds["full_schema"], gold, cg)[0]
            none = score(preds["no_schema"], gold, cg)[0]
            R = {"n_labels_mapped": len(omap),
                 "full_conf": r6(C.f1_from(full["conf_fuzzy"])["f1"]),
                 "none_conf_tier1": r6(C.f1_from(none["conf_fuzzy"])["f1"]),
                 "none_conf_oracle": r6(C.f1_from(ins["conf_fuzzy"])["f1"]),
                 "none_conf_oracle_crossfit": r6(C.f1_from(rows)["f1"]),
                 "none_type_acc_oracle": summ(ins)["type_acc_given_det"],
                 "full_type_acc": summ(full)["type_acc_given_det"],
                 "full-none_oracle": diff(full, ins, "conf_fuzzy"),
                 "full-none_oracle_crossfit": {k: r6(v) for k, v in C.bootstrap_diff(full["conf_fuzzy"], rows, NB).items()},
                 "top_map": sorted(((lab, omap[lab], sum(total[lab].values())) for lab in omap), key=lambda x: -x[2])[:15]}
            if ls == "scierc":
                nam = score(P["names_only"], gold, cg)[0]
                R["names_only_conf"] = r6(C.f1_from(nam["conf_fuzzy"])["f1"])
                R["names_only-none_oracle"] = diff(nam, ins, "conf_fuzzy")
            M[f"oracle_{ls}"] = R
        labs = [str(t).strip().lower() for d in P["no_schema"] for _, t in d if t is not None]
        M["labels_no_schema"] = {"as_written": len(set(labs)), "squashed": len({C.squash(x) for x in labs}),
                                 "tier1": len({C.CANON_SCIERC(x) for x in labs})}
        # deleted-type hits of the three type prompt (all six types of gold)
        gold = label_set("scierc")["gold"]
        dg = [[(x, t) for x, t in g if C.CANON_SCIERC(t) not in KEEP] for g in gold]
        hits = {}
        for c in ("full_schema", "restricted"):
            cc = score(P[c], dg)[0]
            hits[c] = {"pred": int(sum(len(C.collapse(p)) for p in P[c])), "aligned_with_deleted_gold": int(cc["det_fuzzy"][:, 0].sum()),
                       "n_deleted_gold": int(sum(len(C.collapse(g)) for g in dg))}
        M["deleted_type_hits"] = hits
        out[model] = M
    # GENIA paragraph effect without the newly named lines
    S = label_set("genia")
    NEW = ["u937", "thp-1", "thp1", "k562", "hl-60", "hl60"]
    drop = lambda L: [[(x, t) for x, t in u if not any(nm in str(x).lower() for nm in NEW)] for u in L]  # noqa: E731
    g2 = drop(S["gold"])
    out["genia_n_gold_removed"] = sum(len(C.collapse(g)) for g in S["gold"]) - sum(len(C.collapse(g)) for g in g2)
    for model in MODELS:
        a = score(drop(genia_guided(model)[0]), g2, C.squash)[0]
        b = score(drop(main_preds(model, "genia")[0]), g2, C.squash)[0]
        out[model]["genia_without_new_names"] = {m: diff(a, b, m) for m in ("det_fuzzy", "conf_fuzzy")}
    # SciERC exact detection: margin over GLiNER-large at its best threshold (like for like with the default)
    S2 = label_set("scierc")
    gl = {th: score(p, S2["gold"], typed=False)[0] for th, p in S2["baselines"]["GLiNER-large"].items()}
    th = max(gl, key=lambda t: C.f1_from(gl[t]["det_exact"])["f1"])
    for model in MODELS:
        co = score(main_preds(model, "scierc")[0], S2["gold"])[0]
        out[model]["gliner_large_best_exact"] = {"threshold": th, "gliner_f1": r6(C.f1_from(gl[th]["det_exact"])["f1"]),
                                                 **diff(co, gl[th], "det_exact")}
    # main model: units whose reply had to be requested again, by reason (from the reply logs)
    ret = {}
    for f in sorted(QDIR.glob("*/*.raw.jsonl")):
        recs = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        units = {r["key"] for r in recs}
        model_side = {r["key"] for r in recs if r.get("outcome") in ("truncated", "empty_content", "unparseable")}
        cut = {r["key"] for r in recs if r.get("outcome") == "truncated"}
        ret[f"{f.parent.name}/{f.name[:-len('.raw.jsonl')]}"] = {"units": len(units), "model_side_retry": len(model_side),
                                                                 "cut_off": len(cut), "share": r6(len(model_side) / len(units))}
    out["qwen_retries"] = ret
    out["qwen_retries_total"] = {"units": sum(v["units"] for v in ret.values()),
                                 "model_side_retry": sum(v["model_side_retry"] for v in ret.values())}
    # DocRED schema effect with every name of an entity as gold
    raw = json.load(open(ROOT / "data" / "raw" / "docred" / "dev.json", encoding="utf-8"))
    gold_all = [[(m.get("name", ""), m.get("type", "UNK")) for v in d.get("vertexSet", []) for m in v] for d in raw]
    for model in MODELS:
        D = docred_ablation_preds(model)
        a = score(D["full_schema"], gold_all, C.CANON_DOCRED)[0]
        b = score(D["no_schema"], gold_all, C.CANON_DOCRED)[0]
        R = {m: diff(a, b, m) for m in ("det_exact", "det_fuzzy", "det_lenient", "conf_fuzzy")}
        for c, x in (("full", a), ("none", b)):
            f = C.f1_from(x["det_fuzzy"])
            R[f"{c}_det_fuzzy"] = {"precision": r6(f["precision"]), "recall": r6(f["recall"]), "f1": r6(f["f1"])}
        out[model]["docred_every_form_schema_effect"] = R
    return out



def sec_S(G):
    """Checks asked for by review round 2, all from stored replies.
    example_overlap: the example strings of the SciERC main and full schema prompts and of the DocRED main prompt
      (definitions, span rules and worked example) removed from gold and predictions (exact string, or with a
      final s); contrasts and margins over the strongest extractor recomputed on what remains.
    genia_without_all_new_names: the paragraph effect with the new line names and the five new cell type names removed.
    no_schema_label_sources: share of no schema labels that are one of the eight words of the no schema prompt;
      conformance when every label is mapped to the most frequent gold type (a floor for the learned map).
    retries: per condition share of units of the main model requested again; the schema contrasts on the units
      that needed no new request in either condition; the second model's re-sent replies.
    extractor_per_type: typing accuracy per SciERC type of every extractor at its best conformance threshold."""
    out = {}
    PR = ROOT / "prompts"
    import re as _re

    def examples(files):
        ex = set()
        for f in files:
            t = (PR / f).read_text(encoding="utf-8")
            for m in _re.finditer(r"\(e\.g\.,?\s*([^)]*)\)", t):
                for x in m.group(1).split(","):
                    x = x.strip().strip("'\"").strip()
                    if x:
                        ex.add(x.lower())
        return ex
    EXS = examples(["01_scierc_main.txt", "05_scierc_ablation.txt"])
    ov = json.load(open(HERE / "prompt_example_overlap.json", encoding="utf-8"))
    TAGS = {"loc", "misc", "num", "org", "per", "time", "material", "method", "metric", "task", "description",
            "relationships", "topics", "used-for", "evaluate-for"}
    # keep only strings that occur in the prompts actually sent (the overlap file also lists strings of an unused variant)
    TXS = " ".join((PR / f).read_text(encoding="utf-8") for f in ("01_scierc_main.txt", "05_scierc_ablation.txt")).lower()
    TXD = (PR / "02_docred_main.txt").read_text(encoding="utf-8").lower()
    EXS = {x for x in EXS if x in TXS}
    EXS |= {k.lower() for k in ov["scierc"]["examples"] if k.lower() not in TAGS and len(k) < 45 and k.lower() in TXS}
    EXD = {k.lower() for k in ov["docred"]["examples"] if k.lower() not in TAGS and len(k) < 45 and k.lower() in TXD}
    out["example_strings"] = {"scierc": sorted(EXS), "docred": sorted(EXD)}

    def dropper(EX):
        def isex(x):
            n = str(x).lower().strip()
            return n in EX or (n.endswith("s") and n[:-1] in EX) or (n.endswith("es") and n[:-2] in EX)
        return lambda L: [[(x, t) for x, t in u if not isex(x)] for u in L]

    def best_ext(S, gold, drop, m):
        best = None
        for s, by in S["baselines"].items():
            for th, p in by.items():
                typed = th in S["typed"].get(s, set())
                if m.startswith("conf") and not typed:
                    continue
                c = score(drop(p), gold, S["canon"], S["canon"], typed)[0]
                if m in c and (best is None or C.f1_from(c[m])["f1"] > best[2]):
                    best = (s, th, C.f1_from(c[m])["f1"], c)
        return best

    EO = {}
    for ls, EX in (("scierc", EXS), ("docred", EXD)):
        S = label_set(ls)
        drop = dropper(EX)
        g2 = drop(S["gold"])
        R = {"n_gold_before": sum(len(C.collapse(g)) for g in S["gold"]), "n_gold_after": sum(len(C.collapse(g)) for g in g2),
             "example_strings_in_gold": sorted({str(x).lower() for g in S["gold"] for x, _ in g} & EX)}
        bests = {m: best_ext(S, g2, drop, m) for m in ("det_fuzzy", "conf_fuzzy")}
        for model in MODELS:
            mp = score(drop(main_preds(model, ls)[0]), g2, S["canon"])[0]
            M = {f"margin_{m}": {"baseline": b[0], "threshold": b[1], "baseline_f1": r6(b[2]),
                                 "ours_f1": r6(C.f1_from(mp[m])["f1"]), **diff(mp, b[3], m)} for m, b in bests.items()}
            if ls == "scierc":
                P, _ = scierc_conditions(model)
                sc = {c: score(drop(P[c]), g2)[0] for c in ("no_schema", "names_only", "full_schema")}
            else:
                D = docred_ablation_preds(model)
                sc = {c: score(drop(D[c]), g2, C.CANON_DOCRED)[0] for c in ("no_schema", "full_schema")}
            for a, b in (("full_schema", "no_schema"), ("names_only", "no_schema"), ("full_schema", "names_only")):
                if a in sc and b in sc:
                    M[f"{a}-{b}"] = {m: diff(sc[a], sc[b], m) for m in ("det_fuzzy", "conf_fuzzy")}
            R[model] = M
        EO[ls] = R
    out["example_overlap"] = EO

    # GENIA: remove the new line names and the new cell type names of the paragraph
    S = label_set("genia")
    NEW = ["u937", "thp-1", "thp1", "k562", "hl-60", "hl60", "t lymphocyte", "monocyte", "b cell", "neutrophil",
           "erythroid progenitor"]
    drop = lambda L: [[(x, t) for x, t in u if not any(nm in str(x).lower() for nm in NEW)] for u in L]  # noqa: E731
    g2 = drop(S["gold"])
    GN = {"n_gold_removed": sum(len(C.collapse(g)) for g in S["gold"]) - sum(len(C.collapse(g)) for g in g2)}
    for model in MODELS:
        a_all, _, pa = score(genia_guided(model)[0], S["gold"], C.squash)
        b_all, _, pb = score(main_preds(model, "genia")[0], S["gold"], C.squash)
        a = score(drop(genia_guided(model)[0]), g2, C.squash)[0]
        b = score(drop(main_preds(model, "genia")[0]), g2, C.squash)[0]
        GN[model] = {"effect": {m: diff(a, b, m) for m in ("det_fuzzy", "conf_fuzzy")},
                     "extra_found_by_type": {t: int(pa[t].get("aligned", 0) - pb[t].get("aligned", 0)) for t in pa if t in pb},
                     "extra_typed_by_type": {t: int(pa[t].get("type_correct", 0) - pb[t].get("type_correct", 0)) for t in pa if t in pb},
                     "gold_by_type": {t: int(pa[t]["gold"]) for t in pa}}
    out["genia_without_all_new_names"] = GN

    # no schema labels: how many are words of the no schema prompt; floor for the learned map
    PW = {C.squash(w) for w in ("thing", "concept", "system", "method", "person", "organization", "location",
                                "technical term")}
    LS = {}
    for model in MODELS:
        P, _ = scierc_conditions(model)
        D = docred_ablation_preds(model)
        for ls, preds, gold, cg in (("scierc", P["no_schema"], label_set("scierc")["gold"], C.CANON_SCIERC),
                                    ("docred", D["no_schema"], label_set("docred")["gold"], C.CANON_DOCRED)):
            labs = [C.squash(t) for d in preds for _, t in C.collapse(d) if t is not None]
            top = Counter(cg(t) for g in gold for _, t in C.collapse(g)).most_common(1)[0][0]
            floor = score(preds, gold, lambda t: top, cg)[0]
            LS.setdefault(model, {})[ls] = {"n_labels": len(labs), "share_prompt_words": r6(sum(x in PW for x in labs) / len(labs)),
                                            "by_prompt_word": {w: sum(x == w for x in labs) for w in sorted(PW)},
                                            "most_frequent_gold_type": top,
                                            "conf_all_to_most_frequent": r6(C.f1_from(floor["conf_fuzzy"])["f1"])}
    out["no_schema_label_sources"] = LS

    # retries of the main model per unit, and the contrasts on units with none in either condition
    def retried(f):
        if not Path(f).exists():
            return None
        recs = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        return {r["key"] for r in recs if r.get("outcome") in ("truncated", "empty_content", "unparseable")}, {r["key"] for r in recs}
    RT = {}
    S = label_set("scierc")
    P, _ = scierc_conditions("qwen")
    rs = {c: retried(QDIR / "scierc" / f"{c}.raw.jsonl") for c in ("no_schema", "names_only", "full_schema")}
    for a, b in (("full_schema", "no_schema"), ("names_only", "no_schema"), ("full_schema", "names_only")):
        bad = {idx_key(k) for k in rs[a][0] | rs[b][0]}
        U = [i for i in range(len(S["gold"])) if i not in bad]
        sa = score([P[a][i] for i in U], [S["gold"][i] for i in U])[0]
        sb = score([P[b][i] for i in U], [S["gold"][i] for i in U])[0]
        RT[f"scierc {a}-{b}"] = {"n_units": len(U), **{m: diff(sa, sb, m) for m in ("det_fuzzy", "conf_fuzzy")}}
    S = label_set("docred")
    D = docred_ablation_preds("qwen")
    rd = {c: retried(QDIR / "docred" / f"{c}.raw.jsonl") for c in ("no_schema", "full_schema")}
    bad = rd["no_schema"][0] | rd["full_schema"][0]
    U = [i for i, k in enumerate(S["ids"]) if k not in bad]
    sa = score([D["full_schema"][i] for i in U], [S["gold"][i] for i in U], C.CANON_DOCRED)[0]
    sb = score([D["no_schema"][i] for i in U], [S["gold"][i] for i in U], C.CANON_DOCRED)[0]
    RT["docred full_schema-no_schema"] = {"n_units": len(U), **{m: diff(sa, sb, m) for m in ("det_fuzzy", "conf_fuzzy")}}
    # the second model: replies sent once more (SciERC, DocRED, CrossNER; GENIA empties kept as answers)
    sent, empty_again = {}, 0
    for f in sorted(GO.glob("g[12]/*.jsonl")):
        if f.name.endswith(".raw.jsonl") or f.name.startswith("genia"):
            continue
        L = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        sent[f"{f.parent.name}/{f.stem}"] = len(L)
        empty_again += sum(1 for r in L if not (r.get("result") or {}).get("entities"))
    RT["gptoss_resent"] = {"by_file": sent, "total": sum(sent.values()), "empty_again": empty_again}
    out["retries"] = RT

    # per type typing accuracy of every SciERC extractor at its best conformance threshold
    sy = G["scierc"]["systems"]
    PT = {}
    for s, by in sy.items():
        c = [t for t in by if "conf_fuzzy" in by[t] and "per_type" in by[t]]
        if not c:
            continue
        th = max(c, key=lambda t: by[t]["conf_fuzzy"]["f1"])
        PT[s] = {"threshold": th, **{t: {"found": v.get("aligned", 0), "typed": v.get("type_correct", 0),
                                         "acc": r6(v["type_correct"] / v["aligned"]) if v.get("aligned") else None}
                                     for t, v in by[th]["per_type"].items()}}
    out["extractor_per_type_scierc"] = PT
    return out

# ── checks against earlier score files ──────────────────────────────────────

def sec_Q(G):
    """Q: proper name share of gold (Table 1); best thresholds at a grid edge (Methods); DocRED main labels (Table 2)."""
    import analysis_label_geometry as alg
    benches = ac.load_all()
    proper = {}
    for n, b in benches.items():
        r = alg.schema_breadth(b, alg.sentence_starts(n))
        proper[n] = {"proper_name_share": r6(r["S1_proper_name_rate"]),
                     "denominator_not_sentence_initial": r["S1_denom_non_sentence_initial"],
                     "n_gold_spans": r["n_gold_mentions"]}
    edges = {}
    for ls, b in G.items():
        for s, by in b.get("systems", {}).items():
            ths = {}
            for th, e in by.items():
                try:
                    ths[float(th)] = e
                except (TypeError, ValueError):
                    pass
            if len(ths) < 2:
                continue
            grid = sorted(ths)
            for m in MODES:
                vals = {th: ths[th][m]["f1"] for th in grid if m in ths[th]}
                if not vals:
                    continue
                best = max(vals, key=lambda th: (vals[th], -th))
                edges.setdefault(ls, {}).setdefault(s, {})[m] = {
                    "best": best, "grid_min": grid[0], "grid_max": grid[-1], "n_grid": len(grid),
                    "at_top": best == grid[-1], "at_bottom": best == grid[0]}
    S = label_set("docred")
    dm = {}
    for model in MODELS:
        preds, _ = main_preds(model, "docred")
        st = labels_stats(preds, C.CANON_DOCRED, S["gold"])
        dm[model] = {k: st[k] for k in ("n_labels", "distinct_labels", "inside_schema", "top_labels")}
    return {"proper_names": proper, "threshold_edges": edges, "docred_main_labels": dm}


def checks(N):
    bad = []

    def eq(a, b, what, tol=1e-6):
        if a is None or b is None or abs(float(a) - float(b)) > tol:
            bad.append(f"{what}: {a} vs {b}")
    cons = json.load(open(ROOT / "analysis" / "data" / "consolidated.json"))
    if "G" in N:
        for ls in N["G"]:
            for m in MODES:
                eq(N["G"][ls]["gptoss"]["margins"][m]["diff"], cons[ls]["margins"][m]["diff"], f"gptoss margin {ls} {m}")
    return bad


def main():
    global NB
    ap = argparse.ArgumentParser()
    ap.add_argument("--nboot", type=int, default=5000)
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    NB = args.nboot
    path = HERE / "numbers.json"
    N = json.loads(path.read_text()) if (args.only and path.exists()) else {}
    run = lambda s: not args.only or s in args.only  # noqa: E731
    if run("A"):
        print("A to E, O: SciERC conditions", flush=True); N["A"] = sec_A_to_E()
    if run("F"):
        print("F: DocRED ablation", flush=True); N["F"] = sec_F()
    if run("G"):
        print("G, H, J: eight label sets", flush=True); N["G"] = sec_G_H()
    if run("H"):
        print("H: token offsets", flush=True); N["H_offsets"] = sec_H_offsets()
    if run("I"):
        print("I: matched inputs", flush=True); N["I"] = sec_I(); N["I_definitions_gain"] = sec_K2()
    if run("K"):
        print("K: GENIA", flush=True); N["K"] = sec_K()
    if run("L"):
        print("L: scoring choices", flush=True); N["L"] = sec_L()
    if run("M"):
        print("M: grounding", flush=True); N["M"] = sec_M()
    if run("N") and "G" in N:
        print("N: prompt overlap", flush=True); N["N"] = sec_N(N["G"])
    if run("Q") and "G" in N:
        print("Q: proper names, threshold edges, DocRED main labels", flush=True); N["Q"] = sec_Q(N["G"])
    if run("R"):
        print("R: review round 1 checks", flush=True); N["R"] = sec_R()
    if run("S") and "G" in N:
        print("S: review round 2 checks", flush=True); N["S"] = sec_S(N["G"])
    N["nboot"] = NB
    N["issues"] = sorted(set(ISSUES))
    bad = checks(N) if NB == 5000 else ["checks skipped: nboot is not 5000"]
    N["check_failures"] = bad
    path.write_text(json.dumps(N, indent=1, default=str), encoding="utf-8")
    print("\nissues:", *N["issues"], sep="\n  ")
    print("check failures:" if bad else "ALL CHECKS PASS", *bad[:40], sep="\n  ")
    print("wrote", path)


if __name__ == "__main__":
    main()
