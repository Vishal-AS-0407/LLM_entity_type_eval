"""Round-2 analyses of cached outputs (no model is run).

    python analysis/tools/round2_analyses.py  -> data/round2_analyses.json

Every score uses the article's scorer (consolidate.score_system: symmetric collapse,
greedy one-to-one alignment, exact / fuzzy>=80 / lenient) and its paired bootstrap
(consolidate.bootstrap_diff: 5,000 resamples, seed 42).

  A  DocRED prompt ablation by matching rule: how much of the detection effect survives
     boundary-insensitive (lenient) matching; span length per prompt; P and R.
  B  DocRED gold built from every mention string of each entity, not only the first.
  C  SciERC: label enumeration without the schema vs the names-only prompt (conformance).
  D  GENIA convention paragraph: cell_line recall split by whether the gold mention
     contains a cell-line name that the paragraph newly introduces.
  E  DocRED per-type type accuracy given detection (ours, GLiNER-large, spaCy).
  F  DocRED: are the 250 ablation documents representative of the 998?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER / "tools"))
import os  # noqa: E402
os.chdir(ROOT)

import consolidate as C  # noqa: E402
import analysis_common as ac  # noqa: E402

NB = 5000
OUT = {}


def scores(preds, gold, canon_p, canon_g, typed=True):
    c, n, pt = C.score_system(preds, gold, canon_p, canon_g, typed)
    return c, n, pt


def summary(c):
    return {m: {k: round(v, 6) if isinstance(v, float) else v for k, v in C.f1_from(a).items()}
            for m, a in c.items()}


def diff(ca, cb, metric):
    r = C.bootstrap_diff(ca[metric], cb[metric], NB)
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}


# ── A  DocRED ablation by matching rule ─────────────────────────────────────
from recompute_f1_conformance import load_docred as abl_docred  # noqa: E402
_, ddocs, dgt, dconds, _ = abl_docred()
A = {"n_docs": len(ddocs)}
cnt = {}
for cond in ("generic_ner", "schema_aligned"):
    c, n, _ = scores(dconds[cond], dgt, C.CANON_DOCRED, C.CANON_DOCRED)
    cnt[cond] = c
    toks = [len(x.split()) for doc in dconds[cond] for x, _ in C.collapse(doc)]
    A[cond] = {"n_pred": n, "mean_tokens_per_pred": round(float(np.mean(toks)), 3), **summary(c)}
gtoks = [len(x.split()) for doc in dgt for x, _ in C.collapse(doc)]
A["gold_mean_tokens"] = round(float(np.mean(gtoks)), 3)
A["full_minus_none"] = {m: diff(cnt["schema_aligned"], cnt["generic_ner"], m)
                        for m in ("det_exact", "det_fuzzy", "det_lenient", "conf_fuzzy")}
# no-schema output without the predictions it labeled "concept"
noc = [[(x, t) for x, t in doc if str(t).strip().lower() != "concept"] for doc in dconds["generic_ner"]]
c, n, _ = scores(noc, dgt, C.CANON_DOCRED, C.CANON_DOCRED)
A["generic_without_concept"] = {"n_pred": n, **summary(c)}
OUT["A_docred_ablation_by_matching"] = A

# ── B  DocRED gold from every mention string ────────────────────────────────
D = C.load_docred()
raw = json.load(open(ROOT / "data" / "raw" / "docred" / "dev.json", encoding="utf-8"))
assert len(raw) == len(D["gold"])
gold_all = []
for d in raw:
    g = []
    for vertex in d.get("vertexSet", []):
        for m in vertex:
            g.append((m.get("name", ""), m.get("type", "UNK")))
    gold_all.append(g)
B = {"n_gold_first_mention": sum(len(C.collapse(g)) for g in D["gold"]),
     "n_gold_all_mentions": sum(len(C.collapse(g)) for g in gold_all)}
for label, gold in (("first_mention", D["gold"]), ("all_mentions", gold_all)):
    co, _, _ = scores(D["ours"], gold, C.CANON_DOCRED, C.CANON_DOCRED)
    res = {"ours": summary(co), "margins": {}}
    for metric in ("det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"):
        best = None
        for sysname, by_th in D["baselines"].items():
            canon_p = D["canon_by_system"].get(sysname, C.CANON_DOCRED)
            for th, preds in by_th.items():
                typed = th in D["typed"].get(sysname, set())
                if metric.startswith("conf") and not typed:
                    continue
                cb, _, _ = scores(preds, gold, canon_p, C.CANON_DOCRED, typed)
                f = C.f1_from(cb[metric])["f1"]
                if best is None or f > best[2]:
                    best = (sysname, th, f, cb)
        res["margins"][metric] = {"baseline": best[0], "threshold": best[1],
                                  "baseline_f1": round(best[2], 4), **diff(co, best[3], metric)}
    B[label] = res
OUT["B_docred_all_mention_gold"] = B

# ── C  SciERC enumeration vs names only ─────────────────────────────────────
S = C.load_scierc()
rd = ROOT / "data" / "results" / "scierc"


def load_jsonl_entities(path, prefix):
    by = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        k = int(str(r["key"]).split(":")[-1])
        res = r["result"]
        by[k] = None if (not isinstance(res, dict) or res.get("__error__")) else res.get("entities", [])
    return by


enum_gen = load_jsonl_entities(rd / "constrained_generic.jsonl", "constrained")
names_only = load_jsonl_entities(rd / "prompt_abl_minimal_schema_gpt-oss-120b-medium.jsonl", "abl")
generic = load_jsonl_entities(rd / "prompt_abl_generic_ner_gpt-oss-120b-medium.jsonl", "abl")
n_sc = len(S["gold"])
assert all(enum_gen.get(i) is not None for i in range(n_sc)), "enum run incomplete"
to_pairs = lambda by: [[(str(e[0]), str(e[1])) for e in (by.get(i) or [])] for i in range(n_sc)]
Cres = {}
cc = {}
for label, by in (("enum_no_schema", enum_gen), ("names_only", names_only), ("no_schema", generic)):
    c, n, _ = scores(to_pairs(by), S["gold"], C.CANON_SCIERC, C.CANON_SCIERC)
    cc[label] = c
    Cres[label] = {"n_pred": n, **summary(c)}
Cres["names_only_minus_enum"] = {m: diff(cc["names_only"], cc["enum_no_schema"], m)
                                 for m in ("conf_fuzzy", "det_fuzzy")}
Cres["enum_minus_no_schema"] = {m: diff(cc["enum_no_schema"], cc["no_schema"], m)
                                for m in ("conf_fuzzy", "det_fuzzy")}
Cres["note"] = ("Ablation and enumeration runs are separate API runs of the same model; "
                "the doc order is aligned by key. Scored with the consolidated scorer, so "
                "values can differ in the third decimal from the ablation scorer.")
OUT["C_enum_vs_names_only"] = Cres

# ── D  GENIA convention paragraph split ─────────────────────────────────────
G = C.load_genia()
NEW_NAMES = ["u937", "thp-1", "thp1", "k562", "hl-60", "hl60"]   # named only in the paragraph
OLD_NAMES = ["hela", "jurkat", "nih 3t3", "nih3t3"]              # already in the original prompt
guided = G["llm_extra"]["with convention paragraph"]


def recall_split(preds, gold, typ, names):
    """Fuzzy detection recall on gold mentions of type `typ`, split by name match."""
    hit = Counter()
    tot = Counter()
    for p, g in zip(preds, gold):
        pc, gc = C.collapse(p), C.collapse(g)
        pn, gn = [x for x, _ in pc], [x for x, _ in gc]
        pairs = ac.MATCHERS["fuzzy"](pn, gn)[0] if pn and gn else []
        matched = {j for _, j in pairs}
        for j, (x, t) in enumerate(gc):
            if C.squash(t) != C.squash(typ):
                continue
            grp = "names" if any(nm in x for nm in names) else "other"
            tot[grp] += 1
            hit[grp] += j in matched
    return {k: {"gold": tot[k], "recovered": hit[k], "recall": round(hit[k] / tot[k], 6)} for k in tot}


Dres = {"new_names": NEW_NAMES, "old_names": OLD_NAMES}
for label, names in (("new_names", NEW_NAMES), ("any_named_line", NEW_NAMES + OLD_NAMES)):
    Dres[label] = {"original": recall_split(G["ours"], G["gold"], "cell_line", names),
                   "with_paragraph": recall_split(guided, G["gold"], "cell_line", names)}
# most frequent cell_line gold strings
freq = Counter(x for g in G["gold"] for x, t in C.collapse(g) if C.squash(t) == "cellline")
Dres["top_cell_line_strings"] = freq.most_common(10)
OUT["D_genia_paragraph_split"] = Dres

# ── E  DocRED per-type type accuracy ────────────────────────────────────────
cons = json.load(open(PAPER / "data" / "consolidated.json", encoding="utf-8"))
dc = cons["docred"]
E = {}


def acc(pt):
    return {t: {"aligned": v.get("aligned", 0),
                "type_acc": round(v["type_correct"] / v["aligned"], 6) if v.get("aligned") else None}
            for t, v in pt.items()}


E["ours"] = acc(dc["ours_per_type"])
for sysname, th in (("GLiNER-large", "0.3"), ("spaCy", "-"), ("GLiNER2", "0.4"),
                     ("GLiNER2 (descriptions)", "0.5")):
    E[f"{sysname}@{th}"] = acc(dc["systems"][sysname][th]["per_type"])
OUT["E_docred_per_type"] = E

# ── F  DocRED 250-document subset representativeness ────────────────────────
F = {}
for label, sl in (("first_250", slice(0, 250)), ("all_998", slice(0, None))):
    co, _, _ = scores(D["ours"][sl], D["gold"][sl], C.CANON_DOCRED, C.CANON_DOCRED)
    cs, _, _ = scores(D["baselines"]["spaCy"]["-"][sl], D["gold"][sl], C.canon_spacy_docred,
                      C.CANON_DOCRED)
    F[label] = {"ours_det_fuzzy": round(C.f1_from(co["det_fuzzy"])["f1"], 6),
                "ours_conf_fuzzy": round(C.f1_from(co["conf_fuzzy"])["f1"], 6),
                "spacy_det_fuzzy": round(C.f1_from(cs["det_fuzzy"])["f1"], 6)}
OUT["F_docred_subset"] = F

# ── G  names-only prompt against the trained extractors (SciERC) ────────────
# Both sides receive only the type names: no definitions, example, or span-rule block.
cons_sc = cons["scierc"]
Gres = {}
cn_only, _, _ = scores(to_pairs(names_only), S["gold"], C.CANON_SCIERC, C.CANON_SCIERC)
Gres["names_only"] = summary(cn_only)
NAMES_ONLY_EXTRACTORS = ["GLiNER2", "NuNER Zero", "GLiNER-large", "spaCy"]   # receive type names only


def best_of(systems, metric):
    best = None
    for sysname in systems:
        for th, e in cons_sc["systems"].get(sysname, {}).items():
            if metric in e and (best is None or e[metric]["f1"] > best[2]):
                best = (sysname, th, e[metric]["f1"])
    return best


for group, systems in (("names_only_extractors", NAMES_ONLY_EXTRACTORS),
                       ("with_descriptions", ["GLiNER2 (descriptions)"])):
    Gres[group] = {}
    for metric in ("det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"):
        sysname, th, f = best_of(systems, metric)
        preds = S["baselines"][sysname][th]
        canon_p = S["canon_by_system"].get(sysname, C.CANON_SCIERC)
        typed = th in S["typed"].get(sysname, set())
        cb, _, _ = C.score_system(preds, S["gold"], canon_p, C.CANON_SCIERC, typed)
        Gres[group][metric] = {"baseline": sysname, "threshold": th, "baseline_f1": round(f, 6),
                               **diff(cn_only, cb, metric)}
# definitions on both sides: the full-schema ABLATION prompt (definitions, no span rules,
# no worked example) against GLiNER2 given the same definitions
full_abl = load_jsonl_entities(rd / "prompt_abl_schema_aligned_gpt-oss-120b-medium.jsonl", "abl")
cf_abl, _, _ = scores(to_pairs(full_abl), S["gold"], C.CANON_SCIERC, C.CANON_SCIERC)
Gres["full_ablation_prompt_vs_described"] = {}
for metric in ("det_exact", "det_fuzzy", "conf_exact", "conf_fuzzy"):
    sysname, th, f = best_of(["GLiNER2 (descriptions)"], metric)
    cb, _, _ = C.score_system(S["baselines"][sysname][th], S["gold"], C.CANON_SCIERC, C.CANON_SCIERC, True)
    Gres["full_ablation_prompt_vs_described"][metric] = {"baseline": sysname, "threshold": th,
                                                         "baseline_f1": round(f, 6), **diff(cf_abl, cb, metric)}
OUT["G_names_only_vs_extractors"] = Gres

# ── J  smaller model and low effort against both extractor groups (SciERC) ──
Jres = {}
for label in ("Llama-3.1-8B", "gpt-oss-120b, low effort"):
    cl, _, _ = scores(S["llm_extra"][label], S["gold"], C.CANON_SCIERC, C.CANON_SCIERC)
    Jres[label] = {}
    for group, systems in (("names_only_extractors", NAMES_ONLY_EXTRACTORS),
                           ("with_descriptions", ["GLiNER2 (descriptions)"])):
        Jres[label][group] = {}
        for metric in ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"):
            sysname, th, f = best_of(systems, metric)
            typed = th in S["typed"].get(sysname, set())
            cb, _, _ = C.score_system(S["baselines"][sysname][th], S["gold"],
                                      S["canon_by_system"].get(sysname, C.CANON_SCIERC),
                                      C.CANON_SCIERC, typed)
            Jres[label][group][metric] = {"baseline": sysname, "threshold": th,
                                          "baseline_f1": round(f, 6), **diff(cl, cb, metric)}
OUT["J_smaller_models_vs_groups"] = Jres

# ── K  what type descriptions add to GLiNER2 (best conformance, fuzzy) ──────
Kres = {}
for ls in ("scierc", "docred", "genia"):
    row = {}
    for sysname in ("GLiNER2", "GLiNER2 (descriptions)"):
        by = cons[ls]["systems"].get(sysname, {})
        if by:
            th = max((t for t, e in by.items() if "conf_fuzzy" in e), key=lambda t: by[t]["conf_fuzzy"]["f1"])
            row[sysname] = {"threshold": th, "conf_fuzzy": round(by[th]["conf_fuzzy"]["f1"], 6),
                            "det_fuzzy_best": round(max(e["det_fuzzy"]["f1"] for e in by.values()), 6)}
    if len(row) == 2:
        row["gain_conf_fuzzy"] = round(row["GLiNER2 (descriptions)"]["conf_fuzzy"] - row["GLiNER2"]["conf_fuzzy"], 6)
    Kres[ls] = row
OUT["K_descriptions_gain_gliner2"] = Kres

# ── H  where the extra correctly typed mentions come from ───────────────────
def type_correct(pt):
    return {t: v.get("type_correct", 0) for t, v in pt.items()}


Hres = {}
for ls, base_sys, catch in (("scierc", None, ["Material", "OtherScientificTerm", "Generic"]),
                            ("docred", None, ["MISC"])):
    st = cons[ls]["strongest"]["conf_fuzzy"]
    ours_tc = type_correct(cons[ls]["ours_per_type"])
    base_tc = type_correct(cons[ls]["systems"][st["system"]][st["threshold"]]["per_type"])
    extra = {t: ours_tc.get(t, 0) - base_tc.get(t, 0) for t in ours_tc}
    tot = sum(extra.values())
    Hres[ls] = {"baseline": st["system"], "threshold": st["threshold"], "extra_by_type": extra,
                "extra_total": tot, "extra_catch_all": sum(extra[t] for t in catch),
                "catch_all_types": catch}
OUT["H_extra_type_correct"] = Hres

# ── I  low effort, lenient margin (for parallel reporting with Llama) ───────
OUT["I_low_effort_lenient"] = {k: round(v, 6) if isinstance(v, float) else v
                               for k, v in cons_sc["llm_extra_margins"]["gpt-oss-120b, low effort"]["det_lenient"].items()}

# ── L  SciERC margins without the test documents that contain a span-rule illustration ──
# The main prompt's span rules illustrate with "morphological analysis (in Japanese text)",
# which occurs in SciERC test documents (tools/prompt_example_overlap.py).
bsc = ac.load_scierc("nuner", "0.01")
excl = [i for i, d in enumerate(bsc.docs) if "morphological analysis" in " ".join(d.tokens).lower()]
keep = [i for i in range(len(bsc.docs)) if i not in excl]
sub = lambda L: [L[i] for i in keep]  # noqa: E731
co_sub, _, _ = scores(sub(S["ours"]), sub(S["gold"]), C.CANON_SCIERC, C.CANON_SCIERC)
Lres = {"excluded_docs": excl, "n_docs": len(keep), "margins": {}}
for metric in ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy"):
    st = cons_sc["strongest"][metric]
    typed = st["threshold"] in S["typed"].get(st["system"], set())
    cb, _, _ = C.score_system(sub(S["baselines"][st["system"]][st["threshold"]]), sub(S["gold"]),
                              S["canon_by_system"].get(st["system"], C.CANON_SCIERC), C.CANON_SCIERC, typed)
    Lres["margins"][metric] = {"baseline": st["system"], "threshold": st["threshold"],
                               "full_100_diff": round(cons_sc["margins"][metric]["diff"], 6), **diff(co_sub, cb, metric)}
OUT["L_scierc_without_span_rule_docs"] = Lres

# ── M  SciERC exact margin under the four repeated-mention conventions, over every
#       baseline and threshold now in the comparison (replaces v7_f2 for Table 6)
def det_counts_conv(preds, gold, collapse_pred, collapse_gold, mode="exact"):
    rows = []
    for p, g in zip(preds, gold):
        pp = C.collapse(p) if collapse_pred else C.no_collapse(p)
        gg = C.collapse(g) if collapse_gold else C.no_collapse(g)
        pn, gn = [x for x, _ in pp], [x for x, _ in gg]
        tp = len(ac.MATCHERS[mode](pn, gn)[0]) if pn and gn else 0
        rows.append((tp, len(pn) - tp, len(gn) - tp))
    return np.array(rows, dtype=np.int64)


# mention-level gold: every annotated occurrence, rebuilt from the token spans
gold_mention = [[(" ".join(d.tokens[s:e + 1]), t) for s, e, t in d.gold_spans] for d in bsc.docs]
assert len(gold_mention) == len(S["gold"])


def det_counts_conv(preds, gold_dedup, collapse_pred, collapse_gold, mode="exact"):  # noqa: F811
    gold = gold_dedup if collapse_gold else gold_mention
    rows = []
    for p, g in zip(preds, gold):
        pp = C.collapse(p) if collapse_pred else C.no_collapse(p)
        gg = C.collapse(g) if collapse_gold else C.no_collapse(g)
        pn, gn = [x for x, _ in pp], [x for x, _ in gg]
        tp = len(ac.MATCHERS[mode](pn, gn)[0]) if pn and gn else 0
        rows.append((tp, len(pn) - tp, len(gn) - tp))
    return np.array(rows, dtype=np.int64)


Mres = {"n_gold_mention": sum(len(g) for g in gold_mention)}
for label, cp, cg in (("gold collapsed, predictions not", False, True),
                      ("both collapsed", True, True),
                      ("predictions collapsed, gold not", True, False),
                      ("neither collapsed", False, False)):
    ours_c = det_counts_conv(S["ours"], S["gold"], cp, cg)
    best = None
    for sysname, by in S["baselines"].items():
        for th, preds in by.items():
            f = C.f1_from(det_counts_conv(preds, S["gold"], cp, cg))["f1"]
            if best is None or f > best[2]:
                best = (sysname, th, f)
    of = C.f1_from(ours_c)["f1"]
    Mres[label] = {"ours": round(of, 6), "baseline": best[0], "threshold": best[1],
                   "baseline_f1": round(best[2], 6), "margin": round(of - best[2], 6)}
OUT["M_scierc_dedup_conventions"] = Mres

p = PAPER / "data" / "round2_analyses.json"
json.dump(OUT, open(p, "w", encoding="utf-8"), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str)[:9000])
print("wrote", p)
