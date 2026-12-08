"""Schema ablation, restricted schema and label enumeration under the article's scorer.

    python analysis/tools/ablations_unified.py   -> data/ablations_unified.json

Round 2 (2026-10-15). The v1 draft took Tables II-IV and Fig. 2 from four older result
files (v7_f1_conformance_recompute, v7_f9_detection_ci, v7_r3_scierc_restricted,
constrained_rescored_perdoc). Their scorers neither collapse repeated predictions nor
compute conformance on the detection alignment (they align type-aware), so they do not
implement the protocol of Section III-B. This script re-scores the same cached model
outputs with consolidate.score_system (symmetric collapse, one alignment for detection
and conformance, exact / fuzzy / lenient) and consolidate.bootstrap_diff (paired,
5,000 resamples, seed 42), i.e. the scorer behind every other number in the article.
No model is run.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
sys.path.insert(0, str(PAPER / "tools"))
import os  # noqa: E402
os.chdir(ROOT)

import consolidate as C  # noqa: E402
import analysis_common as ac  # noqa: E402
from fix_type_canonicalisation import make_canon  # noqa: E402
import analysis_label_geometry as LG  # noqa: E402

NB = 5000
RES = ROOT / "data" / "results"
KEEP = {"task", "method", "metric"}
DROP = {"material", "otherscientificterm", "generic"}
MODES = ("det_exact", "det_fuzzy", "det_lenient", "conf_exact", "conf_fuzzy")


def r4(x):
    return round(float(x), 6)


def load_cache(path, n):
    """{idx: [(name, type)]} ; None for a failed item. Keys 'abl:3', 'constrained:3' or '3'."""
    by = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        k = int(str(r["key"]).split(":")[-1]) if ":" in str(r["key"]) else None
        res = r.get("result")
        ents = None
        if isinstance(res, dict) and not res.get("__error__") and isinstance(res.get("entities"), list):
            ents = []
            for e in res["entities"]:
                if isinstance(e, dict):
                    ents.append((str(e.get("name", "")), str(e.get("type", ""))))
                elif isinstance(e, (list, tuple)) and e:
                    ents.append((str(e[0]), str(e[1]) if len(e) > 1 else ""))
        by[k if k is not None else r["key"]] = ents
    return by


def score(preds, gold, canon):
    c, n, pt = C.score_system(preds, gold, canon, canon, True)
    return c, n, pt


def summ(c, n):
    out = {"n_pred": n}
    for m in MODES:
        f = C.f1_from(c[m])
        out[m] = {k: (r4(v) if isinstance(v, float) else v) for k, v in f.items()}
    tpd, tpc = out["det_fuzzy"]["tp"], out["conf_fuzzy"]["tp"]
    out["type_acc_given_det"] = r4(tpc / tpd) if tpd else 0.0
    return out


def boot(ca, cb, metrics=MODES):
    o = {}
    for m in metrics:
        r = C.bootstrap_diff(ca[m], cb[m], NB)
        o[m] = {k: (r4(v) if isinstance(v, float) else v) for k, v in r.items()}
    return o


def recall_by_type(preds, gold):
    hit, tot = Counter(), Counter()
    for p, g in zip(preds, gold):
        pc, gc = C.collapse(p), C.collapse(g)
        pn, gn = [x for x, _ in pc], [x for x, _ in gc]
        pairs = ac.MATCHERS["fuzzy"](pn, gn)[0] if pn and gn else []
        got = {j for _, j in pairs}
        for j, (_, t) in enumerate(gc):
            tot[t] += 1
            hit[t] += j in got
    return {t: {"gold": tot[t], "recall": r4(hit[t] / tot[t])} for t in sorted(tot)}


def label_inventory(preds, canon):
    raw = Counter(str(t).strip().lower() for doc in preds for _, t in C.collapse(doc))
    can = Counter(canon(t) for doc in preds for _, t in C.collapse(doc))
    return {"n_raw_surfaces": len(raw), "n_canonical": len(can),
            "top_raw": raw.most_common(12), "top_canonical": can.most_common(12)}


OUT = {"scorer": "consolidate.score_system (symmetric collapse; one alignment); "
                 "consolidate.bootstrap_diff (paired, 5,000, seed 42)"}

# ═══ SciERC ════════════════════════════════════════════════════════════════
S = C.load_scierc()
gold = S["gold"]
n = len(gold)
canon1 = C.CANON_SCIERC
cond_files = {
    "no_schema": "prompt_abl_generic_ner_gpt-oss-120b-medium.jsonl",
    "names_only": "prompt_abl_minimal_schema_gpt-oss-120b-medium.jsonl",
    "full_schema": "prompt_abl_schema_aligned_gpt-oss-120b-medium.jsonl",
    "restricted": "v7_prompt_abl_restricted_schema_gpt-oss-120b-medium.jsonl",
    "enum_no_schema": "constrained_generic.jsonl",
    "enum_full_schema": "constrained_schema_aligned.jsonl",
}
raw = {k: load_cache(RES / "scierc" / f, n) for k, f in cond_files.items()}
failed = {k: sorted(i for i in range(n) if raw[k].get(i) is None) for k in raw}
P = {k: [raw[k].get(i) or [] for i in range(n)] for k in raw}

# alignment check: the ablation gold (recompute_f1 loader) equals the article's gold
from recompute_f1_conformance import load_scierc as abl_scierc  # noqa: E402
_, _, abl_gt, _, _ = abl_scierc()
same = sum(sorted(x for x, _ in C.collapse(a)) == sorted(x for x, _ in C.collapse(b))
           for a, b in zip(abl_gt, gold))
OUT["scierc_gold_alignment_check"] = {"docs_identical": same, "docs": n}
assert same == n, "ablation gold and article gold differ"

sc = {"n_docs": n, "failed_items": failed, "conditions": {}, "contrasts": {}}
cnt = {}
for k in ("no_schema", "names_only", "full_schema", "restricted", "enum_no_schema"):
    c, nn, _ = score(P[k], gold, canon1)
    cnt[k] = c
    sc["conditions"][k] = {**summ(c, nn), "labels": label_inventory(P[k], canon1)}
for a, b in (("full_schema", "no_schema"), ("names_only", "no_schema"), ("full_schema", "names_only"),
             ("enum_no_schema", "no_schema"), ("names_only", "enum_no_schema"),
             ("full_schema", "enum_no_schema")):
    sc["contrasts"][f"{a}_minus_{b}"] = boot(cnt[a], cnt[b])
# conformance effect of the schema under the three canonicalization tiers
sc["conf_effect_by_tier"] = {}
for tier in (0, 1, 2):
    cn = make_canon("scierc", tier)
    ca, _, _ = score(P["full_schema"], gold, cn)
    cb, _, _ = score(P["no_schema"], gold, cn)
    cnn, _, _ = score(P["names_only"], gold, cn)
    sc["conf_effect_by_tier"][str(tier)] = {
        "full_schema_conf_fuzzy": r4(C.f1_from(ca["conf_fuzzy"])["f1"]),
        "no_schema_conf_fuzzy": r4(C.f1_from(cb["conf_fuzzy"])["f1"]),
        "names_only_conf_fuzzy": r4(C.f1_from(cnn["conf_fuzzy"])["f1"]),
        "full_minus_none": boot(ca, cb, ("conf_fuzzy",))["conf_fuzzy"],
        "names_minus_none": boot(cnn, cb, ("conf_fuzzy",))["conf_fuzzy"]}
OUT["scierc_ablation"] = sc

# ── restricted schema: gold subsets ─────────────────────────────────────────
subsets = {
    "retained": [[(x, t) for x, t in g if canon1(t) in KEEP] for g in gold],
    "dropped": [[(x, t) for x, t in g if canon1(t) in DROP] for g in gold],
    "all": gold,
}
rs = {"n_gold": {k: sum(len(C.collapse(g)) for g in v) for k, v in subsets.items()},
      "conditions": {}, "contrasts": {}}
for gname, gs in subsets.items():
    cc = {}
    for k in ("no_schema", "full_schema", "restricted"):
        c, nn, _ = score(P[k], gs, canon1)
        cc[k] = c
        rs["conditions"][f"{gname}|{k}"] = {**summ(c, nn), "recall_by_type": recall_by_type(P[k], gs)}
    for a, b in (("restricted", "no_schema"), ("full_schema", "no_schema"), ("restricted", "full_schema")):
        rs["contrasts"][f"{gname}|{a}_minus_{b}"] = boot(cc[a], cc[b], ("det_exact", "det_fuzzy", "det_lenient"))
        pa = C.f1_from(cc[a]["det_fuzzy"]); pb = C.f1_from(cc[b]["det_fuzzy"])
        rs["contrasts"][f"{gname}|{a}_minus_{b}"]["delta_precision_fuzzy"] = r4(pa["precision"] - pb["precision"])
        rs["contrasts"][f"{gname}|{a}_minus_{b}"]["delta_recall_fuzzy"] = r4(pa["recall"] - pb["recall"])
# control (round 2, R6): the six-type output with the predictions the model itself typed
# Material, OtherScientificTerm or Generic removed, scored on the retained gold
P["full_schema_type_filtered"] = [[(x, t) for x, t in d if canon1(t) in KEEP] for d in P["full_schema"]]
cf = {}
for k in ("full_schema_type_filtered", "restricted", "full_schema"):
    c, nn, _ = score(P[k], subsets["retained"], canon1)
    cf[k] = c
    if k == "full_schema_type_filtered":
        rs["conditions"][f"retained|{k}"] = {**summ(c, nn),
                                            "recall_by_type": recall_by_type(P[k], subsets["retained"])}
for a, b in (("restricted", "full_schema_type_filtered"), ("full_schema_type_filtered", "full_schema")):
    rs["contrasts"][f"retained|{a}_minus_{b}"] = boot(cf[a], cf[b], ("det_exact", "det_fuzzy", "det_lenient"))
supp = {}
rk = {k: rs["conditions"][f"retained|{k}"]["det_fuzzy"]["recall"] for k in ("no_schema", "full_schema", "restricted")}
rd_ = {k: rs["conditions"][f"dropped|{k}"]["det_fuzzy"]["recall"] for k in ("no_schema", "full_schema", "restricted")}
for k in ("full_schema", "restricted"):
    sk, sd = 1 - rk[k] / rk["no_schema"], 1 - rd_[k] / rd_["no_schema"]
    supp[k] = {"recall_retained": rk[k], "recall_dropped": rd_[k],
               "suppression_retained": r4(sk), "suppression_dropped": r4(sd),
               "selectivity": r4(sd / sk) if sk else None}
supp["no_schema"] = {"recall_retained": rk["no_schema"], "recall_dropped": rd_["no_schema"]}
# the single-variable version: restricted relative to the six-type prompt
sk, sd = 1 - rk["restricted"] / rk["full_schema"], 1 - rd_["restricted"] / rd_["full_schema"]
supp["restricted_vs_full_schema"] = {"suppression_retained": r4(sk), "suppression_dropped": r4(sd),
                                     "selectivity": r4(sd / sk) if sk else None}
rs["suppression"] = supp

# proper-name rate of retained vs all gold, with Table I's measure (S1)
bench = ac.load_scierc("nuner", "0.01")
starts = LG.sentence_starts("scierc")


class _B:
    pass


def s1(type_filter):
    b = _B()
    b.docs = []
    for d in bench.docs:
        dd = _B()
        dd.doc_id, dd.n_tokens, dd.tokens = d.doc_id, d.n_tokens, d.tokens
        dd.gold_spans = [(s, e, t) for s, e, t in d.gold_spans if type_filter(canon1(t))]
        b.docs.append(dd)
    r = LG.schema_breadth(b, starts)
    return r4(r["S1_proper_name_rate"])


rs["proper_name_rate_S1"] = {"retained": s1(lambda t: t in KEEP), "dropped": s1(lambda t: t in DROP),
                             "all": s1(lambda t: True)}
OUT["scierc_restricted"] = rs

# ── label enumeration (constraint) ──────────────────────────────────────────
ok = [i for i in range(n) if i not in set(failed["enum_full_schema"])]
cd = {"n_docs_all": n, "n_docs_matched": len(ok), "failed_enum_full_schema": failed["enum_full_schema"],
      "matched": {}, "all_documents": {}}
for k in ("no_schema", "enum_no_schema", "full_schema", "enum_full_schema"):
    c, nn, _ = score([P[k][i] for i in ok], [gold[i] for i in ok], canon1)
    cd["matched"][k] = summ(c, nn)
    c2, nn2, _ = score(P[k], gold, canon1)
    cd["all_documents"][k] = summ(c2, nn2)
ca, _, _ = score([P["enum_full_schema"][i] for i in ok], [gold[i] for i in ok], canon1)
cb, _, _ = score([P["full_schema"][i] for i in ok], [gold[i] for i in ok], canon1)
cd["matched_enum_full_minus_full"] = boot(ca, cb, ("det_fuzzy", "conf_fuzzy"))
OUT["scierc_enumeration"] = cd

# ═══ DocRED ════════════════════════════════════════════════════════════════
from recompute_f1_conformance import load_docred as abl_docred  # noqa: E402
_, ddocs, dgt, dconds, _ = abl_docred()
D = C.load_docred()
nd = len(ddocs)
same = sum(sorted(x for x, _ in C.collapse(a)) == sorted(x for x, _ in C.collapse(b))
           for a, b in zip(dgt, D["gold"][:nd]))
OUT["docred_gold_alignment_check"] = {"docs_identical": same, "docs": nd}
dg = D["gold"][:nd]
cn1 = C.CANON_DOCRED
dr = {"n_docs": nd, "conditions": {}, "contrasts": {}}
dc = {}
for k, src in (("no_schema", "generic_ner"), ("full_schema", "schema_aligned")):
    c, nn, _ = score(dconds[src], dg, cn1)
    dc[k] = c
    toks = [len(x.split()) for doc in dconds[src] for x, _ in C.collapse(doc)]
    dr["conditions"][k] = {**summ(c, nn), "mean_tokens_per_pred": r4(np.mean(toks)),
                           "labels": label_inventory(dconds[src], cn1)}
dr["gold_mean_tokens"] = r4(np.mean([len(x.split()) for g in dg for x, _ in C.collapse(g)]))
dr["contrasts"]["full_schema_minus_no_schema"] = boot(dc["full_schema"], dc["no_schema"])
nocon = [[(x, t) for x, t in doc if str(t).strip().lower() != "concept"] for doc in dconds["generic_ner"]]
c, nn, _ = score(nocon, dg, cn1)
dr["no_schema_without_concept"] = summ(c, nn)
dr["n_concept_preds"] = sum(1 for doc in dconds["generic_ner"] for x, t in C.collapse(doc)
                            if str(t).strip().lower() == "concept")
dr["conf_effect_by_tier"] = {}
for tier in (0, 1, 2):
    cn = make_canon("docred", tier)
    ca, _, _ = score(dconds["schema_aligned"], dg, cn)
    cb, _, _ = score(dconds["generic_ner"], dg, cn)
    dr["conf_effect_by_tier"][str(tier)] = boot(ca, cb, ("conf_fuzzy",))["conf_fuzzy"]
OUT["docred_ablation"] = dr

p = PAPER / "data" / "ablations_unified.json"
json.dump(OUT, open(p, "w", encoding="utf-8"), indent=1, default=str)
print("wrote", p)
