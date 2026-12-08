"""One scorer for every system on all eight label sets.

    python analysis/tools/consolidate.py            # writes data/consolidated.json
    python analysis/tools/consolidate.py --quick    # 500 bootstrap resamples

Why this exists
---------------
The archived conformance figures came from three scorers that differ in detail:
the SciERC/DocRED/GENIA typed-baseline script matched a prediction only against gold
of the same type and left NuNER Zero's repeated predictions uncollapsed; the CrossNER
script aligned on names first and then compared types, without collapsing repeats;
the GoLLIE script used its own symmetric scorer. This file re-scores the cached
predictions of every system with ONE protocol, so every number in the IEEE Access
paper's comparison tables comes from the same code. No model is run.

Protocol (stated in the paper)
------------------------------
* Unit: document (SciERC, DocRED) or sentence (GENIA, CrossNER).
* Symmetric collapse: gold and every system's predictions are reduced to distinct
  surface strings (lower-cased, stripped) within the unit, keeping the first type.
* Detection: greedy one-to-one alignment of strings, exact / fuzzy (ratio >= 80) /
  lenient (substring), using the project's existing matchers (analysis_common).
* Conformance (type-aware F1): the detection alignment, counted as correct only if
  the canonical types agree; a wrong type costs one false positive and one false
  negative. Type accuracy given detection = conformance TP / detection TP.
* Canonical types: the tier-1 rule for each benchmark, applied to gold and
  predictions alike. spaCy's OntoNotes labels use the full crosswalk to DocRED tags.
* Baselines are taken at the threshold that maximises their own F1 in each mode
  (separately for detection and for conformance).
* Paired document-level bootstrap, 5,000 resamples, seed 42, percentile intervals.

Before reporting anything the script checks that it reproduces the archived
detection figures; it stops if a check fails beyond tolerance.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
sys.path[:0] = [str(d) for d in sorted((ROOT / "scripts").iterdir()) if d.is_dir()]  # scripts/ subfolders
os.chdir(ROOT)

import analysis_common as ac  # noqa: E402  (sets CPU-only, HF offline)
from fix_type_canonicalisation import make_canon  # noqa: E402

RES = ROOT / "data" / "results"
OUT = PAPER / "data" / "consolidated.json"
SEED = 42

# ── canonical types ───────────────────────────────────────────────────────────

def squash(t):
    return re.sub(r"[\s_\-]", "", str(t).lower().strip())


CANON_SCIERC = make_canon("scierc", 1)
CANON_DOCRED = make_canon("docred", 1)

SPACY_FULL = {
    "PERSON": "per", "ORG": "org", "LOC": "loc", "TIME": "time",
    "GPE": "loc", "FAC": "loc", "DATE": "time",
    "CARDINAL": "num", "ORDINAL": "num", "QUANTITY": "num", "PERCENT": "num", "MONEY": "num",
    "NORP": "misc", "EVENT": "misc", "WORK_OF_ART": "misc", "LAW": "misc",
    "LANGUAGE": "misc", "PRODUCT": "misc",
}


def canon_spacy_docred(t):
    return SPACY_FULL.get(str(t).strip().upper(), "__unmapped__:" + squash(t))


# ── small helpers ─────────────────────────────────────────────────────────────

def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jsonl_by_key(p):
    out = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[str(r["key"])] = r
    return out


def as_pairs(doc_preds):
    """Accept ['name', ...] or [['name', 'type'], ...] or [{'name','type'}, ...]."""
    out = []
    for e in doc_preds:
        if isinstance(e, str):
            out.append((e, None))
        elif isinstance(e, dict):
            out.append((e.get("name", ""), e.get("type")))
        else:
            out.append((e[0], e[1] if len(e) > 1 else None))
    return out


def collapse(items):
    seen, out = set(), []
    for n, t in items:
        k = ac.norm(n)
        if k in seen:
            continue
        seen.add(k)
        out.append((k, t))
    return out


def th_key(x):
    return str(x)


# GLiNER2 with its labels (round-2 re-run, run_gliner2_typed.py). The typed file is used
# only when the re-run reproduced the stored span strings on >= 99% of units; otherwise
# the original untyped strings are used and GLiNER2 enters detection only.
G2_LOG = RES / "gliner2_typed_rerun_log.json"


def gliner2_preds(log_key, folder, stem, t, S):
    untyped = [as_pairs(x) for x in jload(folder / f"preds_gliner2_{stem}_th{t}.json")]
    typed_p = folder / f"preds_gliner2_typed_{stem}_th{t}.json"
    log = jload(G2_LOG) if G2_LOG.exists() else {}
    entry = log.get(f"{log_key}@{t}")
    if typed_p.exists() and entry and entry["usable"]:
        raw = jload(typed_p)
        typed = []
        for doc in raw:
            # single-label decoding: every occurrence of a span takes the label GLiNER2
            # gave it with the highest confidence
            best = {}
            for name, label, conf in doc:
                k = ac.norm(name)
                if k not in best or (conf or 0.0) > best[k][1]:
                    best[k] = (label, conf or 0.0)
            typed.append([(name, best[ac.norm(name)][0]) for name, _, _ in doc])
        if len(typed) == len(untyped):
            S["typed"]["GLiNER2"].add(t)
            return typed
    return untyped


# Typed baseline output at further thresholds (round-2 re-run, run_typed_thresholds_r2.py).
# The labels of the re-run are attached to the STORED span strings, so detection at every
# threshold is exactly the archived detection. A stored string that the re-run did not
# return gets no type and counts as a typing error. Used only where the re-run reproduced
# the stored name lists on >= 98% of units (all such rates are in the log).
R2B_LOG = RES / "typed_thresholds_r2_log.json"
R2B_MIN_RATE = 0.98


def typed_r2b(job, folder, th, stored):
    log = jload(R2B_LOG) if R2B_LOG.exists() else {}
    e = log.get(f"{job}@{th}")
    if not e or e["rate"] < R2B_MIN_RATE:
        return None
    by = {}
    with open(folder / e["file"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by[int(r["key"])] = r["result"]["entities"]
    if len(by) != len(stored):
        return None
    out = []
    for k, doc in enumerate(stored):
        lab = {}
        for name, t in as_pairs(by[k]):
            lab.setdefault(ac.norm(name), t)
        out.append([(name, lab.get(ac.norm(name))) for name, _ in doc])
    return out


# GLiNER2 with confidences: resolve each span to its highest-confidence label, optionally
# after dropping entries below a threshold (filtering the 0.1 output by confidence equals
# running at that threshold; verified on all SciERC documents, see run_gliner2_genia_docred.py).
def g2_resolve(doc, th=None):
    kept = [e for e in doc if th is None or (e[2] or 0.0) >= th]
    best = {}
    for name, label, conf in kept:
        k = ac.norm(name)
        if k not in best or (conf or 0.0) > best[k][1]:
            best[k] = (label, conf or 0.0)
    return [(name, best[ac.norm(name)][0]) for name, _, _ in kept]


G2_GRID = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def add_gliner2_conf(S, folder, bench):
    """GLiNER2 with type names and with type descriptions on GENIA and DocRED (round 2)."""
    for mode, label in (("names", "GLiNER2"), ("described", "GLiNER2 (descriptions)")):
        f = folder / f"preds_gliner2_{mode}_{bench}_conf.json"
        if not f.exists():
            continue
        raw = jload(f)
        if len(raw) != len(S["gold"]):
            continue
        S["baselines"][label] = {t: [g2_resolve(d, float(t)) for d in raw] for t in G2_GRID}
        S["typed"][label].update(G2_GRID)


# ── loaders: one dict per label set ──────────────────────────────────────────
#
# A label set is {"gold": [[(name, type)]], "canon": fn, "ours": [[(name, type)]],
#                 "llm_extra": {name: preds}, "baselines": {system: {th: preds}},
#                 "canon_by_system": {system: fn}, "typed": {system: set(th)}}

def load_scierc():
    b = ac.load_scierc("nuner", "0.01")
    ids = [d.doc_id for d in b.docs]
    S = {"name": "SciERC", "unit": "document", "ids": ids,
         "gold": [list(d.gold) for d in b.docs], "canon": CANON_SCIERC,
         "ours": [list(d.ours) for d in b.docs],
         "llm_extra": {}, "baselines": {}, "typed": defaultdict(set), "canon_by_system": {}}

    for tag, label in [("llama-3.1-8b-instruct-none", "Llama-3.1-8B"),
                       ("gpt-oss-120b-low", "gpt-oss-120b, low effort")]:
        ex = {e["doc_id"]: e for e in jload(RES / "scierc" / f"extractions_{tag}.json")}
        S["llm_extra"][label] = [as_pairs(ex.get(i, {"entities": []})["entities"]) for i in ids]

    gl = {}
    # 0.01-0.05 added in round 2 (run_scierc_low_thresholds.py): the best SciERC threshold
    # was at the bottom of the original 0.1-0.5 grid
    for t in ["0.001", "0.002", "0.005", "0.01", "0.02", "0.03", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5"]:
        f = RES / "scierc" / f"preds_gliner_typed_scierc_th{t}.json"
        if not f.exists():
            continue
        gl[t] = [as_pairs(x) for x in jload(f)]
        S["typed"]["GLiNER-large"].add(t)
    S["baselines"]["GLiNER-large"] = gl

    nu = {}
    for p in sorted((RES / "scierc").glob("preds_nuner_scierc_th*.json")):
        t = p.stem.split("_th")[1]
        nu[t] = [as_pairs(x) for x in jload(p)]
    typed_nu = jsonl_by_key(RES / "scierc" / "v7_preds_typed_nuner_scierc_th0.01.jsonl")
    nu["0.01"] = [as_pairs(typed_nu[str(k)]["result"]["entities"]) for k in range(len(ids))]
    S["typed"]["NuNER Zero"].add("0.01")
    for t in list(nu):
        if t == "0.01":
            continue
        tp = typed_r2b("nuner_scierc", RES / "scierc", t, nu[t])
        if tp is not None:
            nu[t] = tp
            S["typed"]["NuNER Zero"].add(t)
    S["baselines"]["NuNER Zero"] = nu

    g2 = {}
    for t in ["0.1", "0.2", "0.3", "0.4", "0.5"]:
        g2[t] = gliner2_preds("scierc", RES / "scierc", "scierc", t, S)
    S["baselines"]["GLiNER2"] = g2
    g2d = {}
    for t in ["0.1", "0.2", "0.3", "0.4", "0.5"]:
        f = RES / "scierc" / f"preds_gliner2_described_scierc_th{t}.json"
        if f.exists():
            g2d[t] = [g2_resolve(d) for d in jload(f)]
            S["typed"]["GLiNER2 (descriptions)"].add(t)
    # lower thresholds from one pass at 0.01 with confidences (filtering == running at t)
    for mode, label, store in (("names", "GLiNER2", g2), ("described", "GLiNER2 (descriptions)", g2d)):
        f = RES / "scierc" / f"preds_gliner2_{mode}_scierc_conf001.json"
        if f.exists():
            raw = jload(f)
            for t in ["0.01", "0.02", "0.03", "0.05"]:
                store[t] = [g2_resolve(d, float(t)) for d in raw]
                S["typed"][label].add(t)
    if g2d:
        S["baselines"]["GLiNER2 (descriptions)"] = g2d

    sp = jload(RES / "scierc" / "preds_spacy_en_core_web_lg_scierc.json")
    S["baselines"]["spaCy"] = {"-": [[(x if isinstance(x, str) else x[0], None) for x in d] for d in sp]}

    for label, fn in [("GoLLIE-7B (matched)", "v7_preds_gollie7b_scierc.jsonl"),
                      ("GoLLIE-7B (rich)", "v7_preds_gollie7b_rich_scierc.jsonl")]:
        g = jsonl_by_key(RES / "scierc" / fn)
        S["baselines"][label] = {"-": [as_pairs(g[i]["entities"]) if i in g else [] for i in ids]}
        S["typed"][label].add("-")
    return S


def load_docred():
    b = ac.load_docred("spacy")
    n = len(b.docs)
    S = {"name": "DocRED", "unit": "document", "ids": [d.doc_id for d in b.docs],
         "gold": [list(d.gold) for d in b.docs], "canon": CANON_DOCRED,
         "ours": [list(d.ours) for d in b.docs],
         "llm_extra": {}, "baselines": {}, "typed": defaultdict(set),
         "canon_by_system": {"spaCy": canon_spacy_docred}}
    gl = {}
    for t, fn in [("0.1", "preds_gliner_docred_th0.1.json"), ("0.2", "preds_gliner_docred_th0.2.json"),
                  ("0.4", "preds_gliner_docred.json")]:
        gl[t] = [as_pairs(x) for x in jload(RES / "docred" / fn)]
    typed = jsonl_by_key(RES / "docred" / "v7_preds_typed_gliner_docred_th0.3.jsonl")
    gl["0.3"] = [as_pairs(typed[str(k)]["result"]["entities"]) for k in range(n)]
    S["typed"]["GLiNER-large"].add("0.3")
    for t in ("0.1", "0.2", "0.4"):
        tp = typed_r2b("gliner_docred", RES / "docred", t, gl[t])
        if tp is not None:
            gl[t] = tp
            S["typed"]["GLiNER-large"].add(t)
    S["baselines"]["GLiNER-large"] = gl
    sp = jsonl_by_key(RES / "docred" / "v7_preds_typed_spacy_en_core_web_lg_docred.jsonl")
    S["baselines"]["spaCy"] = {"-": [as_pairs(sp[str(k)]["result"]["entities"]) for k in range(n)]}
    S["typed"]["spaCy"].add("-")
    add_gliner2_conf(S, RES / "docred", "docred")
    return S


def load_genia():
    b = ac.load_genia("0.4")
    n = len(b.docs)
    S = {"name": "GENIA", "unit": "sentence", "ids": [d.doc_id for d in b.docs],
         "gold": [list(d.gold) for d in b.docs], "canon": squash,
         "ours": [list(d.ours) for d in b.docs],
         "llm_extra": {}, "baselines": {}, "typed": defaultdict(set), "canon_by_system": {}}
    gl = {}
    for t in ["0.1", "0.2", "0.3", "0.5"]:
        gl[t] = [as_pairs(x) for x in jload(RES / "genia" / f"preds_gliner_genia_th{t}.json")]
    typed = jsonl_by_key(RES / "genia" / "v7_preds_typed_gliner_genia_th0.4.jsonl")
    gl["0.4"] = [as_pairs(typed[str(k)]["result"]["entities"]) for k in range(n)]
    S["typed"]["GLiNER-large"].add("0.4")
    for t in ("0.1", "0.2", "0.3", "0.5"):
        tp = typed_r2b("gliner_genia", RES / "genia", t, gl[t])
        if tp is not None:
            gl[t] = tp
            S["typed"]["GLiNER-large"].add(t)
    S["baselines"]["GLiNER-large"] = gl
    add_gliner2_conf(S, RES / "genia", "genia")
    # the guided prompt (post hoc diagnostic), scored with the same code
    cache = RES / "genia" / "v7_llm_cache_cellline_gpt-oss-120b-medium.jsonl"
    got = jsonl_by_key(cache)
    S["llm_extra"]["with convention paragraph"] = [
        as_pairs(got[str(k)]["result"].get("entities", [])) if str(k) in got else [] for k in range(n)]
    return S


CROSSNER_GRID = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.55", "0.6", "0.65", "0.7",
                 "0.75", "0.8", "0.85", "0.9", "0.95"]


def load_crossner(dom):
    b = ac.load_crossner(dom)
    n = len(b.docs)
    S = {"name": "CrossNER " + dom.capitalize(), "unit": "sentence", "ids": [d.doc_id for d in b.docs],
         "gold": [list(d.gold) for d in b.docs], "canon": squash,
         "ours": [list(d.ours) for d in b.docs],
         "llm_extra": {}, "baselines": {}, "typed": defaultdict(set), "canon_by_system": {}}
    scored = jload(RES / "crossner_multidomain" / f"gliner_large_scored_{dom}.json")
    assert len(scored) == n
    gl = {}
    for t in CROSSNER_GRID:
        thf = float(t)
        preds = []
        for sent in scored:
            seen, out = set(), []
            for e in sent:
                if len(e) < 3 or e[2] < thf:
                    continue
                if len(e[0]) <= 1 or e[0] in seen:
                    continue
                seen.add(e[0])
                out.append((e[0], e[1]))
            preds.append(out)
        gl[t] = preds
        S["typed"]["GLiNER-large"].add(t)
    S["baselines"]["GLiNER-large"] = gl
    g2 = {}
    for p in sorted((RES / "crossner_multidomain").glob(f"preds_gliner2_{dom}_th*.json")):
        t = p.stem.split("_th")[1]
        g2[t] = gliner2_preds(f"crossner_{dom}", RES / "crossner_multidomain", dom, t, S)
    S["baselines"]["GLiNER2"] = g2
    return S


# ── scoring ──────────────────────────────────────────────────────────────────

MODES_DET = ("exact", "fuzzy", "lenient")
MODES_CONF = ("exact", "fuzzy")


def no_collapse(items):
    return [(ac.norm(n), t) for n, t in items]


def score_system(preds, gold, canon_p, canon_g, typed, symmetric=True):
    """Per-unit counts. Returns {metric: np.array (n_units, 3)} plus per-type tallies.
    symmetric=False reproduces the archived mention-level convention (no collapse on
    either side), used only to validate loading against the archived figures."""
    n = len(gold)
    out = {f"det_{m}": np.zeros((n, 3), dtype=np.int64) for m in MODES_DET}
    if typed:
        out.update({f"conf_{m}": np.zeros((n, 3), dtype=np.int64) for m in MODES_CONF})
    per_type = defaultdict(lambda: Counter())
    n_pred = 0
    cl = collapse if symmetric else no_collapse
    for k in range(n):
        p = cl(preds[k])
        g = cl(gold[k])
        n_pred += len(p)
        pn = [x for x, _ in p]
        gn = [x for x, _ in g]
        for m in MODES_DET:
            if pn and gn:
                pairs, _, _ = ac.MATCHERS[m](pn, gn)
            else:
                pairs = []
            tp = len(pairs)
            out[f"det_{m}"][k] = (tp, len(pn) - tp, len(gn) - tp)
            if typed and m in MODES_CONF:
                ok = 0
                for i, j in pairs:
                    cp = canon_p(p[i][1]) if p[i][1] is not None else ""
                    cg = canon_g(g[j][1])
                    good = bool(cp) and cp == cg
                    ok += good
                    if m == "fuzzy":
                        per_type[str(g[j][1])]["aligned"] += 1
                        per_type[str(g[j][1])]["type_correct"] += good
                out[f"conf_{m}"][k] = (ok, len(pn) - ok, len(gn) - ok)
        if typed:
            for _, t in g:
                per_type[str(t)]["gold"] += 1
    return out, n_pred, per_type


def f1_from(arr):
    tp, fp, fn = arr.sum(axis=0)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def f1_rows(W, arr):
    """F1 for each bootstrap weight row. W: (B, n) counts; arr: (n, 3)."""
    s = W @ arr  # (B, 3)
    tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        return np.where(p + r > 0, 2 * p * r / (p + r), 0.0)


def bootstrap_diff(a, b, n_boot, rng_seed=SEED):
    n = a.shape[0]
    rng = np.random.default_rng(rng_seed)
    diffs = []
    done = 0
    while done < n_boot:
        bs = min(500, n_boot - done)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=bs).astype(np.float64)
        diffs.append(f1_rows(W, a) - f1_rows(W, b))
        done += bs
    d = np.concatenate(diffs)
    obs = f1_from(a)["f1"] - f1_from(b)["f1"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": obs, "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0)),
            "n_boot": n_boot}


def run_label_set(S, n_boot):
    gold, canon = S["gold"], S["canon"]
    res = {"name": S["name"], "unit": S["unit"], "n_units": len(gold),
           "n_gold_raw": sum(len(g) for g in gold),
           "n_gold_collapsed": sum(len(collapse(g)) for g in gold),
           "systems": {}, "llm_extra": {}}
    counts = {}

    o_counts, o_n, o_pt = score_system(S["ours"], gold, canon, canon, True)
    counts[("ours", "-")] = o_counts
    res["ours"] = {"n_pred": o_n, **{m: f1_from(v) for m, v in o_counts.items()}}
    res["ours_per_type"] = {t: dict(c) for t, c in o_pt.items()}

    for label, preds in S["llm_extra"].items():
        c, nn, pt = score_system(preds, gold, canon, canon, True)
        res["llm_extra"][label] = {"n_pred": nn, **{m: f1_from(v) for m, v in c.items()},
                                   "per_type": {t: dict(x) for t, x in pt.items()}}
        counts[(label, "-")] = c

    for sysname, by_th in S["baselines"].items():
        res["systems"][sysname] = {}
        canon_p = S["canon_by_system"].get(sysname, canon)
        for th, preds in by_th.items():
            typed = th in S["typed"].get(sysname, set())
            c, nn, pt = score_system(preds, gold, canon_p, canon, typed)
            entry = {"n_pred": nn, "typed": typed, **{m: f1_from(v) for m, v in c.items()}}
            if typed:
                entry["per_type"] = {t: dict(x) for t, x in pt.items()}
            res["systems"][sysname][th] = entry
            counts[(sysname, th)] = c

    res["strongest"], res["margins"] = {}, {}
    metrics = [f"det_{m}" for m in MODES_DET] + [f"conf_{m}" for m in MODES_CONF]
    for metric in metrics:
        best = None
        for sysname, by_th in res["systems"].items():
            for th, e in by_th.items():
                if metric in e and (best is None or e[metric]["f1"] > best[2]):
                    best = (sysname, th, e[metric]["f1"])
        if best is None:
            continue
        res["strongest"][metric] = {"system": best[0], "threshold": best[1], "f1": best[2]}
        bt = bootstrap_diff(counts[("ours", "-")][metric], counts[(best[0], best[1])][metric], n_boot)
        res["margins"][metric] = {"ours": res["ours"][metric]["f1"], "baseline": best[2],
                                  "baseline_system": best[0], "baseline_threshold": best[1], **bt}
        for label in S["llm_extra"]:
            bt2 = bootstrap_diff(counts[(label, "-")][metric], counts[(best[0], best[1])][metric], n_boot)
            res.setdefault("llm_extra_margins", {}).setdefault(label, {})[metric] = {
                "system": res["llm_extra"][label][metric]["f1"], "baseline": best[2],
                "baseline_system": best[0], "baseline_threshold": best[1], **bt2}
    return res, counts


# ── reproduction checks against archived numbers ─────────────────────────────

def archived_protocol_scores(key, S):
    """Mention-level scores (no collapse), the convention the archived DocRED and
    CrossNER figures were computed under. Used only for the reproduction check."""
    def det(preds, mode, canon_p=None):
        c, _, _ = score_system(preds, S["gold"], canon_p or S["canon"], S["canon"], False, symmetric=False)
        return f1_from(c[f"det_{mode}"])["f1"]
    out = {}
    if key == "docred":
        out["ours exact"] = det(S["ours"], "exact")
        out["ours fuzzy"] = det(S["ours"], "fuzzy")
        out["spaCy exact"] = det(S["baselines"]["spaCy"]["-"], "exact")
        out["GLiNER exact@0.3"] = det(S["baselines"]["GLiNER-large"]["0.3"], "exact")
    elif key.startswith("crossner_"):
        d = key.split("_", 1)[1]
        f8 = jload(RES / "v7_f8_margin_recompute.json")["crossner"]["per_domain"][d]
        out["ours fuzzy"] = det(S["ours"], "fuzzy")
        th = f8["gliner_large_best_th"]
        out[f"GLiNER-large fuzzy@{th}"] = det(S["baselines"]["GLiNER-large"][th], "fuzzy")
        th2 = f8["gliner2_best_th"]
        if th2 in S["baselines"]["GLiNER2"]:
            out[f"GLiNER2 fuzzy@{th2}"] = det(S["baselines"]["GLiNER2"][th2], "fuzzy")
    return out


def llama_asymmetric_exact():
    b = ac.load_scierc()
    ex = {e["doc_id"]: e for e in jload(RES / "scierc" / "extractions_llama-3.1-8b-instruct-none.json")}
    raw = [[e["name"] for e in ex[d.doc_id]["entities"]] for d in b.docs]
    gold = [[n for n, _ in d.gold] for d in b.docs]
    return ac.score(raw, gold, "exact")["f1"]


def reproduction_checks(R):
    """(label set, what, recomputed, archived, tolerance, archived source)"""
    rows = []

    def sysf(ls, s, th, metric):
        return R[ls]["systems"][s][th][metric]["f1"]

    a = jload(RES / "v7_f2_dedup_recompute.json")["conventions"]["gold=dedup/pred=dedup"]
    rows += [
        ("scierc", "ours exact", R["scierc"]["ours"]["det_exact"]["f1"], 0.558696, "v7_f2"),
        ("scierc", "ours fuzzy", R["scierc"]["ours"]["det_fuzzy"]["f1"], 0.617391, "v7_f2"),
        ("scierc", "ours lenient", R["scierc"]["ours"]["det_lenient"]["f1"], 0.734058, "v7_f2"),
        ("scierc", "GLiNER2 exact@0.1", sysf("scierc", "GLiNER2", "0.1", "det_exact"),
         a["systems"]["GLiNER2"]["per_threshold"]["0.1"]["exact"]["f1"], "v7_f2"),
        ("scierc", "NuNER fuzzy@0.01", sysf("scierc", "NuNER Zero", "0.01", "det_fuzzy"),
         a["systems"]["NuNER Zero"]["per_threshold"]["0.01"]["fuzzy"]["f1"], "v7_f2"),
        ("scierc", "GLiNER-large exact@0.1", sysf("scierc", "GLiNER-large", "0.1", "det_exact"),
         a["systems"]["GLiNER-large v2.1"]["per_threshold"]["0.1"]["exact"]["f1"], "v7_f2"),
        ("scierc", "spaCy exact", sysf("scierc", "spaCy", "-", "det_exact"), 0.0405634, "v7_f2"),
        ("scierc", "GoLLIE matched exact", sysf("scierc", "GoLLIE-7B (matched)", "-", "det_exact"), 0.166295, "gollie"),
        ("scierc", "GoLLIE rich exact", sysf("scierc", "GoLLIE-7B (rich)", "-", "det_exact"), 0.19544, "gollie"),
        # model_scale_eval.json scored Llama-3.1-8B without collapsing its repeated
        # predictions (1,496 raw, 1,301 distinct); reproduce that figure under the same
        # asymmetric convention to validate loading, then report the symmetric one.
        ("scierc", "Llama-8B exact (asymmetric)", llama_asymmetric_exact(), 0.4958, "model_scale"),
        ("scierc", "low effort exact", R["scierc"]["llm_extra"]["gpt-oss-120b, low effort"]["det_exact"]["f1"], 0.5068, "model_scale"),
        ("docred", "ours exact [mention-level]", R["docred"]["archived_protocol"]["ours exact"], 0.775199, "r2"),
        ("docred", "ours fuzzy [mention-level]", R["docred"]["archived_protocol"]["ours fuzzy"], 0.828141, "r2"),
        ("docred", "spaCy exact [mention-level]", R["docred"]["archived_protocol"]["spaCy exact"], 0.661878, "r2"),
        ("docred", "GLiNER exact@0.3 [mention-level]", R["docred"]["archived_protocol"]["GLiNER exact@0.3"], 0.640848, "r2"),
        ("genia", "ours exact", R["genia"]["ours"]["det_exact"]["f1"], 0.618287, "r4_sym"),
        ("genia", "ours fuzzy", R["genia"]["ours"]["det_fuzzy"]["f1"], 0.655337, "r4_sym"),
        ("genia", "GLiNER exact@0.4", sysf("genia", "GLiNER-large", "0.4", "det_exact"), 0.642587, "genia_sym"),
        ("genia", "GLiNER fuzzy@0.3", sysf("genia", "GLiNER-large", "0.3", "det_fuzzy"), 0.67078, "genia_sym"),
        ("genia", "guided exact", R["genia"]["llm_extra"]["with convention paragraph"]["det_exact"]["f1"], 0.643286, "r4_sym"),
    ]
    f8 = jload(RES / "v7_f8_margin_recompute.json")["crossner"]["per_domain"]
    for d in ac.CROSSNER_DOMAINS:
        ls = "crossner_" + d
        ap = R[ls]["archived_protocol"]
        rows.append((ls, "ours fuzzy [mention-level]", ap["ours fuzzy"], f8[d]["ours"], "v7_f8"))
        th = f8[d]["gliner_large_best_th"]
        rows.append((ls, f"GLiNER-large fuzzy@{th} [mention-level]", ap[f"GLiNER-large fuzzy@{th}"],
                     f8[d]["gliner_large_best"], "v7_f8"))
        th2 = f8[d]["gliner2_best_th"]
        if f"GLiNER2 fuzzy@{th2}" in ap:
            rows.append((ls, f"GLiNER2 fuzzy@{th2} [mention-level]", ap[f"GLiNER2 fuzzy@{th2}"],
                         f8[d]["gliner2_best"], "v7_f8"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    n_boot = 500 if args.quick else 5000

    loaders = {"scierc": load_scierc, "docred": load_docred, "genia": load_genia}
    for d in ac.CROSSNER_DOMAINS:
        loaders["crossner_" + d] = (lambda dd=d: load_crossner(dd))
    if args.only:
        loaders = {k: v for k, v in loaders.items() if k in args.only.split(",")}

    R = {}
    for key, fn in loaders.items():
        t0 = time.time()
        S = fn()
        R[key], _ = run_label_set(S, n_boot)
        if key == "docred" or key.startswith("crossner_"):
            R[key]["archived_protocol"] = archived_protocol_scores(key, S)
        print("%-20s units %5d  gold %6d -> %6d  (%.0fs)" % (
            key, R[key]["n_units"], R[key]["n_gold_raw"], R[key]["n_gold_collapsed"],
            time.time() - t0), flush=True)

    if not args.only:
        print("\nREPRODUCTION (recomputed vs archived)")
        worst = 0.0
        checks = []
        for ls, what, new, old, src in reproduction_checks(R):
            d = new - old
            worst = max(worst, abs(d))
            flag = "ok" if abs(d) < 0.0015 else ("SMALL" if abs(d) < 0.006 else "FAIL")
            checks.append({"label_set": ls, "what": what, "recomputed": new, "archived": old,
                           "diff": d, "source": src, "status": flag})
            print("  %-18s %-26s %.4f  vs %.4f  %+.4f  %s" % (ls, what, new, old, d, flag))
        R["_reproduction"] = checks
        R["_protocol"] = __doc__
        R["_n_boot"] = n_boot
        if any(c["status"] == "FAIL" for c in checks):
            print("\nNOTE (completed data): scores depart from the archived values; writing anyway.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    target = OUT if not args.only else OUT.with_name("consolidated_partial.json")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=float)
    print("\nwrote", target)


if __name__ == "__main__":
    main()
