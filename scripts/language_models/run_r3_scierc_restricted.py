"""
R3 -- restricted SciERC schema: does a DETECTION effect appear once the catch-all types go?

The paper's central mechanism claim is that supplying a type vocabulary improves
*detection* (finding the right spans at all) only when the schema narrows what counts as
an entity, and otherwise improves only *conformance* (labelling found spans correctly).
As published, that claim rests on a cross-corpus comparison -- SciERC (6 types, three of
which admit almost any noun phrase) against DocRED (6 closed proper-name types) -- which
is confounded by genre, annotation team and document length all at once.

This varies the moderator WITHIN SciERC. The ontology-aligned ablation prompt is re-run
with its entity vocabulary restricted to Task / Method / Metric, deleting Material,
OtherScientificTerm and Generic, i.e. exactly the categories that make SciERC's schema
non-restrictive. Nothing else about the prompt changes.

Three conditions are scored against the SAME gold, restricted to gold mentions of those
three types only:

  generic_ner        no type vocabulary at all       (cached, shipped)
  schema_aligned     the full 6-type vocabulary      (cached, shipped)
  restricted_schema  Task / Method / Metric only     (NEW, this run)

The decisive contrast is restricted_schema vs generic_ner on name-only detection F1. The
cached schema_aligned condition is included as the free third point that separates
"restricting the schema" from "supplying types at all"; without it a positive result
could not be attributed to restrictiveness.

Outputs (nothing is overwritten):
  cache : data/results/scierc/v7_prompt_abl_restricted_schema_<tag>.jsonl
  scores: data/results/scierc/v7_r3_scierc_restricted_<tag>.json

Usage:
  python run_r3_scierc_restricted.py --model openai/gpt-oss-120b --effort medium
  python run_r3_scierc_restricted.py --score-only
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from dotenv import load_dotenv

load_dotenv()

from config import get_config
from modules.data_loader import load_dataset_split
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached
from run_prompt_ablation import PROMPTS
from run_per_type_eval import canon_type
import analysis_common as ac

rng = np.random.default_rng(20260726)

KEEP_TYPES = {"task", "method", "metric"}
DROP_TYPES = {"material", "otherscientificterm", "generic"}

# ── the single manipulated variable ──────────────────────────────────────────
#
# PROMPTS["schema_aligned"], verbatim, minus the three catch-all type bullets. The JSON
# contract, the span instruction, the relation vocabulary and the user prefix are
# untouched, so the only thing that differs between this condition and the shipped
# schema_aligned condition is which entity categories the schema admits.
_DROP_BULLETS = [
    "- material: datasets, corpora, benchmarks, tools (e.g., ImageNet, Penn Treebank)\n",
    "- other scientific term: domain-specific terms not covered above\n",
    "- generic term: general terms used as references (e.g., 'model', 'approach', 'system')\n",
]
_ALIGNED = PROMPTS["schema_aligned"]["system"]
for _b in _DROP_BULLETS:
    assert _b in _ALIGNED, f"bullet not found verbatim in schema_aligned prompt: {_b!r}"
RESTRICTED_SYSTEM = _ALIGNED
for _b in _DROP_BULLETS:
    RESTRICTED_SYSTEM = RESTRICTED_SYSTEM.replace(_b, "", 1)
RESTRICTED_USER_PREFIX = PROMPTS["schema_aligned"]["user_prefix"]

CONNECTIVES = {"of", "the", "a", "an", "and", "or", "for", "in", "on", "at", "to",
               "de", "van", "von", "del", "da", "di", "-", "&", ",", "'s"}


def proper_like(s):
    toks = [t for t in str(s).split() if any(c.isalpha() for c in t)
            and t.lower() not in CONNECTIVES]
    return bool(toks) and all(t[0].isupper() or t.isupper() for t in toks)


def model_tag(model, effort):
    base = re.sub(r"[^a-zA-Z0-9._-]", "-", model.split("/")[-1])
    return f"{base}-{effort}" if effort else base


def purge_errors(cache_path: Path) -> int:
    """Trap (1): error entries in a JSONL cache count as done on resume. Drop them."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return 0
    keep, dropped = [], 0
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                dropped += 1
                continue
            if isinstance(rec.get("result"), dict) and "__error__" in rec["result"]:
                dropped += 1
                continue
            keep.append(line)
    if dropped:
        with open(cache_path, "w", encoding="utf-8") as f:
            for line in keep:
                f.write(line + "\n")
        print(f"[purge] dropped {dropped} error/corrupt entries from {cache_path.name}")
    return dropped


def load_cond_cache(path: Path, n_docs: int):
    by_idx = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = r["key"]
            idx = int(key.split(":")[-1]) if ":" in str(key) else int(key)
            res = r.get("result", {})
            by_idx[idx] = [(str(e[0]), str(e[1]) if len(e) > 1 else "")
                           for e in res.get("entities", []) or []]
    assert len(by_idx) == n_docs, (
        f"{path.name}: {len(by_idx)} cached items but {n_docs} documents -- "
        "refusing to score a subset")
    return [by_idx[i] for i in range(n_docs)]


# ── scoring ──────────────────────────────────────────────────────────────────

def det_counts(preds, golds, mode="fuzzy"):
    """Per-document name-only tp/fp/fn, plus matched-gold indices."""
    rows = []
    for p, g in zip(preds, golds):
        pn = [ac.norm(n) for n, _ in p]
        gn = [ac.norm(n) for n, _ in g]
        if not pn:
            rows.append({"tp": 0, "fp": 0, "fn": len(gn), "pairs": [], "fp_i": []})
            continue
        if not gn:
            rows.append({"tp": 0, "fp": len(pn), "fn": 0, "pairs": [],
                         "fp_i": list(range(len(pn)))})
            continue
        pairs, fp_i, fn_j = (ac.match_exact(pn, gn) if mode == "exact"
                             else ac.match_fuzzy(pn, gn))
        rows.append({"tp": len(pairs), "fp": len(fp_i), "fn": len(fn_j),
                     "pairs": pairs, "fp_i": fp_i})
    return rows


def micro(rows, idx=None):
    idx = range(len(rows)) if idx is None else idx
    return ac.prf(sum(rows[i]["tp"] for i in idx),
                  sum(rows[i]["fp"] for i in idx),
                  sum(rows[i]["fn"] for i in idx))


def typed_counts(preds, golds, thresh=80):
    from fuzzywuzzy import fuzz
    rows = []
    for pred, gt in zip(preds, golds):
        used, tp = set(), 0
        for pname, ptype in pred:
            best, bi = 0, -1
            pc = canon_type(ptype)
            for i, (gname, gtype) in enumerate(gt):
                if i in used or pc != canon_type(gtype):
                    continue
                s = fuzz.ratio(ac.norm(pname), ac.norm(gname))
                if s > best:
                    best, bi = s, i
            if best >= thresh and bi >= 0:
                used.add(bi); tp += 1
        rows.append({"tp": tp, "fp": len(pred) - tp, "fn": len(gt) - tp})
    return rows


def paired_boot(rows_a, rows_b, n=10000):
    """Paired document-level bootstrap of the F1 delta (a - b).

    Documents are resampled once and the SAME resample is applied to both conditions,
    which is what makes the interval paired: the two systems saw identical documents, so
    the between-document variance that is common to both cancels.
    """
    m = len(rows_a)
    A = np.array([[r["tp"], r["fp"], r["fn"]] for r in rows_a], float)
    B = np.array([[r["tp"], r["fp"], r["fn"]] for r in rows_b], float)

    def f1(v):
        tp, fp, fn = v
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    d = np.empty(n)
    for k in range(n):
        s = rng.integers(0, m, m)
        d[k] = f1(A[s].sum(0)) - f1(B[s].sum(0))
    obs = f1(A.sum(0)) - f1(B.sum(0))
    return {"delta": obs, "boot_mean": float(d.mean()),
            "ci95_lo": float(np.percentile(d, 2.5)),
            "ci95_hi": float(np.percentile(d, 97.5)),
            "p_two_sided_sign_flip": float(2 * min((d <= 0).mean(), (d >= 0).mean()))}


def fp_profile(preds, rows):
    n = proper = 0
    lens = []
    for p, r in zip(preds, rows):
        for i in r["fp_i"]:
            name = p[i][0]
            n += 1
            lens.append(len(str(name).split()))
            if proper_like(name):
                proper += 1
    return {"n_fp": n, "proper_like_rate": proper / n if n else float("nan"),
            "mean_len_tokens": float(np.mean(lens)) if lens else float("nan")}


def recall_by_gold_type(golds, rows):
    hit, tot = Counter(), Counter()
    for g, r in zip(golds, rows):
        matched = {j for _, j in r["pairs"]}
        for j, (_, t) in enumerate(g):
            tot[t] += 1
            if j in matched:
                hit[t] += 1
    return {t: {"gold": tot[t], "recall": hit[t] / tot[t]} for t in sorted(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-docs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    model = settings["model"]
    tag = model_tag(model, settings["effort"])

    config = get_config()
    rd = config.results_dir / "scierc"
    cache_path = rd / f"v7_prompt_abl_restricted_schema_{tag}.jsonl"

    data = load_dataset_split("scierc", config.raw_dir, config.processed_dir)
    docs = data.test[:args.max_docs]
    gold_full = [[(e.name, e.type) for e in d.entities_gt] for d in docs]
    gold_restr = [[(n, t) for n, t in g if canon_type(t) in KEEP_TYPES] for g in gold_full]
    gold_drop = [[(n, t) for n, t in g if canon_type(t) in DROP_TYPES] for g in gold_full]
    print(f"docs={len(docs)}  gold(all types)={sum(len(g) for g in gold_full)}  "
          f"gold(Task/Method/Metric)={sum(len(g) for g in gold_restr)}  "
          f"gold(dropped types)={sum(len(g) for g in gold_drop)}")

    elapsed = 0.0
    if not args.score_only:
        purge_errors(cache_path)
        client = build_client(settings)
        indexed = list(enumerate(docs))

        def work_fn(item):
            idx, doc = item
            parsed = chat_json(client, model, RESTRICTED_SYSTEM,
                               RESTRICTED_USER_PREFIX + doc.text,
                               max_tokens=4096, temperature=0.1, effort=settings["effort"])
            if "__error__" in parsed:
                return {"entities": [], "__error__": parsed["__error__"]}
            ents = [[str(e["name"]).strip(), str(e.get("type", "")).strip()]
                    for e in parsed.get("entities", []) or []
                    if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()]
            return {"entities": ents}

        t0 = time.time()
        run_cached(indexed, key_fn=lambda it: f"restricted_schema:{it[0]}", work_fn=work_fn,
                   cache_path=cache_path, max_workers=args.workers,
                   desc=f"r3-restricted:{tag}")
        elapsed = time.time() - t0
        purge_errors(cache_path)

    conds = {
        "generic_ner": load_cond_cache(rd / f"prompt_abl_generic_ner_{tag}.jsonl", len(docs)),
        "schema_aligned": load_cond_cache(rd / f"prompt_abl_schema_aligned_{tag}.jsonl", len(docs)),
        "restricted_schema": load_cond_cache(cache_path, len(docs)),
    }

    out = {"experiment": "R3_scierc_restricted_schema", "n_docs": len(docs),
           "model": model, "effort": settings["effort"],
           "inference_seconds": elapsed,
           "gold_all_types": sum(len(g) for g in gold_full),
           "gold_restricted": sum(len(g) for g in gold_restr),
           "restricted_system_prompt": RESTRICTED_SYSTEM,
           "gold_sets": {}, "conditions": {}, "contrasts": {}}

    for gname, gold in (("restricted_TaskMethodMetric", gold_restr),
                        ("all_six_types", gold_full),
                        ("dropped_Material_OtherSci_Generic", gold_drop)):
        out["gold_sets"][gname] = {"n_gold": sum(len(g) for g in gold)}
        for cname, preds in conds.items():
            rf = det_counts(preds, gold, "fuzzy")
            re_ = det_counts(preds, gold, "exact")
            tr = typed_counts(preds, gold)
            key = f"{gname}|{cname}"
            out["conditions"][key] = {
                "detection_fuzzy": micro(rf), "detection_exact": micro(re_),
                "type_aware_fuzzy": micro(tr),
                "n_pred": sum(len(p) for p in preds),
                "fp_profile_fuzzy": fp_profile(preds, rf),
                "recall_by_gold_type": recall_by_gold_type(gold, rf),
            }
        for a, b in (("restricted_schema", "generic_ner"),
                     ("schema_aligned", "generic_ner"),
                     ("restricted_schema", "schema_aligned")):
            ra = det_counts(conds[a], gold, "fuzzy")
            rb = det_counts(conds[b], gold, "fuzzy")
            ta = typed_counts(conds[a], gold)
            tb = typed_counts(conds[b], gold)
            out["contrasts"][f"{gname}|{a}_minus_{b}"] = {
                "detection_fuzzy": paired_boot(ra, rb),
                "detection_exact": paired_boot(det_counts(conds[a], gold, "exact"),
                                               det_counts(conds[b], gold, "exact")),
                "type_aware_fuzzy": paired_boot(ta, tb),
                "delta_precision": micro(ra)["precision"] - micro(rb)["precision"],
                "delta_recall": micro(ra)["recall"] - micro(rb)["recall"],
            }

    # surface-form profile of the gold that survives vs the gold that is dropped
    kept = [n for g in gold_full for n, t in g if canon_type(t) in KEEP_TYPES]
    dropped = [n for g in gold_full for n, t in g if canon_type(t) in DROP_TYPES]
    out["gold_surface_profile"] = {
        "restricted_TaskMethodMetric": {
            "n": len(kept),
            "proper_like_rate": sum(map(proper_like, kept)) / len(kept) if kept else 0.0},
        "dropped_Material_OtherSci_Generic": {
            "n": len(dropped),
            "proper_like_rate": sum(map(proper_like, dropped)) / len(dropped) if dropped else 0.0},
        "all_six_types": {
            "n": len(kept) + len(dropped),
            "proper_like_rate": (sum(map(proper_like, kept)) + sum(map(proper_like, dropped)))
            / max(1, len(kept) + len(dropped))},
    }

    # ── report ───────────────────────────────────────────────────────────────
    # The decisive mechanism check. If the restricted schema works by telling the model
    # which spans are NOT entities, it must suppress recall on the three DROPPED gold
    # types far more than on the three KEPT ones. If it merely emits less of everything,
    # the two suppression rates will be similar.
    supp = {}
    for c in ("generic_ner", "schema_aligned", "restricted_schema"):
        supp[c] = {
            "recall_kept": out["conditions"][f"restricted_TaskMethodMetric|{c}"]
            ["detection_fuzzy"]["recall"],
            "recall_dropped": out["conditions"][f"dropped_Material_OtherSci_Generic|{c}"]
            ["detection_fuzzy"]["recall"]}
    for c in ("schema_aligned", "restricted_schema"):
        g = supp["generic_ner"]
        supp[c]["suppression_vs_generic_kept"] = 1 - supp[c]["recall_kept"] / g["recall_kept"]
        supp[c]["suppression_vs_generic_dropped"] = (
            1 - supp[c]["recall_dropped"] / g["recall_dropped"])
        supp[c]["selectivity_ratio"] = (
            supp[c]["suppression_vs_generic_dropped"] /
            supp[c]["suppression_vs_generic_kept"]
            if supp[c]["suppression_vs_generic_kept"] else float("inf"))
    out["off_schema_suppression"] = supp

    for gname in ("restricted_TaskMethodMetric", "all_six_types",
                  "dropped_Material_OtherSci_Generic"):
        print(f"\n=== gold = {gname}  (n={out['gold_sets'][gname]['n_gold']}) ===")
        print(f"{'condition':<20}{'#pred':>7}{'detP':>8}{'detR':>8}{'detF1':>8}"
              f"{'exactF1':>9}{'typedF1':>9}{'FPproper':>10}")
        for cname in ("generic_ner", "schema_aligned", "restricted_schema"):
            c = out["conditions"][f"{gname}|{cname}"]
            d = c["detection_fuzzy"]
            print(f"{cname:<20}{c['n_pred']:>7}{d['precision']:>8.4f}{d['recall']:>8.4f}"
                  f"{d['f1']:>8.4f}{c['detection_exact']['f1']:>9.4f}"
                  f"{c['type_aware_fuzzy']['f1']:>9.4f}"
                  f"{c['fp_profile_fuzzy']['proper_like_rate']:>10.3f}")
        print(f"\n{'contrast':<36}{'dF1':>9}{'CI95 lo':>10}{'CI95 hi':>10}{'dP':>9}{'dR':>9}")
        for a, b in (("restricted_schema", "generic_ner"),
                     ("schema_aligned", "generic_ner"),
                     ("restricted_schema", "schema_aligned")):
            k = f"{gname}|{a}_minus_{b}"
            v = out["contrasts"][k]
            df = v["detection_fuzzy"]
            print(f"{a+' - '+b:<36}{df['delta']:>+9.4f}{df['ci95_lo']:>+10.4f}"
                  f"{df['ci95_hi']:>+10.4f}{v['delta_precision']:>+9.4f}"
                  f"{v['delta_recall']:>+9.4f}")
            tv = v["type_aware_fuzzy"]
            print(f"{'   (type-aware)':<36}{tv['delta']:>+9.4f}{tv['ci95_lo']:>+10.4f}"
                  f"{tv['ci95_hi']:>+10.4f}")

    print("\n=== off-schema suppression (recall, fuzzy name-only) ===")
    print(f"{'condition':<20}{'R kept':>9}{'R dropped':>11}"
          f"{'supp kept':>11}{'supp dropped':>14}{'selectivity':>13}")
    for c in ("generic_ner", "schema_aligned", "restricted_schema"):
        s = supp[c]
        print(f"{c:<20}{s['recall_kept']:>9.4f}{s['recall_dropped']:>11.4f}"
              f"{s.get('suppression_vs_generic_kept', 0.0):>11.3f}"
              f"{s.get('suppression_vs_generic_dropped', 0.0):>14.3f}"
              f"{s.get('selectivity_ratio', float('nan')):>13.2f}")

    print("\n=== gold surface profile (proper-name-like rate) ===")
    for k, v in out["gold_surface_profile"].items():
        print(f"  {k:<34}n={v['n']:<6}proper-like {v['proper_like_rate']:.3f}")

    print("\n=== recall by gold type, restricted gold, fuzzy name-only ===")
    print(f"{'type':<22}{'gold':>7}{'generic':>10}{'aligned':>10}{'restricted':>12}")
    base = out["conditions"]["restricted_TaskMethodMetric|generic_ner"]["recall_by_gold_type"]
    for t in sorted(base, key=lambda t: -base[t]["gold"]):
        row = [out["conditions"][f"restricted_TaskMethodMetric|{c}"]["recall_by_gold_type"]
               .get(t, {"recall": 0.0})["recall"]
               for c in ("generic_ner", "schema_aligned", "restricted_schema")]
        print(f"{t:<22}{base[t]['gold']:>7}{row[0]:>10.4f}{row[1]:>10.4f}{row[2]:>12.4f}")

    out_path = rd / f"v7_r3_scierc_restricted_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
