"""
R2 -- re-cache baseline predictions KEEPING the predicted type.

Every `data/results/**/preds_*.json` stores entity names only; the type each baseline
returned was thrown away at write time. The consequence is that the paper can report a
type-confusion table for one baseline on one benchmark and has to write "n/a" everywhere
else, so conformance -- the metric the paper argues matters -- is reported for our own
system alone. That is the weakest possible position from which to claim a conformance
advantage.

This re-runs the cached baselines under identical settings, storing (name, type) pairs to
NEW files, then scores each system three ways:

  detection    name-only F1, exact and fuzzy      -- reproduces the shipped number
  conformance  type-aware F1 under a documented crosswalk
  confusion    raw gold-tag x predicted-label counts over name-aligned pairs
               (crosswalk-free, so it is the artefact that cannot be argued with)

Every job is checkpointed per document to a JSONL cache and resumes where it stopped.
Error entries are purged before resuming, and each job asserts that its cache covers
every document before anything is scored.

CPU only, no API calls.

Jobs (in the priority order the experiment brief sets out):
  spacy_docred    spaCy en_core_web_lg on 998 DocRED dev docs      ~2 min
  gliner_docred   GLiNER-large v2.1 @0.3 on DocRED                 ~30 min
  gliner_genia    GLiNER-large v2.1 @0.4 on 3856 GENIA sentences   ~40 min
  nuner_scierc    NuNER Zero @0.01 on 100 SciERC docs              ~2 min
  gliner_scierc   GLiNER-large v2.1 @0.1 on SciERC (typed preds
                  already cached by run_gliner_typed_eval.py)      free
  crossner_<dom>  GLiNER-large v2.1 on a CrossNER domain           ~10 min each

Usage:
  python run_r2_typed_baselines.py --job spacy_docred
  python run_r2_typed_baselines.py --job all
  python run_r2_typed_baselines.py --score-only
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import logging

logging.disable(logging.INFO)

from config import get_config
from modules.llm_client import run_cached
import analysis_common as ac

BASE = Path(__file__).resolve().parents[2]  # the repository root
RESULTS = BASE / "data" / "results"


# ── type crosswalks ──────────────────────────────────────────────────────────
#
# Each baseline is prompted with, or natively emits, a label surface that is not the
# gold tag surface. A crosswalk is unavoidable; what matters is that it is stated.

def _squash(s):
    return str(s).lower().strip().replace(" ", "").replace("_", "").replace("-", "")


def canon_scierc(t):
    from run_per_type_eval import canon_type
    return canon_type(t)


def canon_genia(t):
    """GENIA: the prompt says "cell line", the gold tag is `cell_line`."""
    return _squash(t)


def canon_docred_tier1(t):
    """DocRED: GLiNER is prompted with the English expansion of each gold tag."""
    from fix_type_canonicalisation import make_canon
    return make_canon("docred", 1)(t)


# spaCy emits OntoNotes-5 labels, which are a different inventory from DocRED's six
# tags, so a crosswalk has to be asserted rather than derived. Two are reported:
#
#   strict  only the four pairs where the OntoNotes label IS the DocRED tag's own
#           expansion. Everything else is left unmapped and therefore always counts
#           as a type error. This is the floor.
#   full    the strict pairs plus the readings that follow from DocRED's own type
#           definitions: GPE/FAC are locations, DATE is a temporal expression, the
#           five numeric OntoNotes labels are numeric quantities, and DocRED's MISC is
#           defined as "named entities fitting none of the above", which is exactly
#           what NORP/EVENT/WORK_OF_ART/LAW/LANGUAGE/PRODUCT are.
#
# Reporting both makes visible how much of the conformance figure is the crosswalk.
SPACY_TO_DOCRED_STRICT = {
    "PERSON": "per", "ORG": "org", "LOC": "loc", "TIME": "time",
}
SPACY_TO_DOCRED_FULL = {
    **SPACY_TO_DOCRED_STRICT,
    "GPE": "loc", "FAC": "loc",
    "DATE": "time",
    "CARDINAL": "num", "ORDINAL": "num", "QUANTITY": "num",
    "PERCENT": "num", "MONEY": "num",
    "NORP": "misc", "EVENT": "misc", "WORK_OF_ART": "misc",
    "LAW": "misc", "LANGUAGE": "misc", "PRODUCT": "misc",
}


def make_spacy_canon(table):
    def canon(t):
        s = str(t).strip()
        if s.upper() in table:
            return table[s.upper()]
        low = _squash(s)
        for tag in ("per", "org", "loc", "time", "num", "misc"):
            if low == tag:
                return tag
        return "__unmapped__:" + low
    return canon


# ── job definitions ──────────────────────────────────────────────────────────

def _split(dataset):
    from modules.data_loader import load_dataset_split
    c = get_config()
    return load_dataset_split(dataset, c.raw_dir, c.processed_dir).test


def docs_docred():
    docs = _split("docred")
    return ([doc.doc_id for doc in docs], [doc.text for doc in docs],
            [[(e.name, e.type) for e in doc.entities_gt] for doc in docs])


def docs_scierc():
    docs = _split("scierc")
    return ([doc.doc_id for doc in docs], [doc.text for doc in docs],
            [[(e.name, e.type) for e in doc.entities_gt] for doc in docs])


def docs_genia():
    from run_genia_eval import load_genia_docs
    docs = load_genia_docs(10 ** 9)
    return ([str(i) for i in range(len(docs))], [d["text"] for d in docs],
            [d["entities"] for d in docs])


def docs_crossner(domain):
    b = ac.load_crossner(domain)
    return ([d.doc_id for d in b.docs], [d.text for d in b.docs],
            [list(d.gold) for d in b.docs])


# ── our own system, on exactly the same documents ────────────────────────────
#
# The point of R2 is a like-for-like conformance comparison, so our own cached
# predictions are read here too and scored with the identical matcher and crosswalk.

def ours_for(job_name, ids):
    dataset = JOBS[job_name]["dataset"]
    if dataset in ("docred", "scierc"):
        ex = json.load(open(RESULTS / dataset / "extractions.json", encoding="utf-8"))
        by_id = {e["doc_id"]: e for e in ex}
        return [[(e["name"], e.get("type", ""))
                 for e in by_id.get(i, {"entities": []})["entities"]] for i in ids]
    if dataset == "genia":
        got = {}
        for line in open(RESULTS / "genia" / "llm_cache_gpt-oss-120b-medium.jsonl",
                         encoding="utf-8"):
            r = json.loads(line)
            got[str(r["key"])] = [(e[0], e[1] if len(e) > 1 else "")
                                  for e in r["result"].get("entities", [])]
        return [got.get(i, []) for i in ids]
    if dataset.startswith("crossner_"):
        dom = dataset.split("_", 1)[1]
        got = {}
        for line in open(RESULTS / "crossner_multidomain" /
                         f"llm_cache_{dom}_gpt-oss-120b.jsonl", encoding="utf-8"):
            r = json.loads(line)
            got[int(str(r["key"]).split(":")[-1])] = [
                (e[0], e[1] if len(e) > 1 else "")
                for e in r["result"].get("entities", [])]
        return [got.get(k, []) for k in range(len(ids))]
    return None


def extractor_gliner(dataset, threshold, entity_types=None):
    from baselines.gliner_baseline import GLiNERBaseline
    g = GLiNERBaseline(dataset=dataset, threshold=threshold)
    if entity_types is not None:
        g.entity_types = entity_types
    g._load_model()
    return lambda text: [[n, t] for n, t in g.extract_entities(text)]


def extractor_spacy(model_name="en_core_web_lg"):
    from baselines.spacy_baseline import SpaCyBaseline
    sp = SpaCyBaseline(model_name=model_name)
    sp._load()
    return lambda text: [[n, t] for n, t in sp.extract_entities(text)]


def extractor_nuner(labels, threshold):
    """NuNER Zero is a token classifier; adjacent same-label spans must be merged
    (run_nuner_baseline.py:merge_entities) or the baseline scores near zero for
    reasons unrelated to its ability. The merge is reproduced exactly, keeping the
    label this time."""
    from gliner import GLiNER
    from run_nuner_baseline import merge_entities, MODEL_ID
    model = GLiNER.from_pretrained(MODEL_ID)

    def run(text):
        raw = sorted(model.predict_entities(text, labels, threshold=threshold),
                     key=lambda e: e["start"])
        return [[e["text"], e["label"]] for e in merge_entities(raw, text)]
    return run


def _crossner_labels(domain):
    from run_crossner_multidomain import DOMAINS
    return DOMAINS[domain]["entity_types_for_prompt"]


JOBS = {
    "spacy_docred": {
        "dataset": "docred", "dir": "docred",
        "out": "v7_preds_typed_spacy_en_core_web_lg_docred.jsonl",
        "shipped": "preds_spacy_en_core_web_lg_docred.json",
        "system": "spaCy en_core_web_lg", "docs": docs_docred,
        "make": lambda: extractor_spacy("en_core_web_lg"),
        "canon": {"strict": make_spacy_canon(SPACY_TO_DOCRED_STRICT),
                  "full": make_spacy_canon(SPACY_TO_DOCRED_FULL)},
        "gold_canon": make_spacy_canon(SPACY_TO_DOCRED_FULL),
    },
    "gliner_docred": {
        "dataset": "docred", "dir": "docred",
        "out": "v7_preds_typed_gliner_docred_th0.3.jsonl",
        "shipped": "preds_gliner_docred_th0.3.json",
        "system": "GLiNER-large v2.1 @0.3", "docs": docs_docred,
        "make": lambda: extractor_gliner("docred", 0.3),
        "canon": {"tier1": canon_docred_tier1},
        "gold_canon": canon_docred_tier1,
    },
    "gliner_genia": {
        "dataset": "genia", "dir": "genia",
        "out": "v7_preds_typed_gliner_genia_th0.4.jsonl",
        "shipped": "preds_gliner_genia_th0.4.json",
        "system": "GLiNER-large v2.1 @0.4", "docs": docs_genia,
        "make": lambda: extractor_gliner(
            "scierc", 0.4, ["DNA", "RNA", "protein", "cell line", "cell type"]),
        "canon": {"squash": canon_genia}, "gold_canon": canon_genia,
    },
    "gliner_scierc": {
        "dataset": "scierc", "dir": "scierc",
        "out": "v7_preds_typed_gliner_scierc_th0.1.jsonl",
        "shipped": "preds_gliner_typed_scierc_th0.1.json",
        "system": "GLiNER-large v2.1 @0.1", "docs": docs_scierc,
        "make": lambda: extractor_gliner("scierc", 0.1),
        "canon": {"tier0": canon_scierc}, "gold_canon": canon_scierc,
    },
    "nuner_scierc": {
        "dataset": "scierc", "dir": "scierc",
        "out": "v7_preds_typed_nuner_scierc_th0.01.jsonl",
        "shipped": "preds_nuner_scierc_th0.01.json",
        "system": "NuNER Zero @0.01", "docs": docs_scierc,
        "make": lambda: extractor_nuner(
            __import__("baselines.gliner_baseline", fromlist=["x"]).SCIERC_ENTITY_TYPES,
            0.01),
        "canon": {"tier0": canon_scierc}, "gold_canon": canon_scierc,
    },
}
for _d in ac.CROSSNER_DOMAINS:
    JOBS[f"crossner_{_d}"] = {
        "dataset": f"crossner_{_d}", "dir": "crossner_multidomain",
        "out": f"v7_preds_typed_gliner_{_d}.jsonl",
        "shipped": f"preds_gliner_{_d}.json",
        "system": f"GLiNER-large v2.1 ({_d})",
        "docs": (lambda d=_d: docs_crossner(d)),
        "make": (lambda d=_d: extractor_gliner("scierc", 0.4, _crossner_labels(d))),
        "canon": {"squash": _squash}, "gold_canon": _squash,
    }

PRIORITY = ["spacy_docred", "gliner_docred", "gliner_genia",
            "gliner_scierc", "nuner_scierc"] + \
           [f"crossner_{d}" for d in ac.CROSSNER_DOMAINS]


# ── cache plumbing ───────────────────────────────────────────────────────────

def purge_errors(cache_path: Path) -> int:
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


def load_typed_cache(cache_path: Path, n_docs: int):
    by_idx = {}
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_idx[int(r["key"])] = [(str(e[0]), str(e[1]) if len(e) > 1 else "")
                                     for e in r["result"].get("entities", []) or []]
    assert len(by_idx) == n_docs, (
        f"{cache_path.name}: cache covers {len(by_idx)} of {n_docs} documents -- "
        "refusing to score a subset")
    return [by_idx[i] for i in range(n_docs)]


def run_job(name, workers=1):
    job = JOBS[name]
    cache = RESULTS / job["dir"] / job["out"]
    _ids, texts, gold = job["docs"]()
    print(f"[{name}] {len(texts)} documents, {sum(len(g) for g in gold)} gold mentions")
    purge_errors(cache)

    already = 0
    if cache.exists():
        already = sum(1 for line in open(cache, encoding="utf-8") if line.strip())
    if already >= len(texts):
        print(f"[{name}] already complete ({already} items)")
        return

    fn = job["make"]()
    items = list(enumerate(texts))

    def work_fn(item):
        i, text = item
        return {"entities": fn(text)}

    run_cached(items, key_fn=lambda it: str(it[0]), work_fn=work_fn,
               cache_path=cache, max_workers=workers, desc=f"r2:{name}")
    purge_errors(cache)


# ── scoring ──────────────────────────────────────────────────────────────────

def detection(preds, gold, mode):
    tp = fp = fn = 0
    for p, g in zip(preds, gold):
        pn = [ac.norm(n) for n, _ in p]
        gn = [ac.norm(n) for n, _ in g]
        if not pn and not gn:
            continue
        if not pn:
            fn += len(gn); continue
        if not gn:
            fp += len(pn); continue
        m = ac.match_exact(pn, gn) if mode == "exact" else ac.match_fuzzy(pn, gn)
        tp += len(m[0]); fp += len(m[1]); fn += len(m[2])
    return ac.prf(tp, fp, fn)


def typed_f1(preds, gold, canon, thresh=80):
    """Type-aware F1: greedy one-to-one within a document, type equality required."""
    from fuzzywuzzy import fuzz
    TP = FP = FN = 0
    for pred, gt in zip(preds, gold):
        used, tp = set(), 0
        for pname, ptype in pred:
            best, bi = 0, -1
            pc = canon(ptype)
            for i, (gname, gtype) in enumerate(gt):
                if i in used or pc != canon(gtype):
                    continue
                s = fuzz.ratio(ac.norm(pname), ac.norm(gname))
                if s > best:
                    best, bi = s, i
            if best >= thresh and bi >= 0:
                used.add(bi); tp += 1
        TP += tp; FP += len(pred) - tp; FN += len(gt) - tp
    return ac.prf(TP, FP, FN)


def confusion(preds, gold, thresh=80, top=25):
    """Raw gold-tag x predicted-label counts over name-aligned pairs.

    No crosswalk is applied, so this table is the artefact a reader can check
    independently of any mapping decision.
    """
    from fuzzywuzzy import fuzz
    conf = Counter()
    pred_label_counts = Counter()
    aligned = 0
    for pred, gt in zip(preds, gold):
        for _, t in pred:
            pred_label_counts[str(t)] += 1
        pn = [ac.norm(n) for n, _ in pred]
        gn = [ac.norm(n) for n, _ in gt]
        if not pn or not gn:
            continue
        pairs, _, _ = ac.match_fuzzy(pn, gn, thresh)
        for i, j in pairs:
            conf[(str(gt[j][1]), str(pred[i][1]))] += 1
            aligned += 1
    return {"n_aligned_pairs": aligned,
            "gold_x_pred": [{"gold": g, "pred": p, "n": n}
                            for (g, p), n in conf.most_common(top)],
            "predicted_label_distribution": dict(pred_label_counts.most_common())}


def conformance_by_gold_type(preds, gold, canon, thresh=80):
    from fuzzywuzzy import fuzz
    ok, tot = Counter(), Counter()
    for pred, gt in zip(preds, gold):
        pn = [ac.norm(n) for n, _ in pred]
        gn = [ac.norm(n) for n, _ in gt]
        if not pn or not gn:
            continue
        pairs, _, _ = ac.match_fuzzy(pn, gn, thresh)
        for i, j in pairs:
            g = str(gt[j][1])
            tot[g] += 1
            if canon(pred[i][1]) == canon(gt[j][1]):
                ok[g] += 1
    return {t: {"aligned": tot[t], "type_correct": ok[t],
                "conformance": ok[t] / tot[t] if tot[t] else 0.0}
            for t in sorted(tot, key=lambda x: -tot[x])}


def score_job(name):
    job = JOBS[name]
    cache = RESULTS / job["dir"] / job["out"]
    if not cache.exists():
        return None
    ids, texts, gold = job["docs"]()
    preds = load_typed_cache(cache, len(texts))

    res = {"system": job["system"], "dataset": job["dataset"],
           "n_docs": len(texts), "n_gold": sum(len(g) for g in gold),
           "n_pred": sum(len(p) for p in preds),
           "detection_exact": detection(preds, gold, "exact"),
           "detection_fuzzy": detection(preds, gold, "fuzzy"),
           "type_aware": {k: typed_f1(preds, gold, c) for k, c in job["canon"].items()},
           "confusion": confusion(preds, gold),
           "conformance_by_gold_type": conformance_by_gold_type(
               preds, gold, job["gold_canon"]),
           }

    # Reproduction check against the shipped name-only cache: same model, same
    # threshold, deterministic, so the name lists must agree. A mismatch means the
    # re-run is NOT the same system and nothing derived from it may be reported.
    shipped_path = RESULTS / job["dir"] / job["shipped"]
    if shipped_path.exists():
        shipped = json.load(open(shipped_path, encoding="utf-8"))
        # shipped caches store either bare names or [name, type] pairs
        shipped = [[x[0] if isinstance(x, (list, tuple)) else x for x in doc]
                   for doc in shipped]
        if len(shipped) == len(preds):
            same = sum(1 for a, b in zip(shipped, preds)
                       if [ac.norm(x) for x in a] == [ac.norm(n) for n, _ in b])
            n_ship = sum(len(x) for x in shipped)
            res["reproduction_vs_shipped"] = {
                "shipped_file": job["shipped"], "docs_identical": same,
                "docs_total": len(preds), "n_pred_shipped": n_ship,
                "n_pred_rerun": res["n_pred"],
                "shipped_detection_exact_f1":
                    detection([[(n, "") for n in x] for x in shipped], gold, "exact")["f1"],
            }
        else:
            res["reproduction_vs_shipped"] = {
                "shipped_file": job["shipped"],
                "note": f"shipped covers {len(shipped)} docs, re-run {len(preds)}"}

    # our own system on the identical documents, identical matcher, identical crosswalk
    ours = ours_for(name, ids)
    if ours is not None and sum(len(o) for o in ours):
        res["ours_same_docs"] = {
            "n_pred": sum(len(o) for o in ours),
            "detection_exact": detection(ours, gold, "exact"),
            "detection_fuzzy": detection(ours, gold, "fuzzy"),
            "type_aware": {k: typed_f1(ours, gold, c) for k, c in job["canon"].items()},
            "conformance_by_gold_type": conformance_by_gold_type(
                ours, gold, job["gold_canon"]),
            "confusion": confusion(ours, gold),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="all")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    jobs = PRIORITY if args.job == "all" else args.job.split(",")
    for j in jobs:
        if j not in JOBS:
            raise SystemExit(f"unknown job {j!r}; known: {sorted(JOBS)}")

    if not args.score_only:
        for j in jobs:
            run_job(j, workers=args.workers)

    out_path = RESULTS / "v7_r2_typed_baselines.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}
    for j in jobs:
        r = score_job(j)
        if r is None:
            print(f"[{j}] no cache yet, skipped")
            continue
        out[j] = r
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=float)
        rep = r.get("reproduction_vs_shipped", {})
        print(f"\n=== {j}: {r['system']} on {r['dataset']} ===")
        print(f"  docs={r['n_docs']} gold={r['n_gold']} pred={r['n_pred']}")
        print(f"  detection  exact F1 {r['detection_exact']['f1']:.4f}   "
              f"fuzzy F1 {r['detection_fuzzy']['f1']:.4f}")
        for k, v in r["type_aware"].items():
            print(f"  type-aware [{k}]  P {v['precision']:.4f}  R {v['recall']:.4f}  "
                  f"F1 {v['f1']:.4f}")
        if rep:
            print(f"  reproduction vs {rep.get('shipped_file')}: "
                  f"{rep.get('docs_identical', '?')}/{rep.get('docs_total', '?')} docs "
                  f"identical, shipped exact F1 "
                  f"{rep.get('shipped_detection_exact_f1', float('nan')):.4f}")
        print("  conformance by gold type (over name-aligned pairs):")
        for t, v in list(r["conformance_by_gold_type"].items())[:10]:
            print(f"    {t:<24}{v['aligned']:>7} aligned  {v['conformance']:>7.3f}")
        print("  top gold x predicted-label confusions:")
        for c in r["confusion"]["gold_x_pred"][:10]:
            print(f"    gold {c['gold']:<20} -> pred {c['pred']:<24} {c['n']:>6}")
        o = r.get("ours_same_docs")
        if o:
            print("  OURS on the identical documents:")
            print(f"    detection  exact F1 {o['detection_exact']['f1']:.4f}   "
                  f"fuzzy F1 {o['detection_fuzzy']['f1']:.4f}   pred={o['n_pred']}")
            for k, v in o["type_aware"].items():
                print(f"    type-aware [{k}]  P {v['precision']:.4f}  "
                      f"R {v['recall']:.4f}  F1 {v['f1']:.4f}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
