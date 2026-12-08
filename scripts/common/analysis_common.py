"""
Shared loaders for the v7 post-hoc analyses.

Everything here reads from disk only: raw benchmark files, the locally cached
HuggingFace copies of JNLPBA and CrossNER, the cached gpt-oss extractions, and the
cached baseline prediction files. No LLM inference, no API calls, no GPU.

The gold sets constructed here are deliberately identical to the ones the paper's
headline tables score against, so that every derived quantity reconciles with a
published number:

  SciERC  100 docs, gold deduplicated by lowercase surface within a document (1,509)
  DocRED  998 dev docs, one gold entity per vertexSet entry (19,528)
  GENIA   3,856 test sentences, every BIO mention (8,662)
  CrossNER five validation splits, every BIO mention, mentions of length 1 char dropped
           (as run_crossner_multidomain.load_crossner_domain does)

Usage: import from the analysis_*.py scripts. Running it directly prints a
reproduction check against the paper's tables.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

def _find_dir(*candidates: str) -> Path:
    """Locate a data directory by walking up from this file.

    The working tree keeps code and `data/` side by side; the release bundle
    puts code under `code/` and the artifacts under `results/`. Searching upward
    for either shape means every analysis script runs unchanged in both, instead
    of the release shipping paths that resolve to nothing.
    """
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents):
        for c in candidates:
            p = base / c
            if p.is_dir():
                return p
    return here / candidates[0]


BASE = Path(__file__).resolve().parent
RESULTS = _find_dir("data/results", "results")
RAW = _find_dir("data/raw", "raw")

sys.path.insert(0, str(BASE))


# ── unified containers ───────────────────────────────────────────────────────

@dataclass
class Doc:
    doc_id: str
    tokens: list          # whitespace tokens; " ".join(tokens) == the text given to models
    gold: list            # [(name, type)] in the same units the paper scores
    gold_spans: list      # [(start_tok, end_tok_inclusive, type)] every gold mention
    ours: list = field(default_factory=list)    # [(name, type)]
    base: list = field(default_factory=list)    # [name] (baselines cache names only)

    @property
    def text(self):
        return " ".join(self.tokens)

    @property
    def n_tokens(self):
        return len(self.tokens)


@dataclass
class Bench:
    name: str
    docs: list
    baseline_name: str
    label_set: list          # the type names supplied in the prompt / to the baseline
    gold_type_names: list    # the tag inventory as annotated
    protocol: str            # protocol under which the paper's headline margin is quoted


# ── SciERC ───────────────────────────────────────────────────────────────────

SCIERC_LABELS = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]


def load_scierc(baseline="nuner", threshold="0.01"):
    path = RAW / "scierc" / "processed_data" / "json" / "test.json"
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            toks = []
            for s in d["sentences"]:
                toks.extend(s)
            spans = [(s, e, t) for sent in d["ner"] for s, e, t in sent]
            seen, gold = set(), []
            for s, e, t in spans:
                name = " ".join(toks[s:e + 1])
                if name.lower() not in seen:
                    seen.add(name.lower())
                    gold.append((name, t))
            docs.append(Doc(d["doc_key"], toks, gold, spans))

    ex = json.load(open(RESULTS / "scierc" / "extractions.json", encoding="utf-8"))
    by_id = {e["doc_id"]: e for e in ex}
    for doc in docs:
        doc.ours = [(e["name"], e.get("type", ""))
                    for e in by_id.get(doc.doc_id, {"entities": []})["entities"]]

    fname = {"nuner": f"preds_nuner_scierc_th{threshold}.json",
             "gliner2": f"preds_gliner2_scierc_th{threshold}.json",
             "gliner": "preds_gliner_scierc.json"}[baseline]
    preds = json.load(open(RESULTS / "scierc" / fname, encoding="utf-8"))
    for doc, p in zip(docs, preds):
        doc.base = list(p)

    return Bench("scierc", docs,
                 {"nuner": "NuNER Zero", "gliner2": "GLiNER2",
                  "gliner": "GLiNER-large v2.1"}[baseline],
                 SCIERC_LABELS, SCIERC_LABELS, "exact/fuzzy")


# ── DocRED ───────────────────────────────────────────────────────────────────

DOCRED_LABELS = ["PER", "ORG", "LOC", "TIME", "NUM", "MISC"]


def load_docred(baseline="spacy", max_docs=None):
    raw = json.load(open(RAW / "docred" / "dev.json", encoding="utf-8"))
    docs = []
    for i, d in enumerate(raw):
        sents = d.get("sents", [])
        toks, offs = [], []
        for s in sents:
            offs.append(len(toks))
            toks.extend(s)
        gold, spans = [], []
        for vertex in d.get("vertexSet", []):
            if not vertex:
                continue
            gold.append((vertex[0].get("name", ""), vertex[0].get("type", "UNK")))
            for m in vertex:
                sid = m.get("sent_id", 0)
                if sid >= len(offs):
                    continue
                a, b = m["pos"]
                spans.append((offs[sid] + a, offs[sid] + b - 1, m.get("type", "UNK")))
        docs.append(Doc(f"docred_{d.get('title', i)}", toks, gold, spans))
    if max_docs:
        docs = docs[:max_docs]

    ex = json.load(open(RESULTS / "docred" / "extractions.json", encoding="utf-8"))
    by_id = {e["doc_id"]: e for e in ex}
    for doc in docs:
        doc.ours = [(e["name"], e.get("type", ""))
                    for e in by_id.get(doc.doc_id, {"entities": []})["entities"]]

    fname = {"spacy": "preds_spacy_en_core_web_lg_docred.json",
             "gliner": "preds_gliner_docred_th0.3.json"}[baseline]
    preds = json.load(open(RESULTS / "docred" / fname, encoding="utf-8"))
    for doc, p in zip(docs, preds):
        doc.base = list(p)

    return Bench("docred", docs,
                 {"spacy": "spaCy en_core_web_lg", "gliner": "GLiNER-large v2.1"}[baseline],
                 DOCRED_LABELS, DOCRED_LABELS, "exact/fuzzy")


# ── GENIA (JNLPBA) ───────────────────────────────────────────────────────────

GENIA_LABELS = ["DNA", "RNA", "protein", "cell line", "cell type"]
JNLPBA_TAG_MAP = {
    1: ("B", "DNA"), 2: ("I", "DNA"), 3: ("B", "RNA"), 4: ("I", "RNA"),
    5: ("B", "cell_line"), 6: ("I", "cell_line"), 7: ("B", "cell_type"),
    8: ("I", "cell_type"), 9: ("B", "protein"), 10: ("I", "protein"),
}


def load_genia(threshold="0.4"):
    from datasets import load_dataset
    ds = load_dataset("siddharthtumre/jnlpba-split")["test"]
    docs = []
    for i, item in enumerate(ds):
        toks, tags = item["tokens"], item["ner_tags"]
        gold, spans = [], []
        j = 0
        while j < len(tags):
            t = tags[j]
            if t in JNLPBA_TAG_MAP and JNLPBA_TAG_MAP[t][0] == "B":
                etype = JNLPBA_TAG_MAP[t][1]
                k, itag = j + 1, t + 1
                while k < len(tags) and tags[k] == itag:
                    k += 1
                gold.append((" ".join(toks[j:k]), etype))
                spans.append((j, k - 1, etype))
                j = k
            else:
                j += 1
        docs.append(Doc(f"genia_{i}", list(toks), gold, spans))

    cache = RESULTS / "genia" / "llm_cache_gpt-oss-120b-medium.jsonl"
    got = {}
    for line in open(cache, encoding="utf-8"):
        rec = json.loads(line)
        got[int(rec["key"])] = [(e[0], e[1] if len(e) > 1 else "")
                                for e in rec["result"].get("entities", [])]
    for i, doc in enumerate(docs):
        doc.ours = got.get(i, [])

    preds = json.load(open(RESULTS / "genia" / f"preds_gliner_genia_th{threshold}.json",
                           encoding="utf-8"))
    for doc, p in zip(docs, preds):
        doc.base = list(p)

    return Bench("genia", docs, "GLiNER-large v2.1", GENIA_LABELS,
                 ["DNA", "RNA", "protein", "cell_line", "cell_type"], "exact/fuzzy")


# ── CrossNER ─────────────────────────────────────────────────────────────────

def load_crossner(domain):
    # resolve_tag is imported rather than reimplemented: this loader and
    # run_crossner_multidomain's both used a plain dict lookup on tag_to_type, and
    # both silently mismapped every underscored tag surface. Two copies of one
    # mapping is how that survived, so there is now one.
    from run_crossner_multidomain import DOMAINS, resolve_tag
    from datasets import load_dataset
    cfg = DOMAINS[domain]
    ds = load_dataset(cfg["hf_dataset"], cfg["hf_config"])
    split = "validation" if "validation" in ds else list(ds.keys())[0]
    t2t = cfg["tag_to_type"]

    docs = []
    for i, item in enumerate(ds[split]):
        toks = list(item["tokens"])
        tags = [t if isinstance(t, str) else str(t) for t in item["ner_tags"]]
        gold, spans = [], []
        j = 0
        while j < len(tags):
            if tags[j].startswith("B-"):
                raw = tags[j][2:]
                mapped, _ = resolve_tag(raw, t2t)
                k, icont = j + 1, "I-" + raw
                while k < len(tags) and tags[k] == icont:
                    k += 1
                name = " ".join(toks[j:k])
                if len(name) > 1:
                    gold.append((name, mapped))
                    spans.append((j, k - 1, mapped))
                j = k
            else:
                j += 1
        docs.append(Doc(f"{domain}_{i}", toks, gold, spans))

    cache = RESULTS / "crossner_multidomain" / f"llm_cache_{domain}_gpt-oss-120b.jsonl"
    got = {}
    for line in open(cache, encoding="utf-8"):
        rec = json.loads(line)
        got[int(rec["key"].split(":")[1])] = [
            (e[0], e[1] if len(e) > 1 else "") for e in rec["result"].get("entities", [])]
    for i, doc in enumerate(docs):
        doc.ours = got.get(i, [])

    preds = json.load(open(RESULTS / "crossner_multidomain" / f"preds_gliner_{domain}.json",
                           encoding="utf-8"))
    for doc, p in zip(docs, preds):
        doc.base = list(p)

    return Bench(f"crossner_{domain}", docs, "GLiNER-large v2.1",
                 cfg["entity_types_for_prompt"], sorted(t2t.values()), "fuzzy")


CROSSNER_DOMAINS = ["ai", "literature", "music", "politics", "science"]


def load_all(scierc_baseline="nuner"):
    """All eight label sets keyed by benchmark name."""
    out = {"scierc": load_scierc(scierc_baseline), "docred": load_docred("spacy"),
           "genia": load_genia("0.4")}
    for d in CROSSNER_DOMAINS:
        out[f"crossner_{d}"] = load_crossner(d)
    return out


# ── scoring helpers (identical semantics to evaluation/ner_metrics.py) ───────

def norm(s):
    return str(s).lower().strip()


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def match_exact(pred, gold):
    """Greedy one-to-one exact match. Returns (pairs, unmatched_pred_i, unmatched_gold_j)."""
    idx = {}
    for j, g in enumerate(gold):
        idx.setdefault(g, []).append(j)
    used_g, pairs = set(), []
    for i, p in enumerate(pred):
        for j in idx.get(p, []):
            if j in used_g:
                continue
            used_g.add(j)
            pairs.append((i, j))
            break
    mp = {i for i, _ in pairs}
    return pairs, [i for i in range(len(pred)) if i not in mp], \
        [j for j in range(len(gold)) if j not in used_g]


def match_fuzzy(pred, gold, threshold=80):
    """Greedy best-match fuzzy alignment, same order of operations as NERMetrics."""
    from fuzzywuzzy import fuzz
    used_g, pairs = set(), []
    for i, p in enumerate(pred):
        best, bj = 0, -1
        for j, g in enumerate(gold):
            if j in used_g:
                continue
            s = fuzz.ratio(p, g)
            if s > best:
                best, bj = s, j
        if best >= threshold and bj >= 0:
            used_g.add(bj)
            pairs.append((i, bj))
    mp = {i for i, _ in pairs}
    return pairs, [i for i in range(len(pred)) if i not in mp], \
        [j for j in range(len(gold)) if j not in used_g]


def match_lenient(pred, gold):
    """Greedy one-to-one substring containment, mirroring NERMetrics._contains_match."""
    used_g, pairs = set(), []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if j in used_g:
                continue
            if p in g or g in p:
                used_g.add(j)
                pairs.append((i, j))
                break
    mp = {i for i, _ in pairs}
    return pairs, [i for i in range(len(pred)) if i not in mp], \
        [j for j in range(len(gold)) if j not in used_g]


MATCHERS = {"exact": match_exact, "fuzzy": match_fuzzy, "lenient": match_lenient}


def score(pred_docs, gold_docs, mode="exact"):
    # An unrecognised mode used to fall through to fuzzy, so score(..., "lenient")
    # returned fuzzy numbers under a lenient label. Look the matcher up instead,
    # and fail loudly on a name that does not exist.
    try:
        matcher = MATCHERS[mode]
    except KeyError:
        raise ValueError(
            f"Unknown match mode {mode!r}; expected one of {sorted(MATCHERS)}") from None
    tp = fp = fn = 0
    for p, g in zip(pred_docs, gold_docs):
        p = [norm(x) for x in p]
        g = [norm(x) for x in g]
        if not p and not g:
            continue
        if not p:
            fn += len(g); continue
        if not g:
            fp += len(p); continue
        m = matcher(p, g)
        tp += len(m[0]); fp += len(m[1]); fn += len(m[2])
    return prf(tp, fp, fn)


def ours_names(bench):
    return [[n for n, _ in d.ours] for d in bench.docs]


def gold_names(bench):
    return [[n for n, _ in d.gold] for d in bench.docs]


def base_names(bench):
    return [list(d.base) for d in bench.docs]


# ── reproduction check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    expect = {
        "scierc": {"ours_exact": 0.559, "ours_fuzzy": 0.617, "base_exact": 0.483},
        "docred": {"ours_exact": 0.775, "ours_fuzzy": 0.828, "base_exact": 0.662},
        "genia": {"ours_exact": 0.618, "ours_fuzzy": 0.646, "base_exact": 0.632},
        "crossner_ai": {"ours_fuzzy": 0.846, "base_fuzzy": 0.759},
        "crossner_literature": {"ours_fuzzy": 0.857, "base_fuzzy": 0.805},
        "crossner_music": {"ours_fuzzy": 0.918, "base_fuzzy": 0.868},
        "crossner_politics": {"ours_fuzzy": 0.868, "base_fuzzy": 0.786},
        "crossner_science": {"ours_fuzzy": 0.842, "base_fuzzy": 0.791},
    }
    benches = load_all()
    print(f"{'bench':<22}{'docs':>6}{'gold':>8}{'ours_ex':>9}{'ours_fz':>9}"
          f"{'base_ex':>9}{'base_fz':>9}   baseline")
    for name, b in benches.items():
        g = gold_names(b)
        o, bs = ours_names(b), base_names(b)
        oe = score(o, g, "exact")["f1"]; of = score(o, g, "fuzzy")["f1"]
        be = score(bs, g, "exact")["f1"]; bf = score(bs, g, "fuzzy")["f1"]
        print(f"{name:<22}{len(b.docs):>6}{sum(len(x) for x in g):>8}"
              f"{oe:>9.4f}{of:>9.4f}{be:>9.4f}{bf:>9.4f}   {b.baseline_name}")
        for k, v in expect.get(name, {}).items():
            got = {"ours_exact": oe, "ours_fuzzy": of,
                   "base_exact": be, "base_fuzzy": bf}[k]
            flag = "OK " if abs(got - v) < 0.002 else "MISMATCH"
            if flag != "OK ":
                print(f"    {flag} {k}: got {got:.4f} expected {v:.3f}")
