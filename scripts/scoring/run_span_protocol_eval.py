"""
Score every system a second way: entity-level span F1 over token offsets.

Every number elsewhere in this paper compares entity *strings*. That protocol is the
generative model's native output format, and it structurally discards what a span tagger
is good at, namely getting boundaries and mention positions right. A paper that calls
itself protocol-fair should demonstrate that its ordering survives a protocol from the
other family, not only that it survives a threshold sweep inside its own.

This aligns each predicted string back to token spans in the source document and scores
standard entity-level span F1, where a prediction counts only if its (start, end) token
boundary matches a gold boundary exactly. Two variants are reported because the choice is
not neutral:

  first-occurrence: each predicted string claims only its first match in the document,
      and gold is likewise reduced to first occurrences. This mirrors the deduplicated
      string protocol used elsewhere in the paper.
  all-occurrence: each predicted string claims every match, scored against all gold
      mentions. This is the conventional span protocol and removes the recall ceiling
      that a set-of-strings output otherwise faces.

Every system's cached predictions are strings, so all systems pass through the identical
alignment procedure. That is deliberate: giving span taggers their native offsets while
aligning ours would introduce exactly the asymmetry this script exists to rule out.

CPU only, no API calls. Usage: python run_span_protocol_eval.py
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config

RAW_TEST = Path("data/raw/scierc/processed_data/json/test.json")

SYSTEMS = {
    "SemantiGraph (gpt-oss-120b)": ("extractions", "extractions.json"),
    "GLiNER-large v2.1": ("preds", "preds_gliner_scierc.json"),
    "spaCy en_core_web_lg": ("preds", "preds_spacy_en_core_web_lg_scierc.json"),
}


def load_gold():
    """doc_key -> (flat_tokens, [(start, end, type), ...])"""
    out = {}
    with open(RAW_TEST, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            toks = []
            for s in d["sentences"]:
                toks.extend(s)
            spans = []
            for sent in d["ner"]:
                for start, end, etype in sent:
                    spans.append((start, end, etype))
            out[d["doc_key"]] = (toks, spans)
    return out


def align(pred_str, toks_lower):
    """All token spans where pred_str occurs, as (start, end) inclusive."""
    p = [t for t in str(pred_str).lower().split() if t]
    n = len(p)
    if n == 0:
        return []
    hits = []
    for i in range(len(toks_lower) - n + 1):
        if toks_lower[i:i + n] == p:
            hits.append((i, i + n - 1))
    return hits


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def score(system_preds, gold, mode):
    """mode: 'first' or 'all'."""
    TP = FP = FN = 0
    unalignable = 0
    for doc_key, (toks, spans) in gold.items():
        toks_lower = [t.lower() for t in toks]
        gold_spans = [(s, e) for s, e, _ in spans]
        if mode == "first":
            seen, g = set(), []
            for s, e in gold_spans:
                surface = " ".join(toks_lower[s:e + 1])
                if surface not in seen:
                    seen.add(surface); g.append((s, e))
            gold_set = set(g)
        else:
            gold_set = set(gold_spans)

        pred_set = set()
        for name in system_preds.get(doc_key, []):
            hits = align(name, toks_lower)
            if not hits:
                unalignable += 1
                continue
            if mode == "first":
                pred_set.add(hits[0])
            else:
                pred_set.update(hits)

        TP += len(pred_set & gold_set)
        FP += len(pred_set - gold_set)
        FN += len(gold_set - pred_set)
    res = prf(TP, FP, FN)
    res["unalignable_predictions"] = unalignable
    return res


def main():
    c = get_config()
    rd = c.results_dir / "scierc"
    if not RAW_TEST.exists():
        raise SystemExit(f"missing {RAW_TEST}")
    gold = load_gold()
    doc_order = list(gold.keys())
    print(f"SciERC test: {len(gold)} documents, "
          f"{sum(len(s) for _, s in gold.values())} gold mentions "
          f"({sum(len({' '.join(t[a:b+1]).lower() for a,b,_ in s}) for t, s in gold.values())} distinct surfaces)\n")

    loaded = {}
    for name, (kind, fname) in SYSTEMS.items():
        p = rd / fname
        if not p.exists():
            print(f"  [{name}] missing {fname}, skipped")
            continue
        raw = json.load(open(p, encoding="utf-8"))
        if kind == "extractions":
            loaded[name] = {e["doc_id"]: [en["name"] for en in e["entities"]] for e in raw}
        else:
            # baseline caches are lists aligned to dataset order
            loaded[name] = {doc_order[i]: raw[i] for i in range(min(len(raw), len(doc_order)))}

    out = {"n_docs": len(gold), "systems": {}}
    for mode, label in [("first", "FIRST-OCCURRENCE (mirrors the deduplicated string protocol)"),
                        ("all", "ALL-OCCURRENCE (conventional span protocol)")]:
        print(label)
        print(f"  {'system':<30}{'P':>9}{'R':>9}{'span F1':>10}{'unalign':>9}")
        for name, preds in loaded.items():
            r = score(preds, gold, mode)
            out["systems"].setdefault(name, {})[mode] = r
            print(f"  {name:<30}{r['precision']:>9.4f}{r['recall']:>9.4f}"
                  f"{r['f1']:>10.4f}{r['unalignable_predictions']:>9}")
        print()

    p = rd / "span_protocol_eval.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {p.name}")


if __name__ == "__main__":
    main()
