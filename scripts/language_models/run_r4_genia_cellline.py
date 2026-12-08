"""
R4 -- GENIA cell_line guidance.

The GENIA deficit against GLiNER localises almost entirely to one gold type: our
recall on `cell_line` is 0.338 against GLiNER's 0.720 over 500 gold mentions, while we
are level or ahead on protein, cell_type, DNA and RNA. The hypothesis under test is that
this is an unexplained JNLPBA annotation convention rather than a capability gap: the
corpus separates established laboratory cell lines from naturally occurring cell types,
and the shipped prompt never explains where that boundary falls beyond one parenthetical
each.

This script is `run_genia_gptoss.py` with EXACTLY ONE change: three sentences added to
SYSTEM_PROMPT that state the cell_line / cell_type convention and give a decision rule.
Same model, same reasoning effort, same temperature, same max_tokens, same user
template, same 3,856 test sentences, same matcher. Everything is written to a new cache
tag so the shipped run is untouched.

Scoring covers, for the shipped prompt and the guided prompt and for GLiNER-large@0.4,
all under a single consistent matcher:
  * micro exact / fuzzy / lenient F1 (name-only, the paper's protocol)
  * recall per gold type for all five JNLPBA types

Outputs (nothing is overwritten):
  cache : data/results/genia/v7_llm_cache_cellline_<tag>.jsonl
  scores: data/results/genia/v7_r4_genia_cellline_<tag>.json

Usage:
  python run_r4_genia_cellline.py --model openai/gpt-oss-120b --effort medium --workers 6
  python run_r4_genia_cellline.py --score-only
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

from dotenv import load_dotenv

load_dotenv()

from config import get_config
from evaluation.ner_metrics import NERMetrics
from run_genia_eval import load_genia_docs
from run_genia_gptoss import SYSTEM_PROMPT as SHIPPED_SYSTEM_PROMPT, micro
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached

# ── the single manipulated variable ──────────────────────────────────────────
#
# The shipped prompt, verbatim, with three sentences inserted immediately after the
# cell_line / cell_type bullets. Nothing else in the prompt, the user message, or the
# decoding parameters differs from run_genia_gptoss.py.
CELL_LINE_GUIDANCE = (
    "The cell_line / cell_type boundary is an annotation convention, not a biological "
    "one: cell_line covers immortalised or otherwise propagated cultured cell "
    "populations, usually named by a laboratory designation (HeLa, Jurkat, U937, THP-1, "
    "K562, NIH 3T3) or described as a clone, transfectant, hybridoma or transformed "
    "line, whereas cell_type covers cells named by their natural biological identity "
    "(T lymphocytes, monocytes, B cells, neutrophils, erythroid progenitors) even when "
    "those cells are being studied in culture. Decide by asking whether the span names "
    "a specific propagated laboratory line, which is cell_line, or a class of cells "
    "defined by lineage, differentiation state or function, which is cell_type. When a "
    "phrase combines both, such as \"HL-60 cells\" or \"Jurkat T cells\", annotate the "
    "whole phrase as cell_line.\n"
)

_ANCHOR = ("- cell_type: naturally occurring cell types "
           "(e.g., T cell, macrophage, fibroblast)\n")
assert _ANCHOR in SHIPPED_SYSTEM_PROMPT, "anchor not found in shipped SYSTEM_PROMPT"
SYSTEM_PROMPT = SHIPPED_SYSTEM_PROMPT.replace(_ANCHOR, _ANCHOR + CELL_LINE_GUIDANCE, 1)

GENIA_TYPES = ["protein", "cell_type", "DNA", "cell_line", "RNA"]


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


def load_cache_entities(cache_path: Path, key_of=lambda rec: rec["key"]):
    out = {}
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            res = rec.get("result", {})
            out[key_of(rec)] = [(e[0], e[1] if len(e) > 1 else "")
                                for e in res.get("entities", []) or []]
    return out


# ── scoring (name-only, identical semantics to evaluation/ner_metrics.py) ─────

def _norm(s):
    return str(s).lower().strip()


def recall_by_gold_type(preds, gold_typed, threshold=80):
    """Per-gold-type recall under the paper's fuzzy matcher, matched on names only.

    Same construction as analysis_margin_structure.recall_by_gold_type: a gold mention
    counts as recovered if any predicted span aligns to it, regardless of the type the
    system assigned. This measures detection of that class of mention, not label
    conformance.
    """
    from fuzzywuzzy import fuzz
    hit, tot = Counter(), Counter()
    for p, g in zip(preds, gold_typed):
        P = [_norm(x) for x in p]
        G = [_norm(n) for n, _ in g]
        used = set()
        for pi in P:
            best, bj = 0, -1
            for j, gj in enumerate(G):
                if j in used:
                    continue
                s = fuzz.ratio(pi, gj)
                if s > best:
                    best, bj = s, j
            if best >= threshold and bj >= 0:
                used.add(bj)
        for j, (_, t) in enumerate(g):
            tot[t] += 1
            if j in used:
                hit[t] += 1
    return {t: {"gold": tot[t], "recall": hit[t] / tot[t] if tot[t] else 0.0}
            for t in sorted(tot)}


def type_conformance(pred_typed, gold_typed, threshold=80):
    """Fraction of aligned gold mentions whose predicted type equals the gold type."""
    from fuzzywuzzy import fuzz

    def canon(t):
        return str(t).lower().strip().replace(" ", "_").replace("-", "_")

    right = Counter(); aligned = Counter()
    confusion = Counter()
    for p, g in zip(pred_typed, gold_typed):
        P = [(_norm(n), canon(t)) for n, t in p]
        G = [(_norm(n), t) for n, t in g]
        used = set()
        for pn, pt in P:
            best, bj = 0, -1
            for j, (gn, _) in enumerate(G):
                if j in used:
                    continue
                s = fuzz.ratio(pn, gn)
                if s > best:
                    best, bj = s, j
            if best >= threshold and bj >= 0:
                used.add(bj)
                gt = canon(G[bj][1])
                aligned[gt] += 1
                confusion[(gt, pt)] += 1
                if pt == gt:
                    right[gt] += 1
    return ({t: {"aligned": aligned[t], "correct_type": right[t],
                 "conformance": right[t] / aligned[t] if aligned[t] else 0.0}
             for t in sorted(aligned)},
            {f"{a}->{b}": c for (a, b), c in sorted(confusion.items(), key=lambda x: -x[1])})


def score_block(nm, preds, gold_typed):
    gts = [[n for n, _ in g] for g in gold_typed]
    return {
        "exact": micro(nm, preds, gts, "exact"),
        "fuzzy": micro(nm, preds, gts, "fuzzy"),
        "lenient": micro(nm, preds, gts, "contains"),
        "recall_by_gold_type": recall_by_gold_type(preds, gold_typed),
        "n_pred": sum(len(p) for p in preds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-docs", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--gliner-threshold", default="0.4")
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    model = settings["model"]
    tag = model_tag(model, settings["effort"])

    config = get_config()
    results_dir = config.results_dir / "genia"
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_path = results_dir / f"v7_llm_cache_cellline_{tag}.jsonl"
    shipped_cache = results_dir / f"llm_cache_{tag}.jsonl"
    assert cache_path != shipped_cache, "would overwrite the shipped cache"

    docs = load_genia_docs(args.max_docs)
    gold_typed = [d["entities"] for d in docs]
    print(f"docs={len(docs)}  gold mentions={sum(len(g) for g in gold_typed)}")

    elapsed = 0.0
    if not args.score_only:
        print(f"Provider={settings['provider']} model={model} effort={settings['effort']}")
        purge_errors(cache_path)
        client = build_client(settings)
        indexed = list(enumerate(docs))

        def work_fn(item):
            idx, doc = item
            parsed = chat_json(client, model, SYSTEM_PROMPT,
                               f"Extract biomedical entities from:\n\n{doc['text']}",
                               max_tokens=2048, temperature=0.1, effort=settings["effort"])
            if "__error__" in parsed:
                return {"entities": [], "__error__": parsed["__error__"]}
            ents = [[str(e["name"]).strip(), str(e.get("type", "")).strip()]
                    for e in parsed.get("entities", []) or []
                    if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()]
            return {"entities": ents}

        t0 = time.time()
        run_cached(indexed, key_fn=lambda it: str(it[0]), work_fn=work_fn,
                   cache_path=cache_path, max_workers=args.workers,
                   desc=f"r4-cellline:{tag}")
        elapsed = time.time() - t0
        purge_errors(cache_path)

    # ── trap (2): never score a cached subset while reporting a full run ──────
    after_map = load_cache_entities(cache_path, key_of=lambda r: int(r["key"]))
    assert len(after_map) == len(docs), (
        f"cache has {len(after_map)} completed items but the run covers {len(docs)} "
        f"documents -- refusing to score a subset. Re-run to completion.")
    # The reference caches are fixed shipped artefacts; they must COVER the scored set
    # (a smoke test on the first k documents is allowed to read the first k of them).
    before_map = load_cache_entities(shipped_cache, key_of=lambda r: int(r["key"]))
    assert len(before_map) >= len(docs), (
        f"shipped cache has {len(before_map)} items, needs at least {len(docs)}")

    after_typed = [after_map[i] for i in range(len(docs))]
    before_typed = [before_map[i] for i in range(len(docs))]
    after = [[n for n, _ in d] for d in after_typed]
    before = [[n for n, _ in d] for d in before_typed]

    gl_path = results_dir / f"preds_gliner_genia_th{args.gliner_threshold}.json"
    gliner = json.load(open(gl_path, encoding="utf-8"))
    assert len(gliner) >= len(docs), f"gliner preds {len(gliner)} < {len(docs)}"
    gliner = [list(p) for p in gliner[:len(docs)]]

    nm = NERMetrics()
    out = {
        "experiment": "R4_genia_cell_line_guidance",
        "dataset": "genia_jnlpba", "n_sentences": len(docs),
        "n_gt_entities": sum(len(g) for g in gold_typed),
        "model": model, "effort": settings["effort"],
        "gliner_threshold": args.gliner_threshold,
        "inference_seconds": elapsed,
        "system_prompt_before": SHIPPED_SYSTEM_PROMPT,
        "system_prompt_after": SYSTEM_PROMPT,
        "systems": {
            "before_shipped_prompt": score_block(nm, before, gold_typed),
            "after_cellline_guidance": score_block(nm, after, gold_typed),
            "gliner_large_v2.1": score_block(nm, gliner, gold_typed),
        },
    }
    conf_b, cm_b = type_conformance(before_typed, gold_typed)
    conf_a, cm_a = type_conformance(after_typed, gold_typed)
    out["systems"]["before_shipped_prompt"]["type_conformance"] = conf_b
    out["systems"]["before_shipped_prompt"]["type_confusion"] = cm_b
    out["systems"]["after_cellline_guidance"]["type_conformance"] = conf_a
    out["systems"]["after_cellline_guidance"]["type_confusion"] = cm_a

    B = out["systems"]["before_shipped_prompt"]
    A = out["systems"]["after_cellline_guidance"]
    G = out["systems"]["gliner_large_v2.1"]
    out["deltas"] = {
        m: {"before": B[m]["f1"], "after": A[m]["f1"], "gliner": G[m]["f1"],
            "after_minus_before": A[m]["f1"] - B[m]["f1"],
            "deficit_before": B[m]["f1"] - G[m]["f1"],
            "deficit_after": A[m]["f1"] - G[m]["f1"]}
        for m in ("exact", "fuzzy", "lenient")
    }

    print("\n=== R4: aggregate (name-only micro, consistent matcher) ===")
    print(f"{'protocol':<10}{'before':>9}{'after':>9}{'delta':>9}{'GLiNER':>9}"
          f"{'defic.B':>10}{'defic.A':>10}")
    for m in ("exact", "fuzzy", "lenient"):
        d = out["deltas"][m]
        print(f"{m:<10}{d['before']:>9.4f}{d['after']:>9.4f}"
              f"{d['after_minus_before']:>+9.4f}{d['gliner']:>9.4f}"
              f"{d['deficit_before']:>+10.4f}{d['deficit_after']:>+10.4f}")

    print("\n=== R4: recall by gold type (fuzzy, name-only) ===")
    print(f"{'type':<12}{'gold':>7}{'before':>9}{'after':>9}{'delta':>9}{'GLiNER':>9}")
    rb = B["recall_by_gold_type"]; ra = A["recall_by_gold_type"]; rg = G["recall_by_gold_type"]
    for t in GENIA_TYPES:
        if t not in rb:
            continue
        print(f"{t:<12}{rb[t]['gold']:>7}{rb[t]['recall']:>9.4f}{ra[t]['recall']:>9.4f}"
              f"{ra[t]['recall'] - rb[t]['recall']:>+9.4f}{rg[t]['recall']:>9.4f}")

    print("\n=== R4: type conformance on aligned gold mentions ===")
    print(f"{'type':<12}{'before':>10}{'after':>10}")
    for t in sorted(set(conf_b) | set(conf_a)):
        print(f"{t:<12}{conf_b.get(t, {}).get('conformance', 0.0):>10.4f}"
              f"{conf_a.get(t, {}).get('conformance', 0.0):>10.4f}")

    print(f"\npredicted spans: before={B['n_pred']}  after={A['n_pred']}  "
          f"gliner={G['n_pred']}")

    out_path = results_dir / f"v7_r4_genia_cellline_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
