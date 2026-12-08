"""
Replicate the detection-versus-conformance ablation on a second dataset.

The headline claim of this paper is that supplying the type vocabulary leaves entity
detection essentially unchanged while determining schema conformance. Until now that
claim rested entirely on SciERC: one corpus, one schema, 100 documents, and a null
result. A separation demonstrated on a single dataset is a property of that dataset until
shown otherwise, and this is the gap a careful reviewer would attack first.

DocRED is the natural second test. Its schema is the canonical PER/ORG/LOC/TIME/NUM/MISC
inventory rather than SciERC's unusual scientific types, its documents are Wikipedia prose
rather than abstracts, and it is the benchmark where the trained baselines are strongest.
If the separation is real it should reproduce there; if it is an artifact of SciERC's
unfamiliar vocabulary it should not.

Two conditions suffice to test it: the aligned prompt naming the six DocRED types, and a
generic prompt that asks for named entities without naming any type. We measure name-only
F1 (detection) and type-aware F1 (conformance) for each.

Resumable: each condition caches per document and is skipped when complete. Budget is
checked before starting, since DocRED documents are long and cost roughly 0.0017 USD each.

Usage:
  python run_docred_prompt_ablation.py --max-docs 250
  python run_docred_prompt_ablation.py --max-docs 250 --score-only
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
load_dotenv()

from config import get_config
from modules.data_loader import load_dataset_split
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached
from run_prompt_ablation_typed import score_per_doc
import run_prompt_ablation_typed as _pat
from run_per_type_eval import get_canon

# Defect F1: the imported `canon_type` was SciERC-only, so DocRED predictions spelled
# `location` / `person` / `organization` / `date` / `quantity` could never match gold
# LOC / PER / ORG / TIME / NUM and were scored zero for spelling alone. The corrected,
# DocRED-aware map is opt-in via TYPE_CANON_TIER so the previously published numbers
# still reproduce with no environment set (tier 0 == the shipped behaviour).
canon_type = get_canon("docred")
_pat.canon_type = canon_type   # _match_block resolves canon_type from that module

DOCRED_TYPES = "PER, ORG, LOC, TIME, NUM, MISC"

ALIGNED_SYSTEM = (
    "You are a precise annotator following the DocRED annotation schema. "
    "Extract entities from Wikipedia-style text using EXACTLY these entity types:\n"
    "- PER: individually named persons\n"
    "- ORG: organizations, companies, institutions, teams, agencies\n"
    "- LOC: locations, countries, cities, regions, geographic and political places\n"
    "- TIME: dates, years, periods, temporal expressions\n"
    "- NUM: numeric quantities, counts, measurements, ordinals\n"
    "- MISC: named entities fitting none of the above\n\n"
    'Return ONLY valid JSON: {"entities": [{"name": "span", "type": "entity_type"}]}\n'
    "Copy spans verbatim from the text. Use the SHORTEST clear span."
)
ALIGNED_USER = "Extract entities from this text:\n\n"

GENERIC_SYSTEM = (
    "You are a named entity recognition system. "
    "Extract all named entities from the provided text. "
    "An entity is any noun phrase referring to a specific thing, person, organization, "
    "location, time, quantity, or concept.\n\n"
    'Return ONLY valid JSON: {"entities": [{"name": "span", "type": "entity_type"}]}\n'
    "Use your own judgment for entity types. Copy spans verbatim from the text."
)
GENERIC_USER = "Extract all named entities from this text:\n\n"

CONDITIONS = {
    "schema_aligned": (ALIGNED_SYSTEM, ALIGNED_USER),
    "generic_ner": (GENERIC_SYSTEM, GENERIC_USER),
}
MAX_CHARS = 6000
COST_PER_DOC = 0.0017


def parse_entities(parsed):
    out = []
    for e in (parsed.get("entities") or []):
        if isinstance(e, dict):
            n, t = e.get("name"), e.get("type")
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            n, t = e[0], e[1]
        else:
            continue
        if n:
            out.append([str(n), str(t or "")])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=250)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    c = get_config()
    rd = c.results_dir / "docred"
    d = load_dataset_split("docred", c.raw_dir, c.processed_dir)
    docs = d.test[:args.max_docs]
    gt_by_doc = [[(e.name, e.type) for e in doc.entities_gt] for doc in docs]
    print(f"DocRED prompt ablation: {len(docs)} documents, "
          f"{sum(len(g) for g in gt_by_doc)} gold entities")

    if not args.score_only:
        est = len(docs) * len(CONDITIONS) * COST_PER_DOC
        print(f"estimated cost if nothing is cached: ${est:.2f}")
        settings = get_llm_settings()
        if not settings["api_key"]:
            raise SystemExit("no API key")
        client = build_client(settings)
        model = settings["model"]
        for cond, (sysmsg, userpfx) in CONDITIONS.items():
            cache = rd / f"prompt_abl_{cond}_docred.jsonl"

            def work_fn(doc, _s=sysmsg, _u=userpfx):
                text = (doc.text or "")[:MAX_CHARS]
                parsed = chat_json(client, model, _s, _u + text,
                                   max_tokens=4096, temperature=c.temperature,
                                   effort=settings["effort"])
                if "__error__" in parsed:
                    return {"__error__": parsed["__error__"], "entities": []}
                return {"entities": parse_entities(parsed)}

            print(f"\n--- condition: {cond} ---", flush=True)
            run_cached(docs, key_fn=lambda x: x.doc_id, work_fn=work_fn,
                       cache_path=cache, max_workers=args.workers, desc=f"docred:{cond}")

    out = {"n_docs": len(docs), "conditions": {}}
    print(f"\n{'condition':<18}{'labels':>8}{'name-only':>11}{'type-aware':>12}{'fail':>6}")
    print("-" * 55)
    for cond in CONDITIONS:
        cache = rd / f"prompt_abl_{cond}_docred.jsonl"
        if not cache.exists():
            print(f"{cond:<18} (no cache)")
            continue
        by_idx, fails = {}, 0
        for line in open(cache, encoding="utf-8"):
            rec = json.loads(line)
            res = rec["result"]
            if res.get("__error__"):
                fails += 1
                by_idx[rec["key"]] = None
            else:
                by_idx[rec["key"]] = res.get("entities", [])
        pred, labels, keep = [], set(), []
        for i, doc in enumerate(docs):
            v = by_idx.get(doc.doc_id)
            if v is None:
                continue
            keep.append(i)
            pairs = [(str(a), str(b)) for a, b in v]
            pred.append(pairs)
            for _, t in pairs:
                labels.add(canon_type(t))
        gt = [gt_by_doc[i] for i in keep]
        name_only = score_per_doc(pred, gt, type_aware=False)
        typed = score_per_doc(pred, gt, type_aware=True)
        out["conditions"][cond] = {"n_distinct_type_labels": len(labels),
                                   "n_scored": len(keep), "n_failed": fails,
                                   "name_only": name_only, "type_aware": typed}
        print(f"{cond:<18}{len(labels):>8}{name_only['f1']:>11.3f}"
              f"{typed['f1']:>12.3f}{fails:>6}")

    cs = out["conditions"]
    if "schema_aligned" in cs and "generic_ner" in cs:
        dn = cs["schema_aligned"]["name_only"]["f1"] - cs["generic_ner"]["name_only"]["f1"]
        dt = cs["schema_aligned"]["type_aware"]["f1"] - cs["generic_ner"]["type_aware"]["f1"]
        out["deltas"] = {"name_only": dn, "type_aware": dt}
        print(f"\naligned minus generic:  detection {dn:+.3f}   conformance {dt:+.3f}")
        print("SciERC for comparison:  detection -0.001   conformance +0.313")

    p = rd / "prompt_ablation_docred.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {p.name}")


if __name__ == "__main__":
    main()
