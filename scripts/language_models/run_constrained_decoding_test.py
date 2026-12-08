"""
GATING EXPERIMENT: does grammar-constrained decoding retire the schema-conformance claim?

The paper's central result is that putting the type vocabulary in the prompt raises
type-aware F1 from 0.116 (generic prompt) to ~0.44, because an unconstrained model
invents ~118 ad-hoc type labels. A reviewer objection is that constrained decoding
(JSON Schema with an enum on the type field) makes non-conforming labels impossible by
construction, so the finding measures the cost of not using standard tooling.

This script tests that objection head on. It runs the GENERIC prompt (which never
mentions the six SciERC types) but constrains the `type` field to the six-value enum
via response_format={"type":"json_schema", ...}. Outcomes:

  * type-aware F1 jumps to the ontology-aligned level  -> the prompt-side claim is
    largely retired; the schema is what matters, not where it is supplied.
  * type-aware F1 stays near 0.116                     -> constraining the surface form
    does not make the model choose the right type; the claim survives.

Either result is publishable; we need to know which is true before submitting.

Usage: python run_constrained_decoding_test.py --max-docs 100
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

from rapidfuzz import fuzz

from config import get_config
from modules.data_loader import load_dataset_split
from modules.llm_client import get_llm_settings, build_client, run_cached, repair_json
from run_prompt_ablation import PROMPTS
from run_per_type_eval import canon_type

SCIERC_TYPES = ["task", "method", "metric", "material",
                "other scientific term", "generic term"]

ENTITY_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string", "enum": SCIERC_TYPES},
                },
                "required": ["name", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}


def constrained_call(client, model, system, user, effort, timeout=90.0, retries=3):
    """Chat completion with a JSON Schema constraint on the type field."""
    last = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0.1,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=4096, timeout=timeout,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "entities", "strict": True,
                                    "schema": ENTITY_SCHEMA},
                },
                extra_body={"reasoning": {"effort": effort}} if "gpt-oss" in model else None,
            )
            parsed = repair_json(resp.choices[0].message.content)
            if parsed is not None:
                return parsed
            last = "unparseable"
        except Exception as e:  # noqa: BLE001
            last = str(e)[:200]
    return {"__error__": last or "unknown"}


def typed_score(pred_pairs, gt_pairs, thresh=80, type_aware=True):
    used, tp = set(), 0
    for pname, ptype in pred_pairs:
        best, bi = 0, -1
        pc = canon_type(ptype)
        for i, (gname, gtype) in enumerate(gt_pairs):
            if i in used:
                continue
            if type_aware and pc != canon_type(gtype):
                continue
            s = fuzz.ratio(pname.lower().strip(), gname.lower().strip())
            if s > best:
                best, bi = s, i
        if best >= thresh and bi >= 0:
            used.add(bi); tp += 1
    fp = len(pred_pairs) - tp
    fn = len(gt_pairs) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", default="generic_ner",
                    choices=["generic_ner", "minimal_schema", "schema_aligned"],
                    help="which prompt to pair with the enum constraint")
    args = ap.parse_args()

    s = get_llm_settings(model=args.model)
    client = build_client(s)
    model, effort = s["model"], s["effort"]
    print(f"model={model} effort={effort}  prompt={args.prompt} + enum-constrained type field")

    c = get_config()
    rd = c.results_dir / "scierc"
    d = load_dataset_split("scierc", c.raw_dir, c.processed_dir)
    docs = d.test[:args.max_docs]
    gt_pairs = [(e.name, e.type) for doc in docs for e in doc.entities_gt]

    generic = PROMPTS[args.prompt]
    indexed = list(enumerate(docs))

    def work(item):
        i, doc = item
        r = constrained_call(client, model, generic["system"],
                             generic["user_prefix"] + doc.text, effort)
        if "__error__" in r:
            return {"entities": [], "__error__": r["__error__"]}
        ents = [[str(e.get("name", "")).strip(), str(e.get("type", "")).strip()]
                for e in r.get("entities", []) or []
                if isinstance(e, dict) and str(e.get("name", "")).strip()]
        return {"entities": ents}

    done = run_cached(indexed, key_fn=lambda it: f"constrained-{args.prompt}:{it[0]}", work_fn=work,
                      cache_path=rd / f"constrained_{args.prompt}.jsonl",
                      max_workers=args.workers, desc="constrained-generic")

    pairs, labels, nerr = [], set(), 0
    for i, _ in indexed:
        r = done.get(f"constrained-{args.prompt}:{i}", {"entities": []})
        if r.get("__error__"):
            nerr += 1
        for n, t in r.get("entities", []):
            pairs.append((n, t)); labels.add(canon_type(t))

    name_only = typed_score(pairs, gt_pairs, type_aware=False)
    typed = typed_score(pairs, gt_pairs, type_aware=True)

    print(f"\nerrors={nerr}  predictions={len(pairs)}  distinct canonical types={len(labels)}")
    print(f"  {sorted(labels)}")
    print(f"\nGENERIC PROMPT + ENUM CONSTRAINT:")
    print(f"  name-only  F1 = {name_only['f1']:.4f}")
    print(f"  type-aware F1 = {typed['f1']:.4f}")
    print(f"\nReference (from prompt ablation, unconstrained):")
    print(f"  generic prompt          name-only 0.626   type-aware 0.116  (118 labels)")
    print(f"  ontology-aligned prompt name-only 0.632   type-aware 0.438  (7 labels)")
    print(f"\nINTERPRETATION: if type-aware is now near 0.44, the prompt-side claim is")
    print(f"largely retired. If it stays near 0.12, constraining the label surface does")
    print(f"not make the model pick the right type, and the claim survives.")

    json.dump({"model": model, "n_docs": len(docs), "n_errors": nerr,
               "n_distinct_types": len(labels), "types": sorted(labels),
               "name_only": name_only, "type_aware": typed},
              open(rd / f"constrained_decoding_{args.prompt}.json", "w", encoding="utf-8"), indent=2)
    print("Saved -> constrained_decoding_test.json")


if __name__ == "__main__":
    main()
