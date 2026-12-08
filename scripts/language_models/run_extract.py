"""
Resumable, concurrent LLM extraction for SciERC / DocRED using the project's
ontology-aligned prompts, routed through any OpenAI-compatible provider (default:
gpt-oss-120b via OpenRouter). Produces `extractions_<modeltag>.json` in the exact
format the evaluation scripts consume, and (with --as-primary) also `extractions.json`.

Usage:
  python run_extract.py --dataset scierc --model openai/gpt-oss-120b --as-primary
  python run_extract.py --dataset docred --model openai/gpt-oss-120b --as-primary
  python run_extract.py --dataset scierc --model meta-llama/llama-3.1-8b-instruct
"""
import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from config import get_config
from modules.data_loader import load_dataset_split
from modules.entity_extractor import DATASET_CONFIGS
from modules.llm_client import get_llm_settings, build_client, chat_json, run_cached

MAX_CHARS = 16000  # gpt-oss has 128k context; DocRED/SciERC docs fit comfortably


def model_tag(model: str, effort: str = None) -> str:
    base = re.sub(r"[^a-zA-Z0-9._-]", "-", model.split("/")[-1])
    return f"{base}-{effort}" if effort else base


def parse_extraction(data: dict) -> dict:
    """Normalize an LLM JSON reply into {entities, relations, topics}."""
    entities = []
    for e in data.get("entities", []) or []:
        if isinstance(e, dict) and e.get("name"):
            entities.append({
                "name": str(e["name"]).strip(),
                "type": str(e.get("type", "concept")).strip(),
                "description": str(e.get("description", "")),
                "confidence": float(e.get("confidence", 0.9) or 0.9),
            })
    relations = []
    for r in data.get("relationships", data.get("relations", [])) or []:
        if isinstance(r, dict) and r.get("subject") and r.get("object"):
            relations.append({
                "subject": str(r["subject"]).strip(),
                "predicate": str(r.get("predicate", "related_to")).strip(),
                "object": str(r["object"]).strip(),
                "confidence": float(r.get("confidence", 0.9) or 0.9),
            })
    topics = [str(t) for t in (data.get("topics", []) or []) if isinstance(t, (str, int, float))]
    return {"entities": entities, "relations": relations, "topics": topics}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scierc", "docred"])
    ap.add_argument("--model", default=None, help="model id (default: env LLM_MODEL)")
    ap.add_argument("--effort", default=None, help="reasoning effort low|medium|high")
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--as-primary", action="store_true",
                    help="also write extractions.json (the file evals read by default)")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the cache tag. The cache is keyed on doc_id alone, so a "
                         "prompt change does NOT invalidate it; pass a suffix to force a genuinely "
                         "fresh run instead of silently reusing predictions from the old prompt.")
    args = ap.parse_args()

    settings = get_llm_settings(model=args.model, effort=args.effort)
    if not settings["api_key"]:
        raise SystemExit("No API key found for provider %s" % settings["provider"])
    client = build_client(settings)
    model = settings["model"]
    tag = model_tag(model, settings["effort"]) + args.tag_suffix
    print(f"Provider={settings['provider']} model={model} effort={settings['effort']}")

    config = get_config()
    results_dir = config.results_dir / args.dataset
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset_split(args.dataset, config.raw_dir, config.processed_dir)
    docs = data.test if args.max_docs is None else data.test[:args.max_docs]
    print(f"Loaded {len(docs)} {args.dataset} test docs")

    cfg = DATASET_CONFIGS[args.dataset]
    sys_prompt = cfg["system"]
    user_tmpl = cfg["user"]

    def work_fn(doc):
        text = (doc.text or "")[:MAX_CHARS]
        prompt = user_tmpl.format(text=text)
        parsed = chat_json(client, model, sys_prompt, prompt,
                           max_tokens=4096, temperature=config.temperature,
                           effort=settings["effort"])
        if "__error__" in parsed:
            return {"__error__": parsed["__error__"], "entities": [], "relations": [], "topics": []}
        return parse_extraction(parsed)

    cache_path = results_dir / f"extractions_{tag}.jsonl"
    done = run_cached(docs, key_fn=lambda d: d.doc_id, work_fn=work_fn,
                      cache_path=cache_path, max_workers=args.workers,
                      desc=f"{args.dataset}:{tag}")

    # Consolidate in doc order into the eval format
    consolidated = []
    n_err = 0
    for d in docs:
        r = done.get(d.doc_id, {"entities": [], "relations": [], "topics": []})
        if "__error__" in r and r.get("__error__"):
            n_err += 1
        consolidated.append({
            "doc_id": d.doc_id,
            "entities": r.get("entities", []),
            "relations": r.get("relations", []),
            "topics": r.get("topics", []),
        })

    out_tagged = results_dir / f"extractions_{tag}.json"
    with open(out_tagged, "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_tagged.name} ({len(consolidated)} docs, {n_err} errors)")

    if args.as_primary:
        with open(results_dir / "extractions.json", "w", encoding="utf-8") as f:
            json.dump(consolidated, f, indent=2, ensure_ascii=False)
        print("Also wrote extractions.json (primary)")

    tot_e = sum(len(d["entities"]) for d in consolidated)
    tot_r = sum(len(d["relations"]) for d in consolidated)
    print(f"Totals: {tot_e} entities, {tot_r} relations across {len(consolidated)} docs")


if __name__ == "__main__":
    main()
