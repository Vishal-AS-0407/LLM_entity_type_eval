"""
Schema-aligned vs Generic prompt ablation on SciERC.

Compares three prompt strategies on the same 100 SciERC test docs:
  1. schema_aligned  — full entity-type schema + relation types (default SemantiGraph)
  2. generic_ner     — "extract named entities, no specific types given"
  3. minimal_schema  — entity types listed but no relation types or guidance

All use GPT-4o, same temperature (0.1), same evaluation protocol.
This ablation quantifies how much of SemantiGraph's NER performance
comes from schema alignment vs general LLM capability.

Usage:
    python run_prompt_ablation.py --max-docs 50
    python run_prompt_ablation.py --max-docs 100
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from evaluation.ner_metrics import NERMetrics

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("prompt_ablation")

# ─── Prompt variants ─────────────────────────────────────────────────────────

PROMPTS = {
    "schema_aligned": {
        "system": (
            "You are an expert scientific information extraction system. "
            "Extract entities and relations from scientific text using EXACTLY "
            "these entity types:\n"
            "- task: ML/AI tasks (e.g., named entity recognition, machine translation)\n"
            "- method: algorithms, models, systems (e.g., BERT, LSTM, SVM)\n"
            "- metric: evaluation metrics (e.g., F1 score, BLEU, accuracy)\n"
            "- material: datasets, corpora, benchmarks, tools (e.g., ImageNet, Penn Treebank)\n"
            "- other scientific term: domain-specific terms not covered above\n"
            "- generic term: general terms used as references (e.g., 'model', 'approach', 'system')\n\n"
            "Return ONLY valid JSON: "
            "{\"entities\": [{\"name\": \"span\", \"type\": \"entity_type\"}], "
            "\"relations\": [{\"subject\": \"e1\", \"predicate\": \"RELATION\", \"object\": \"e2\"}]}\n"
            "Use verbatim minimal spans from the text. "
            "Use these relation types only: USED-FOR, FEATURE-OF, HYPONYM-OF, "
            "EVALUATE-FOR, PART-OF, COMPARE, CONJUNCTION."
        ),
        "user_prefix": "Extract entities and relations from this scientific text:\n\n",
    },
    "generic_ner": {
        "system": (
            "You are a named entity recognition system. "
            "Extract all named entities from the provided text. "
            "An entity is any noun phrase referring to a specific thing, concept, system, "
            "method, person, organization, location, or technical term.\n\n"
            "Return ONLY valid JSON: "
            "{\"entities\": [{\"name\": \"span\", \"type\": \"entity_type\"}]}\n"
            "Use your own judgment for entity types. "
            "Extract verbatim minimal spans."
        ),
        "user_prefix": "Extract all named entities from this text:\n\n",
    },
    "minimal_schema": {
        "system": (
            "You are a scientific named entity recognition system. "
            "Extract entities from scientific text. "
            "Use these entity types: task, method, metric, material, "
            "other scientific term, generic term.\n\n"
            "Return ONLY valid JSON: "
            "{\"entities\": [{\"name\": \"span\", \"type\": \"entity_type\"}]}\n"
            "Extract verbatim minimal spans."
        ),
        "user_prefix": "Extract scientific entities from this text:\n\n",
    },
}


def extract_with_prompt(docs, prompt_config, api_key, model="gpt-4o"):
    """Run a single prompt variant on all docs."""
    import openai
    client = openai.OpenAI(api_key=api_key)

    results = []
    from tqdm import tqdm
    for doc in tqdm(docs, desc=f"{prompt_config.get('name', 'prompt')}"):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt_config["system"]},
                    {"role": "user",
                     "content": prompt_config["user_prefix"] + doc.text},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = json.loads(resp.choices[0].message.content)
            ents = [(e["name"].strip(), e.get("type", ""))
                    for e in raw.get("entities", [])
                    if isinstance(e.get("name"), str) and e["name"].strip()]
        except Exception as ex:
            logger.warning(f"API error: {ex}")
            ents = []
        results.append(ents)
    return results


def _per_doc_ner(ner_metrics, all_pred_docs, all_gt_docs, match_mode):
    total_tp, total_fp, total_fn = 0, 0, 0
    for pred_ents, gt_ents in zip(all_pred_docs, all_gt_docs):
        r = ner_metrics.compute(pred_ents, gt_ents, match_mode=match_mode)
        total_tp += r["tp"]
        total_fp += r["fp"]
        total_fn += r["fn"]
    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": total_tp, "fp": total_fp, "fn": total_fn}


def run_prompt_ablation(max_docs: int = 50, use_cached: bool = True):
    config = get_config()
    if not config.openai_api_key:
        logger.error("OPENAI_API_KEY not set.")
        return

    results_dir = config.results_dir / "scierc"
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_path = results_dir / "prompt_ablation_cache.json"

    logger.info("=" * 60)
    logger.info("Prompt Ablation: Schema-Aligned vs Generic")
    logger.info("=" * 60)

    # Load docs + GT
    data = load_dataset_split("scierc", config.raw_dir, config.processed_dir)
    test_docs = data.test[:max_docs]
    doc_gt_entities = [[e.name for e in doc.entities_gt] for doc in test_docs]
    logger.info(f"Docs: {len(test_docs)}, GT entities: {sum(len(g) for g in doc_gt_entities)}")

    # Run extractions (or load from cache)
    if use_cached and cache_path.exists():
        logger.info("Loading cached prompt ablation results...")
        with open(cache_path) as f:
            cached = json.load(f)
    else:
        cached = {}

    all_extracted = {}
    for name, prompt_cfg in PROMPTS.items():
        if name in cached:
            logger.info(f"  Using cached: {name}")
            all_extracted[name] = [[(e[0], e[1]) for e in d] for d in cached[name]]
        else:
            logger.info(f"\nRunning prompt variant: {name}")
            prompt_cfg_with_name = {**prompt_cfg, "name": name}
            t0 = time.time()
            extracted = extract_with_prompt(test_docs, prompt_cfg_with_name,
                                            config.openai_api_key, config.openai_model)
            elapsed = time.time() - t0
            logger.info(f"  {name}: done in {elapsed:.1f}s")
            all_extracted[name] = extracted
            cached[name] = extracted

    # Save cache
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cached, f, indent=2)

    # Evaluate all variants
    ner_metrics = NERMetrics()
    results = {}

    logger.info("\n" + "=" * 65)
    logger.info("PROMPT ABLATION RESULTS — SciERC NER")
    logger.info("=" * 65)
    logger.info(f"{'Prompt Variant':<25} {'P':>6} {'R':>6} {'StrictF1':>9} {'LenF1':>7}")
    logger.info("-" * 65)

    for name, extracted in all_extracted.items():
        pred_names = [[e[0] for e in d] for d in extracted]
        strict = _per_doc_ner(ner_metrics, pred_names, doc_gt_entities, "fuzzy")
        lenient = _per_doc_ner(ner_metrics, pred_names, doc_gt_entities, "contains")
        results[name] = {"strict": strict, "lenient": lenient}
        logger.info(f"{name:<25} {strict['precision']:>6.3f} {strict['recall']:>6.3f} "
                    f"{strict['f1']:>9.3f} {lenient['f1']:>7.3f}")

    logger.info("=" * 65)

    # Delta analysis
    if "schema_aligned" in results and "generic_ner" in results:
        delta = results["schema_aligned"]["strict"]["f1"] - results["generic_ner"]["strict"]["f1"]
        logger.info(f"\nSchema-aligned vs Generic NER (strict F1): {delta:+.3f}")
        direction = "IMPROVEMENT" if delta > 0 else "REDUCTION"
        logger.info(f"Schema alignment provides {abs(delta):.3f} F1 {direction} over generic extraction")

    if "schema_aligned" in results and "minimal_schema" in results:
        delta2 = results["schema_aligned"]["strict"]["f1"] - results["minimal_schema"]["strict"]["f1"]
        logger.info(f"Schema-aligned vs Minimal-schema (strict F1): {delta2:+.3f}")

    # Save results
    out = {
        "dataset": "scierc", "n_docs": len(test_docs),
        "results": results,
    }
    out_path = results_dir / "prompt_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info(f"\nResults saved → {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prompt Ablation Study")
    parser.add_argument("--max-docs", type=int, default=50)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    run_prompt_ablation(max_docs=args.max_docs, use_cached=not args.no_cache)
