"""
GLiNER baseline evaluation on SciERC and DocRED.
Runs GLiNER zero-shot NER on the same 100 test docs used by SemantiGraph,
evaluates with the same per-document micro-average NER metrics, and
reports side-by-side comparison.

Usage:
    python run_gliner_eval.py --dataset scierc
    python run_gliner_eval.py --dataset docred
    python run_gliner_eval.py --dataset both
"""

import sys as _sys, pathlib as _pl  # every scripts/ subfolder on the import path (run from the repository root)
_sys.path[:0] = [str(_d) for _d in sorted(_pl.Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir()]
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
from baselines.gliner_baseline import GLiNERBaseline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("gliner_eval")


# Reference numbers from run_evaluation.py (corrected 2026-03-29)
SEMANTIGRAPH_REFERENCE = {
    "scierc": {
        "strict_f1": 0.619,
        "lenient_f1": 0.739,
        "precision": None,   # fill from last eval run if available
        "recall": None,
    },
    "docred": {
        "strict_f1": 0.611,
        "lenient_f1": 0.680,
        "precision": None,
        "recall": None,
    },
}


def _per_doc_ner(ner_metrics, all_pred_docs, all_gt_docs, match_mode):
    """Micro-average NER: sum TP/FP/FN across documents, then compute P/R/F1."""
    total_tp, total_fp, total_fn = 0, 0, 0
    for pred_ents, gt_ents in zip(all_pred_docs, all_gt_docs):
        r = ner_metrics.compute(pred_ents, gt_ents, match_mode=match_mode)
        total_tp += r["tp"]
        total_fp += r["fp"]
        total_fn += r["fn"]
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": total_tp, "fp": total_fp, "fn": total_fn}


def evaluate_gliner(dataset: str, max_docs: int = 100,
                    use_small: bool = False, threshold: float = 0.4):
    """Run GLiNER on dataset and evaluate NER performance."""
    config = get_config()
    results_dir = config.results_dir / dataset
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"{'='*60}")
    logger.info(f"GLiNER Evaluation: {dataset.upper()}")
    logger.info(f"{'='*60}")

    # Load dataset
    logger.info(f"Loading dataset: {dataset} (max {max_docs} docs)")
    data = load_dataset_split(dataset, config.raw_dir, config.processed_dir)
    test_docs = data.test[:max_docs]
    logger.info(f"Loaded {len(test_docs)} test documents")

    # Collect ground truth
    doc_gt_entities = []
    for doc in test_docs:
        doc_gt_entities.append([e.name for e in doc.entities_gt])

    total_gt = sum(len(g) for g in doc_gt_entities)
    logger.info(f"Ground truth: {total_gt} entities across {len(test_docs)} docs")

    # Initialize GLiNER
    gliner = GLiNERBaseline(dataset=dataset, use_small=use_small, threshold=threshold)
    model_label = "GLiNER-small" if use_small else "GLiNER-large"
    logger.info(f"Model: {gliner.model_id}")
    logger.info(f"Entity types: {gliner.entity_types}")
    logger.info(f"Threshold: {threshold}")

    # Run inference
    gliner_doc_entities = []
    gliner_doc_raw = []   # keep full (name, type) tuples for analysis
    t0 = time.time()
    from tqdm import tqdm
    for doc in tqdm(test_docs, desc=f"GLiNER ({dataset})"):
        ents = gliner.extract_entities(doc.text)
        gliner_doc_entities.append([name for name, _ in ents])
        gliner_doc_raw.append(ents)
    elapsed = time.time() - t0
    logger.info(f"Inference complete in {elapsed:.1f}s "
                f"({elapsed/len(test_docs):.2f}s/doc)")

    total_pred = sum(len(d) for d in gliner_doc_entities)
    logger.info(f"GLiNER extracted: {total_pred} unique entities")

    # Evaluate
    ner_metrics = NERMetrics()
    strict = _per_doc_ner(ner_metrics, gliner_doc_entities, doc_gt_entities, "fuzzy")
    lenient = _per_doc_ner(ner_metrics, gliner_doc_entities, doc_gt_entities, "contains")

    logger.info(f"\n{'-'*50}")
    logger.info(f"  {model_label} NER (strict fuzzy):  "
                f"P={strict['precision']:.3f}  R={strict['recall']:.3f}  F1={strict['f1']:.3f}")
    logger.info(f"  {model_label} NER (lenient):        "
                f"P={lenient['precision']:.3f}  R={lenient['recall']:.3f}  F1={lenient['f1']:.3f}")

    # Compare with SemantiGraph reference
    ref = SEMANTIGRAPH_REFERENCE.get(dataset, {})
    if ref:
        sg_strict = ref.get("strict_f1", "N/A")
        sg_lenient = ref.get("lenient_f1", "N/A")
        logger.info(f"\n  COMPARISON — {dataset.upper()}")
        logger.info(f"  {'Method':<20} {'Strict F1':>10} {'Lenient F1':>11}")
        logger.info(f"  {'-'*42}")
        logger.info(f"  {'SemantiGraph':<20} {sg_strict:>10.3f} {sg_lenient:>11.3f}")
        logger.info(f"  {model_label:<20} {strict['f1']:>10.3f} {lenient['f1']:>11.3f}")

        delta_strict = strict["f1"] - sg_strict
        delta_lenient = lenient["f1"] - sg_lenient
        direction = "BETTER" if delta_strict > 0 else "LOWER"
        logger.info(f"\n  Delta (GLiNER - SemantiGraph): "
                    f"strict={delta_strict:+.3f} ({direction}), "
                    f"lenient={delta_lenient:+.3f}")

    # Save results
    output = {
        "dataset": dataset,
        "model": gliner.model_id,
        "threshold": threshold,
        "n_docs": len(test_docs),
        "entity_types": gliner.entity_types,
        "gliner_strict": strict,
        "gliner_lenient": lenient,
        "semantigraph_reference": ref,
        "inference_seconds": elapsed,
    }
    out_path = results_dir / "gliner_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nResults saved → {out_path}")

    return output


def print_summary(results_by_dataset):
    """Print a clean summary table across all evaluated datasets."""
    print(f"\n{'='*65}")
    print("GLINER vs SEMANTIGRAPH — NER F1 SUMMARY")
    print(f"{'='*65}")
    print(f"{'Dataset':<10} {'Method':<22} {'P':>6} {'R':>6} {'F1':>6}")
    print(f"{'-'*65}")
    for ds, res in results_by_dataset.items():
        ref = SEMANTIGRAPH_REFERENCE.get(ds, {})
        sg_f1 = ref.get("strict_f1", "—")
        sg_f1_str = f"{sg_f1:.3f}" if isinstance(sg_f1, float) else sg_f1
        print(f"{ds.upper():<10} {'SemantiGraph (ref)':<22} {'—':>6} {'—':>6} {sg_f1_str:>6}")
        g = res["gliner_strict"]
        model_name = res["model"].split("/")[-1]
        print(f"{'':10} {model_name:<22} {g['precision']:>6.3f} {g['recall']:>6.3f} {g['f1']:>6.3f}")
        print(f"{'-'*65}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GLiNER Baseline Evaluation")
    parser.add_argument("--dataset", default="scierc",
                        choices=["scierc", "docred", "both"])
    parser.add_argument("--max-docs", type=int, default=100)
    parser.add_argument("--small", action="store_true",
                        help="Use GLiNER-small (~77 MB) instead of GLiNER-large (~440 MB)")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="GLiNER prediction confidence threshold (default 0.4)")
    args = parser.parse_args()

    datasets = ["scierc", "docred"] if args.dataset == "both" else [args.dataset]
    all_results = {}
    for ds in datasets:
        result = evaluate_gliner(ds, max_docs=args.max_docs,
                                 use_small=args.small, threshold=args.threshold)
        all_results[ds] = result

    print_summary(all_results)
