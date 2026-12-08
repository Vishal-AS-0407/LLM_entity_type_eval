"""
GENIA (jnlpba) biomedical NER evaluation.

Downloads the JNLPBA dataset via HuggingFace datasets (biomedical NER,
5 entity types: DNA, RNA, protein, cell_line, cell_type).

Runs:
  1. GPT-4o with schema-aligned biomedical prompt (SemantiGraph approach)
  2. GLiNER-large (the published reference system: 55.5% F1 on GENIA)

Both use the SAME evaluation protocol (per-document micro-average,
fuzzy string match threshold=80%) as our SciERC/DocRED evaluation.

GLiNER published result on GENIA (jnlpba): F1=55.5% (Zaratiana et al., NAACL 2024).
This is the key published number we directly compare against.

Usage:
    python run_genia_eval.py --max-docs 100 --skip-llm   # GLiNER only (free)
    python run_genia_eval.py --max-docs 100               # Both LLM + GLiNER
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from evaluation.ner_metrics import NERMetrics
from baselines.gliner_baseline import GLiNERBaseline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("genia_eval")

# GENIA entity types (JNLPBA annotation scheme)
GENIA_ENTITY_TYPES = ["DNA", "RNA", "protein", "cell line", "cell type"]

# Published GLiNER result on GENIA (jnlpba) — Zaratiana et al., NAACL 2024
GLINER_PUBLISHED_GENIA_F1 = 0.555

# JNLPBA integer tag mapping (siddharthtumre/jnlpba-split)
# Verified against: "retinoic acid receptor alpha" → 9,10,10,10 = protein
JNLPBA_TAG_MAP = {
    1: ("B", "DNA"),       2: ("I", "DNA"),
    3: ("B", "RNA"),       4: ("I", "RNA"),
    5: ("B", "cell_line"), 6: ("I", "cell_line"),
    7: ("B", "cell_type"), 8: ("I", "cell_type"),
    9: ("B", "protein"),  10: ("I", "protein"),
}


def load_genia_docs(max_docs: int = 100):
    """Load JNLPBA (GENIA) from siddharthtumre/jnlpba-split (Parquet, no script)."""
    from datasets import load_dataset
    logger.info("Loading JNLPBA (GENIA) dataset...")
    ds = load_dataset("siddharthtumre/jnlpba-split")

    # Use test split (3856 sentences)
    test_split = ds["test"]
    logger.info(f"Test set: {len(test_split)} sentences (using first {max_docs})")

    docs = []
    for item in list(test_split)[:max_docs]:
        tokens = item["tokens"]
        tags = item["ner_tags"]
        text = " ".join(tokens)

        # Extract GT entities from integer BIO tags
        entities = []
        i = 0
        while i < len(tags):
            tag_int = tags[i]
            if tag_int in JNLPBA_TAG_MAP and JNLPBA_TAG_MAP[tag_int][0] == "B":
                bio, etype = JNLPBA_TAG_MAP[tag_int]
                span_tokens = [tokens[i]]
                j = i + 1
                # Collect I- continuations of the same entity type
                i_tag = tag_int + 1  # I- is always B+1 in this encoding
                while j < len(tags) and tags[j] == i_tag:
                    span_tokens.append(tokens[j])
                    j += 1
                entities.append((" ".join(span_tokens), etype))
                i = j
            else:
                i += 1

        docs.append({"text": text, "tokens": tokens, "entities": entities})

    total_ents = sum(len(d["entities"]) for d in docs)
    logger.info(f"Loaded {len(docs)} sentences, {total_ents} ground-truth entities")
    return docs


def extract_with_gpt4o(docs, api_key: str, model: str = "gpt-4o"):
    """Run schema-aligned GPT-4o extraction on GENIA documents."""
    import openai
    client = openai.OpenAI(api_key=api_key)

    system_prompt = (
        "You are an expert biomedical named entity recognition system. "
        "Extract named entities from biomedical text using EXACTLY these entity types:\n"
        "- DNA: gene sequences, gene regions, promoters, regulatory elements, DNA constructs\n"
        "- RNA: mRNA, tRNA, rRNA, snRNA, viral RNA, RNA transcripts\n"
        "- protein: proteins, protein complexes, receptors, enzymes, antibodies, cytokines\n"
        "- cell_line: established laboratory cell lines (e.g., HeLa, Jurkat, NIH 3T3)\n"
        "- cell_type: naturally occurring cell types (e.g., T cell, macrophage, fibroblast)\n\n"
        "Return ONLY valid JSON: "
        "{\"entities\": [{\"name\": \"verbatim_span\", \"type\": \"entity_type\"}]}\n"
        "If no entities found: {\"entities\": []}"
    )

    results = []
    from tqdm import tqdm
    for doc in tqdm(docs, desc="GPT-4o GENIA"):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",
                     "content": f"Extract biomedical entities from:\n\n{doc['text']}"},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = json.loads(resp.choices[0].message.content)
            ents = [
                (e["name"].strip(), e.get("type", ""))
                for e in raw.get("entities", [])
                if isinstance(e.get("name"), str) and e["name"].strip()
            ]
        except Exception as ex:
            logger.warning(f"GPT-4o error: {ex}")
            ents = []
        results.append(ents)
    return results


def _per_doc_ner(ner_metrics, all_pred_docs, all_gt_docs, match_mode):
    """Micro-average NER: sum TP/FP/FN across docs, then compute P/R/F1."""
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


def run_genia_evaluation(max_docs: int = 100, skip_llm: bool = False,
                         use_small_gliner: bool = False):
    config = get_config()
    results_dir = config.results_dir / "genia"
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("GENIA (JNLPBA) Biomedical NER Evaluation")
    logger.info("=" * 60)

    # Load dataset
    docs = load_genia_docs(max_docs)

    # Ground truth entity name lists per document
    doc_gt_entities = [[name for name, _ in d["entities"]] for d in docs]
    total_gt = sum(len(g) for g in doc_gt_entities)
    logger.info(f"GT: {total_gt} entities across {len(docs)} docs")

    ner_metrics = NERMetrics()
    all_results = {}

    # ── GLiNER evaluation ──────────────────────────────────────────────
    logger.info("\nRunning GLiNER on GENIA...")
    gliner = GLiNERBaseline(dataset="scierc", use_small=use_small_gliner, threshold=0.4)
    gliner.entity_types = GENIA_ENTITY_TYPES  # Override with GENIA types

    gliner_doc_entities = []
    t0 = time.time()
    from tqdm import tqdm
    for doc in tqdm(docs, desc="GLiNER GENIA"):
        ents = gliner.extract_entities(doc["text"])
        gliner_doc_entities.append([name for name, _ in ents])
    gliner_elapsed = time.time() - t0

    gliner_strict = _per_doc_ner(ner_metrics, gliner_doc_entities, doc_gt_entities, "fuzzy")
    gliner_lenient = _per_doc_ner(ner_metrics, gliner_doc_entities, doc_gt_entities, "contains")

    logger.info(f"GLiNER (ours run) strict:  "
                f"P={gliner_strict['precision']:.3f}  "
                f"R={gliner_strict['recall']:.3f}  F1={gliner_strict['f1']:.3f}")
    logger.info(f"GLiNER (ours run) lenient: "
                f"P={gliner_lenient['precision']:.3f}  "
                f"R={gliner_lenient['recall']:.3f}  F1={gliner_lenient['f1']:.3f}")
    logger.info(f"GLiNER published GENIA F1 (Zaratiana 2024): {GLINER_PUBLISHED_GENIA_F1:.3f}  "
                f"delta from published: {gliner_strict['f1'] - GLINER_PUBLISHED_GENIA_F1:+.3f}")

    all_results["gliner"] = {
        "strict": gliner_strict, "lenient": gliner_lenient,
        "published_f1_reference": GLINER_PUBLISHED_GENIA_F1,
        "inference_seconds": gliner_elapsed,
    }

    # ── GPT-4o evaluation ─────────────────────────────────────────────
    if not skip_llm:
        if not config.openai_api_key:
            logger.warning("OPENAI_API_KEY not set — skipping GPT-4o evaluation")
        else:
            logger.info("\nRunning GPT-4o schema-aligned on GENIA...")
            t0 = time.time()
            llm_raw = extract_with_gpt4o(docs, config.openai_api_key, config.openai_model)
            llm_elapsed = time.time() - t0
            llm_doc_entities = [[e[0] for e in d] for d in llm_raw]

            llm_strict = _per_doc_ner(ner_metrics, llm_doc_entities, doc_gt_entities, "fuzzy")
            llm_lenient = _per_doc_ner(ner_metrics, llm_doc_entities, doc_gt_entities, "contains")

            logger.info(f"GPT-4o schema-aligned strict:  "
                        f"P={llm_strict['precision']:.3f}  "
                        f"R={llm_strict['recall']:.3f}  F1={llm_strict['f1']:.3f}")
            logger.info(f"GPT-4o schema-aligned lenient: "
                        f"P={llm_lenient['precision']:.3f}  "
                        f"R={llm_lenient['recall']:.3f}  F1={llm_lenient['f1']:.3f}")

            all_results["gpt4o"] = {
                "strict": llm_strict, "lenient": llm_lenient,
                "inference_seconds": llm_elapsed,
            }

    # ── Summary ───────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("GENIA (JNLPBA) SUMMARY")
    logger.info("=" * 70)
    logger.info(f"{'Method':<32} {'P':>6} {'R':>6} {'StrictF1':>9} {'LenF1':>7}")
    logger.info("-" * 70)
    logger.info(f"{'GLiNER published (Zaratiana 2024)':<32} {'—':>6} {'—':>6} "
                f"{GLINER_PUBLISHED_GENIA_F1:>9.3f} {'—':>7}")
    logger.info(f"{'GLiNER-large (reproduced)':<32} "
                f"{gliner_strict['precision']:>6.3f} "
                f"{gliner_strict['recall']:>6.3f} "
                f"{gliner_strict['f1']:>9.3f} "
                f"{gliner_lenient['f1']:>7.3f}")
    if "gpt4o" in all_results:
        g = all_results["gpt4o"]
        logger.info(f"{'GPT-4o schema-aligned (ours)':<32} "
                    f"{g['strict']['precision']:>6.3f} "
                    f"{g['strict']['recall']:>6.3f} "
                    f"{g['strict']['f1']:>9.3f} "
                    f"{g['lenient']['f1']:>7.3f}")
    logger.info("=" * 70)

    # Save
    out = {"dataset": "genia_jnlpba", "n_docs": len(docs), "results": all_results}
    path = results_dir / "genia_eval.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Results saved → {path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GENIA Biomedical NER Evaluation")
    parser.add_argument("--max-docs", type=int, default=100)
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip GPT-4o (run only GLiNER — free)")
    parser.add_argument("--small", action="store_true",
                        help="Use GLiNER-small instead of GLiNER-large")
    args = parser.parse_args()
    run_genia_evaluation(max_docs=args.max_docs, skip_llm=args.skip_llm,
                         use_small_gliner=args.small)
