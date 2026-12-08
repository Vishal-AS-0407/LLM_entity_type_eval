"""
Per-entity-type NER F1 breakdown for SciERC.

Computes per-type P/R/F1 for SemantiGraph and GLiNER on SciERC,
revealing which entity categories each system handles well or poorly.

SciERC entity types: Task, Method, Metric, Material, OtherScientificTerm, Generic

Uses the cached SemantiGraph extractions from run_pipeline and the
existing GLiNER eval results, plus the SciERC ground truth with type info.

Usage:
    python run_per_type_eval.py
"""

import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from modules.data_loader import load_dataset_split
from baselines.gliner_baseline import GLiNERBaseline
from evaluation.ner_metrics import NERMetrics

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("per_type_eval")

SCIERC_TYPES = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]


# Label-surface aliases. GLiNER is prompted with natural-language type labels
# ("other scientific term"), whereas SciERC ground truth uses CamelCase tags
# ("OtherScientificTerm"). Without this mapping the two can never string-match and
# the affected types are scored 0 by construction, which is an evaluation artifact
# rather than a property of the model. All systems are canonicalized here.
TYPE_ALIASES = {
    "other scientific term": "otherscientificterm",
    "otherscientificterm": "otherscientificterm",
    "othersciterm": "otherscientificterm",
    "generic term": "generic",
    "generic": "generic",
    "task": "task",
    "method": "method",
    "metric": "metric",
    "material": "material",
}


def canon_type(t: str) -> str:
    """Canonicalize an entity-type label across systems (see TYPE_ALIASES)."""
    s = str(t).lower().strip()
    if s in TYPE_ALIASES:
        return TYPE_ALIASES[s]
    squashed = s.replace(" ", "").replace("_", "").replace("-", "")
    return TYPE_ALIASES.get(squashed, squashed)


# ── dataset-aware canonicalisation (defect F1) ─────────────────────────────────
#
# TYPE_ALIASES above covers SciERC only. `run_docred_prompt_ablation.py` imports
# `canon_type` and `run_prompt_ablation_typed.py:_match_block` uses it as the
# type-equality test, so on DocRED a prediction spelled `location` could never match gold
# `LOC` and 64% of the generic condition's spans were scored zero for spelling alone.
# See `fix_type_canonicalisation.py` for the tier definitions and the reasoning.
#
# The default is TIER 0, which is byte-for-byte the behaviour above, so every previously
# reported number remains reproducible without setting anything. Export
# TYPE_CANON_TIER=1 (or 2) and TYPE_CANON_DATASET=docred|scierc to score under the
# corrected map.
def get_canon(dataset: str = None, tier: int = None):
    """Return the canon_type callable selected by (dataset, tier) or by env vars."""
    if tier is None:
        tier = int(os.environ.get("TYPE_CANON_TIER", "0"))
    if tier == 0:
        return canon_type
    if dataset is None:
        dataset = os.environ.get("TYPE_CANON_DATASET", "scierc")
    from fix_type_canonicalisation import make_canon
    return make_canon(dataset, tier)


def compute_per_type_f1(pred_typed, gt_typed, threshold=80):
    """
    Compute per-type precision, recall, F1.
    pred_typed: list of (name, type) tuples
    gt_typed:   list of (name, type) tuples
    Returns: {type: {P, R, F1, tp, fp, fn}}
    """
    from rapidfuzz import fuzz

    # Normalize type names for matching (alias-aware; see canon_type)
    def norm_type(t):
        return canon_type(t)

    # Build per-type GT sets
    gt_by_type = defaultdict(list)
    for name, etype in gt_typed:
        gt_by_type[norm_type(etype)].append(name.lower().strip())

    pred_by_type = defaultdict(list)
    for name, etype in pred_typed:
        pred_by_type[norm_type(etype)].append(name.lower().strip())

    all_types = set(list(gt_by_type.keys()) + list(pred_by_type.keys()))
    results = {}

    for etype in all_types:
        pred_names = pred_by_type.get(etype, [])
        gt_names = gt_by_type.get(etype, [])

        if not pred_names and not gt_names:
            continue

        # Fuzzy matching: each pred matched to best available GT
        matched_gt = set()
        matched_pred = set()
        for pi, p in enumerate(pred_names):
            best_score = 0
            best_gi = -1
            for gi, g in enumerate(gt_names):
                if gi in matched_gt:
                    continue
                score = fuzz.ratio(p, g)
                if score > best_score:
                    best_score = score
                    best_gi = gi
            if best_score >= threshold and best_gi >= 0:
                matched_gt.add(best_gi)
                matched_pred.add(pi)

        tp = len(matched_gt)
        fp = len(pred_names) - len(matched_pred)
        fn = len(gt_names) - len(matched_gt)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        results[etype] = {"precision": prec, "recall": rec, "f1": f1,
                          "tp": tp, "fp": fp, "fn": fn,
                          "gt_count": len(gt_names), "pred_count": len(pred_names)}
    return results


def run_per_type_evaluation():
    config = get_config()
    results_dir = config.results_dir / "scierc"
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 65)
    logger.info("Per-Entity-Type F1 Breakdown — SciERC (100 docs)")
    logger.info("=" * 65)

    # Load SciERC test docs with typed GT
    data = load_dataset_split("scierc", config.raw_dir, config.processed_dir)
    test_docs = data.test[:100]

    # Ground truth with types (per-doc)
    gt_typed_all = []   # flat across all docs
    for doc in test_docs:
        for e in doc.entities_gt:
            gt_typed_all.append((e.name, e.type if hasattr(e, 'type') else ""))

    logger.info(f"GT entities: {len(gt_typed_all)} across 100 docs")

    # ── SemantiGraph: load cached extractions ──────────────────────
    extractions_path = results_dir / "extractions.json"
    sg_typed_all = []
    if extractions_path.exists():
        with open(extractions_path) as f:
            cached = json.load(f)
        for item in cached[:100]:
            for e in item.get("entities", []):
                sg_typed_all.append((e["name"], e.get("type", "")))
        logger.info(f"SemantiGraph cached: {len(sg_typed_all)} entities")
    else:
        logger.warning("No cached extractions found — run pipeline first")

    # ── GLiNER: run on all 100 docs ────────────────────────────────
    from baselines.gliner_baseline import SCIERC_ENTITY_TYPES
    gliner = GLiNERBaseline(dataset="scierc", threshold=0.4)

    gliner_typed_all = []
    from tqdm import tqdm
    for doc in tqdm(test_docs, desc="GLiNER per-type"):
        ents = gliner.extract_entities(doc.text)
        gliner_typed_all.extend(ents)
    logger.info(f"GLiNER extracted: {len(gliner_typed_all)} entities")

    # ── Compute per-type F1 ────────────────────────────────────────
    # Aggregate over all docs (pooled, for type-level analysis)
    sg_type_results = compute_per_type_f1(sg_typed_all, gt_typed_all) if sg_typed_all else {}
    gl_type_results = compute_per_type_f1(gliner_typed_all, gt_typed_all)

    # ── Print comparison table ──────────────────────────────────────
    logger.info("\n" + "=" * 80)
    logger.info("PER-TYPE F1 COMPARISON — SciERC (pooled across 100 docs)")
    logger.info("=" * 80)
    logger.info(f"{'Entity Type':<22} {'GT':>5} | "
                f"{'SG-P':>6} {'SG-R':>6} {'SG-F1':>7} | "
                f"{'GL-P':>6} {'GL-R':>6} {'GL-F1':>7}")
    logger.info("-" * 80)

    # Use canonical SciERC type names
    type_display = {
        "task": "Task",
        "method": "Method",
        "metric": "Metric",
        "material": "Material",
        "otherscientificterm": "OtherScientificTerm",
        "generic": "Generic",
        # GLiNER may use slightly different names
        "other scientific term": "OtherScientificTerm",
        "generic term": "Generic",
    }

    # Normalize type keys
    def norm(d):
        return {k.lower().replace(" ", "").replace("_", ""): v for k, v in d.items()}

    sg_norm = norm(sg_type_results)
    gl_norm = norm(gl_type_results)
    gt_type_counts = defaultdict(int)
    for _, etype in gt_typed_all:
        gt_type_counts[etype.lower().replace(" ", "").replace("_", "")] += 1

    type_keys = ["task", "method", "metric", "material",
                 "otherscientificterm", "generic"]

    all_output = {}
    for key in type_keys:
        display = key.title() if key != "otherscientificterm" else "OtherSciTerm"
        gt_cnt = gt_type_counts.get(key, 0)

        sg = sg_norm.get(key, {})
        gl = gl_norm.get(key, {})

        sg_p = sg.get("precision", 0)
        sg_r = sg.get("recall", 0)
        sg_f1 = sg.get("f1", 0)
        gl_p = gl.get("precision", 0)
        gl_r = gl.get("recall", 0)
        gl_f1 = gl.get("f1", 0)

        logger.info(f"{display:<22} {gt_cnt:>5} | "
                    f"{sg_p:>6.3f} {sg_r:>6.3f} {sg_f1:>7.3f} | "
                    f"{gl_p:>6.3f} {gl_r:>6.3f} {gl_f1:>7.3f}")

        all_output[key] = {
            "gt_count": gt_cnt,
            "semantigraph": {"precision": sg_p, "recall": sg_r, "f1": sg_f1},
            "gliner": {"precision": gl_p, "recall": gl_r, "f1": gl_f1},
        }

    logger.info("=" * 80)

    # Save
    out = {"dataset": "scierc", "n_docs": 100, "per_type": all_output}
    path = results_dir / "per_type_eval.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info(f"\nResults saved → {path}")
    return all_output


if __name__ == "__main__":
    run_per_type_evaluation()
