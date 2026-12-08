"""
Named Entity Recognition evaluation metrics.
Supports exact, fuzzy, and semantic matching.
"""

import logging
from typing import Dict, List, Tuple

from fuzzywuzzy import fuzz

logger = logging.getLogger(__name__)


class NERMetrics:
    """Compute entity extraction Precision, Recall, F1."""

    def __init__(self, fuzzy_threshold: int = 80):
        self.fuzzy_threshold = fuzzy_threshold

    def compute(self, predicted: List[str], ground_truth: List[str],
                match_mode: str = "fuzzy") -> Dict[str, float]:
        """
        Compute NER P/R/F1.

        Args:
            predicted: List of predicted entity names
            ground_truth: List of ground truth entity names
            match_mode: "exact", "fuzzy", or "contains"

        Returns:
            Dict with precision, recall, f1, tp, fp, fn
        """
        if not predicted and not ground_truth:
            return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
        if not predicted:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": len(ground_truth)}
        if not ground_truth:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": len(predicted), "fn": 0}

        pred_set = [p.lower().strip() for p in predicted]
        gt_set = [g.lower().strip() for g in ground_truth]

        if match_mode == "exact":
            tp, fp, fn = self._exact_match(pred_set, gt_set)
        elif match_mode == "fuzzy":
            tp, fp, fn = self._fuzzy_match(pred_set, gt_set)
        elif match_mode == "contains":
            tp, fp, fn = self._contains_match(pred_set, gt_set)
        else:
            raise ValueError(f"Unknown match_mode: {match_mode}")

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {"precision": precision, "recall": recall, "f1": f1,
                "tp": tp, "fp": fp, "fn": fn}

    def _exact_match(self, predicted: List[str], ground_truth: List[str]) -> Tuple[int, int, int]:
        """Exact string equality under greedy one-to-one assignment.

        This previously used set intersection, which silently collapsed repeated
        identical mentions within a document. That made the exact-match denominator
        smaller than the fuzzy and lenient ones (on DocRED, tp+fn was 19,366 under
        exact but 19,528 under the other two), so the three protocols were not scored
        over the same units and were not directly comparable. Matching one-to-one over
        the full lists, as the fuzzy and lenient paths already do, keeps every mention
        and makes the denominators identical across protocols.
        """
        matched_gt = set()
        matched_pred = set()
        gt_index = {}
        for j, gt in enumerate(ground_truth):
            gt_index.setdefault(gt, []).append(j)

        for i, pred in enumerate(predicted):
            for j in gt_index.get(pred, []):
                if j in matched_gt:
                    continue
                matched_gt.add(j)
                matched_pred.add(i)
                break

        tp = len(matched_gt)
        fp = len(predicted) - len(matched_pred)
        fn = len(ground_truth) - len(matched_gt)
        return tp, fp, fn

    def _fuzzy_match(self, predicted: List[str], ground_truth: List[str]) -> Tuple[int, int, int]:
        matched_gt = set()
        matched_pred = set()

        # For each prediction, find best matching ground truth
        for i, pred in enumerate(predicted):
            best_score = 0
            best_j = -1
            for j, gt in enumerate(ground_truth):
                if j in matched_gt:
                    continue
                score = fuzz.ratio(pred, gt)
                if score > best_score:
                    best_score = score
                    best_j = j

            if best_score >= self.fuzzy_threshold and best_j >= 0:
                matched_gt.add(best_j)
                matched_pred.add(i)

        tp = len(matched_gt)
        fp = len(predicted) - len(matched_pred)
        fn = len(ground_truth) - len(matched_gt)
        return tp, fp, fn

    def _contains_match(self, predicted: List[str], ground_truth: List[str]) -> Tuple[int, int, int]:
        """Match if one string contains the other."""
        matched_gt = set()
        matched_pred = set()

        for i, pred in enumerate(predicted):
            for j, gt in enumerate(ground_truth):
                if j in matched_gt:
                    continue
                if pred in gt or gt in pred:
                    matched_gt.add(j)
                    matched_pred.add(i)
                    break

        tp = len(matched_gt)
        fp = len(predicted) - len(matched_pred)
        fn = len(ground_truth) - len(matched_gt)
        return tp, fp, fn

    def compute_per_type(self, predicted: List[Tuple[str, str]],
                         ground_truth: List[Tuple[str, str]],
                         match_mode: str = "fuzzy") -> Dict[str, Dict[str, float]]:
        """Compute metrics broken down by entity type."""
        # Group by type
        pred_by_type = {}
        for name, etype in predicted:
            pred_by_type.setdefault(etype, []).append(name)

        gt_by_type = {}
        for name, etype in ground_truth:
            gt_by_type.setdefault(etype, []).append(name)

        all_types = set(pred_by_type.keys()) | set(gt_by_type.keys())
        results = {}
        for t in all_types:
            results[t] = self.compute(
                pred_by_type.get(t, []),
                gt_by_type.get(t, []),
                match_mode=match_mode,
            )

        return results
