"""
Evaluation module — mirrors the paper's metrics:
  - Micro Precision, Recall, F1
  - Macro Precision, Recall, F1
  - Weighted Precision, Recall, F1

Also computes confusion matrix and per-class breakdown.
"""

from typing import List, Dict, Set
from collections import defaultdict


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return round(precision, 3), round(recall, 3), round(f1, 3)


class Evaluator:
    """
    Compute Micro/Macro/Weighted P/R/F1 for single-label and multi-label tasks.
    """

    def evaluate_single_label(
        self, predictions: List[str], ground_truths: List[str]
    ) -> Dict:
        """Evaluate single-label classification (e.g., bias)."""
        assert len(predictions) == len(ground_truths)

        all_labels = list(set(ground_truths + predictions))
        per_class = {}
        total_support = defaultdict(int)

        for label in all_labels:
            tp = sum(
                1 for p, g in zip(predictions, ground_truths)
                if p == label and g == label
            )
            fp = sum(
                1 for p, g in zip(predictions, ground_truths)
                if p == label and g != label
            )
            fn = sum(
                1 for p, g in zip(predictions, ground_truths)
                if p != label and g == label
            )
            support = sum(1 for g in ground_truths if g == label)
            prec, rec, f1 = precision_recall_f1(tp, fp, fn)
            per_class[label] = {
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
            total_support[label] = support

        # Micro: aggregate TP, FP, FN across all classes
        total_tp = sum(c["tp"] for c in per_class.values())
        total_fp = sum(c["fp"] for c in per_class.values())
        total_fn = sum(c["fn"] for c in per_class.values())
        micro_p, micro_r, micro_f1 = precision_recall_f1(total_tp, total_fp, total_fn)

        # Macro: unweighted average across classes
        macro_p = round(sum(c["precision"] for c in per_class.values()) / len(per_class), 3)
        macro_r = round(sum(c["recall"] for c in per_class.values()) / len(per_class), 3)
        macro_f1 = round(sum(c["f1"] for c in per_class.values()) / len(per_class), 3)

        # Weighted: support-weighted average
        total_samples = len(ground_truths)
        if total_samples > 0:
            weighted_p = round(
                sum(c["precision"] * total_support[l] for l, c in per_class.items())
                / total_samples, 3
            )
            weighted_r = round(
                sum(c["recall"] * total_support[l] for l, c in per_class.items())
                / total_samples, 3
            )
            weighted_f1 = round(
                sum(c["f1"] * total_support[l] for l, c in per_class.items())
                / total_samples, 3
            )
        else:
            weighted_p = weighted_r = weighted_f1 = 0.0

        accuracy = round(
            sum(1 for p, g in zip(predictions, ground_truths) if p == g)
            / max(len(ground_truths), 1), 3
        )

        return {
            "accuracy": accuracy,
            "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1},
            "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
            "weighted": {
                "precision": weighted_p,
                "recall": weighted_r,
                "f1": weighted_f1,
            },
            "per_class": per_class,
        }

    def evaluate_multi_label(
        self,
        predictions: List[List[str]],
        ground_truths: List[List[str]],
    ) -> Dict:
        """Evaluate multi-label classification (narratives, techniques)."""
        assert len(predictions) == len(ground_truths)

        all_labels = set()
        for labels in ground_truths + predictions:
            all_labels.update(labels)
        all_labels = sorted(all_labels)

        per_class = {}
        for label in all_labels:
            tp = sum(
                1 for preds, gts in zip(predictions, ground_truths)
                if label in preds and label in gts
            )
            fp = sum(
                1 for preds, gts in zip(predictions, ground_truths)
                if label in preds and label not in gts
            )
            fn = sum(
                1 for preds, gts in zip(predictions, ground_truths)
                if label not in preds and label in gts
            )
            support = sum(1 for gts in ground_truths if label in gts)
            prec, rec, f1 = precision_recall_f1(tp, fp, fn)
            per_class[label] = {
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": support,
                "tp": tp, "fp": fp, "fn": fn,
            }

        # Micro
        total_tp = sum(c["tp"] for c in per_class.values())
        total_fp = sum(c["fp"] for c in per_class.values())
        total_fn = sum(c["fn"] for c in per_class.values())
        micro_p, micro_r, micro_f1 = precision_recall_f1(total_tp, total_fp, total_fn)

        # Macro
        macro_p = round(sum(c["precision"] for c in per_class.values()) / max(len(per_class), 1), 3)
        macro_r = round(sum(c["recall"] for c in per_class.values()) / max(len(per_class), 1), 3)
        macro_f1 = round(sum(c["f1"] for c in per_class.values()) / max(len(per_class), 1), 3)

        # Weighted
        total_samples = sum(c["support"] for c in per_class.values())
        if total_samples > 0:
            weighted_p = round(
                sum(c["precision"] * c["support"] for c in per_class.values())
                / total_samples, 3
            )
            weighted_r = round(
                sum(c["recall"] * c["support"] for c in per_class.values())
                / total_samples, 3
            )
            weighted_f1 = round(
                sum(c["f1"] * c["support"] for c in per_class.values())
                / total_samples, 3
            )
        else:
            weighted_p = weighted_r = weighted_f1 = 0.0

        # Jaccard similarity (as in paper)
        jaccard_scores = []
        for preds, gts in zip(predictions, ground_truths):
            p_set, g_set = set(preds), set(gts)
            if not p_set and not g_set:
                jaccard_scores.append(1.0)
            elif not p_set or not g_set:
                jaccard_scores.append(0.0)
            else:
                inter = len(p_set & g_set)
                union = len(p_set | g_set)
                jaccard_scores.append(inter / union)
        mean_jaccard = round(sum(jaccard_scores) / max(len(jaccard_scores), 1), 3)

        return {
            "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1},
            "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
            "weighted": {
                "precision": weighted_p,
                "recall": weighted_r,
                "f1": weighted_f1,
            },
            "mean_jaccard": mean_jaccard,
            "per_class": per_class,
        }

    def print_results(self, results: Dict, task_name: str = "Task"):
        print(f"\n{'='*55}")
        print(f"  📊 {task_name} Evaluation Results")
        print(f"{'='*55}")
        if "accuracy" in results:
            print(f"  Accuracy:  {results['accuracy']:.3f}")
        print(f"  {'Metric':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print(f"  {'-'*42}")
        for level in ["micro", "macro", "weighted"]:
            if level in results:
                m = results[level]
                print(
                    f"  {level.capitalize():<12} "
                    f"{m['precision']:>10.3f} "
                    f"{m['recall']:>10.3f} "
                    f"{m['f1']:>10.3f}"
                )
        if "mean_jaccard" in results:
            print(f"\n  Mean Jaccard Similarity: {results['mean_jaccard']:.3f}")
        print(f"\n  Per-Class Breakdown:")
        print(f"  {'Label':<45} {'P':>6} {'R':>6} {'F1':>6} {'Sup':>5}")
        print(f"  {'-'*68}")
        for label, m in results.get("per_class", {}).items():
            label_str = (label[:42] + "..") if len(label) > 44 else label
            print(
                f"  {label_str:<45} "
                f"{m['precision']:>6.3f} "
                f"{m['recall']:>6.3f} "
                f"{m['f1']:>6.3f} "
                f"{m['support']:>5}"
            )
        print(f"{'='*55}")
