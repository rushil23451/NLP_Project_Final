"""
Evaluation module — mirrors the paper's metrics:
  - Micro Precision, Recall, F1
  - Macro Precision, Recall, F1
  - Weighted Precision, Recall, F1

Also computes confusion matrix and per-class breakdown.
"""

from typing import List, Dict, Set
from collections import defaultdict
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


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
        output = []
        output.append(f"\n{'='*55}")
        output.append(f"  📊 {task_name} Evaluation Results")
        output.append(f"{'='*55}")
        if "accuracy" in results:
            output.append(f"  Accuracy:  {results['accuracy']:.3f}")
        output.append(f"  {'Metric':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        output.append(f"  {'-'*42}")
        for level in ["micro", "macro", "weighted"]:
            if level in results:
                m = results[level]
                output.append(
                    f"  {level.capitalize():<12} "
                    f"{m['precision']:>10.3f} "
                    f"{m['recall']:>10.3f} "
                    f"{m['f1']:>10.3f}"
                )
        if "mean_jaccard" in results:
            output.append(f"\n  Mean Jaccard Similarity: {results['mean_jaccard']:.3f}")
        output.append(f"\n  Per-Class Breakdown:")
        output.append(f"  {'Label':<45} {'P':>6} {'R':>6} {'F1':>6} {'Sup':>5}")
        output.append(f"  {'-'*68}")
        for label, m in results.get("per_class", {}).items():
            label_str = (label[:42] + "..") if len(label) > 44 else label
            output.append(
                f"  {label_str:<45} "
                f"{m['precision']:>6.3f} "
                f"{m['recall']:>6.3f} "
                f"{m['f1']:>6.3f} "
                f"{m['support']:>5}"
            )
        output.append(f"{'='*55}")
        
        final_text = "\n".join(output)
        print(final_text)
        self._append_to_results_file(final_text)

    def print_comparative_table(self, caa_results: Dict, farmers_results: Dict, model_name: str, task_name: str):
        """Format metrics side-by-side like the paper's Tables 6 and 7."""
        output = []
        output.append(f"\n{'-'*110}")
        output.append(f"  Table: {task_name}: Comparative Results")
        output.append(f"{'-'*110}")
        farmers_title = "Farmer's Protest"
        output.append(f"  {'':<30} | {'CAA':^36} | {farmers_title:^36}")
        output.append(f"  {'Prompt Settings':<30} | {'Micro':^10} {'Macro':^12} {'Weighted':^12} | {'Micro':^10} {'Macro':^12} {'Weighted':^12}")
        output.append(f"  {'':<30} | Pre Rec F1  Pre Rec F1  Pre Rec F1 | Pre Rec F1  Pre Rec F1  Pre Rec F1")
        output.append(f"{'-'*110}")
        
        c = caa_results
        f = farmers_results
        
        def safe_get(d, level, metric):
            return d.get(level, {}).get(metric, 0.0)
            
        c_mic_p, c_mic_r, c_mic_f = safe_get(c, 'micro', 'precision'), safe_get(c, 'micro', 'recall'), safe_get(c, 'micro', 'f1')
        c_mac_p, c_mac_r, c_mac_f = safe_get(c, 'macro', 'precision'), safe_get(c, 'macro', 'recall'), safe_get(c, 'macro', 'f1')
        c_wt_p, c_wt_r, c_wt_f = safe_get(c, 'weighted', 'precision'), safe_get(c, 'weighted', 'recall'), safe_get(c, 'weighted', 'f1')
        
        f_mic_p, f_mic_r, f_mic_f = safe_get(f, 'micro', 'precision'), safe_get(f, 'micro', 'recall'), safe_get(f, 'micro', 'f1')
        f_mac_p, f_mac_r, f_mac_f = safe_get(f, 'macro', 'precision'), safe_get(f, 'macro', 'recall'), safe_get(f, 'macro', 'f1')
        f_wt_p, f_wt_r, f_wt_f = safe_get(f, 'weighted', 'precision'), safe_get(f, 'weighted', 'recall'), safe_get(f, 'weighted', 'f1')
        
        # Format the big row
        row = (
            f"  {model_name:<30} | "
            f"{c_mic_p:.2f} {c_mic_r:.2f} {c_mic_f:.2f}  "
            f"{c_mac_p:.2f} {c_mac_r:.2f} {c_mac_f:.2f}  "
            f"{c_wt_p:.2f} {c_wt_r:.2f} {c_wt_f:.2f} | "
            f"{f_mic_p:.2f} {f_mic_r:.2f} {f_mic_f:.2f}  "
            f"{f_mac_p:.2f} {f_mac_r:.2f} {f_mac_f:.2f}  "
            f"{f_wt_p:.2f} {f_wt_r:.2f} {f_wt_f:.2f}"
        )
        output.append(row)
        output.append(f"{'-'*110}")
        
        final_text = "\n".join(output)
        print(final_text)
        self._append_to_results_file(final_text)

    def plot_confusion_matrix(self, predictions: List[str], ground_truths: List[str], title: str = "Confusion Matrix for Article-Bias"):
        """Plot and save confusion matrix as PNG."""
        labels = ["Pro-Opp", "Pro-Govt", "Neutral"]
        cm = confusion_matrix(ground_truths, predictions, labels=labels)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='OrRd', xticklabels=labels, yticklabels=labels, 
                    annot_kws={"size": 16, "weight": "bold"}, cbar=False)
        plt.title(title, pad=20, size=14)
        plt.xlabel("Predicted Labels", size=12)
        plt.ylabel("True Labels", size=12)
        
        os.makedirs("results", exist_ok=True)
        filename = f"results/confusion_matrix.png"
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        msg = f"\n  📸 Saved Confusion Matrix to {filename}"
        print(msg)
        self._append_to_results_file(msg)
        
    def _append_to_results_file(self, text: str):
        os.makedirs("results", exist_ok=True)
        with open("results/results.txt", "a", encoding="utf-8") as f:
            f.write(text + "\n")
