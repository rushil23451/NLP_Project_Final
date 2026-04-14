"""
Main Pipeline: INDI-PROP Propaganda Analysis
============================================
Runs FANTA (bias + narrative) and TPTC (persuasive techniques)
with the Dynamic Few-Shot Retrieval novelty.

Usage:
    python main.py --model llama3.1:8b --task all --ablation
    python main.py --model mistral:7b --task fanta
    python main.py --model llama3.2:3b --task tptc --no-retrieval

Ollama setup:
    1. Install Ollama: https://ollama.com
    2. Pull a model:   ollama pull llama3.1:8b
    3. Start server:   ollama serve (usually auto-started)
    4. Run this file!
"""

import sys
import argparse
import json
from typing import List, Dict

# Add parent dir to path for imports
sys.path.insert(0, ".")

from utils.ollama_client import OllamaClient
from utils.retriever import TFIDFRetriever
from utils.evaluator import Evaluator
from models.fanta import FANTAPipeline
from models.tptc import TPTCPipeline
from data.sample_data import (
    get_train_data,
    get_test_data,
    SAMPLE_ARTICLES,
)


def build_retriever(train_data: List[Dict]) -> TFIDFRetriever:
    """Build and fit the TF-IDF retriever on training data."""
    print("\n📚 Building TF-IDF retrieval index from training data...")
    retriever = TFIDFRetriever()
    retriever.fit(train_data)
    print(f"   Indexed {len(train_data)} training articles.")
    return retriever


def run_fanta_evaluation(
    fanta: FANTAPipeline,
    test_data: List[Dict],
    evaluator: Evaluator,
) -> Dict:
    """Run FANTA on test set and evaluate."""
    print(f"\n{'#'*60}")
    print("  🎯 Running FANTA: Bias + Narrative Classification")
    print(f"{'#'*60}")

    bias_preds, bias_gts = [], []
    narrative_preds, narrative_gts = [], []
    all_results = []

    for article_data in test_data:
        article_id = article_data["id"]
        article_text = article_data["text"]
        event = article_data["event"]
        gt_bias = article_data["bias"]
        gt_narratives = article_data["narratives"]

        print(f"\n--- Article {article_id} (Event: {event}) ---")
        result = fanta.classify(article_text, event)

        pred_bias = result["predicted_bias"]
        pred_narratives = result["predicted_narratives"]

        bias_preds.append(pred_bias)
        bias_gts.append(gt_bias)
        narrative_preds.append(pred_narratives)
        narrative_gts.append(gt_narratives)

        print(f"\n  GT  Bias: {gt_bias:12s} | Pred Bias: {pred_bias}")
        print(f"  GT  Narratives: {gt_narratives}")
        print(f"  Pred Narratives: {pred_narratives}")
        print(
            f"  Bias {'✅' if pred_bias == gt_bias else '❌'} | "
            f"Narrative overlap: "
            f"{len(set(pred_narratives) & set(gt_narratives))}"
            f"/{max(len(gt_narratives), 1)}"
        )

        result["ground_truth_bias"] = gt_bias
        result["ground_truth_narratives"] = gt_narratives
        all_results.append(result)

    # Evaluate
    print("\n" + "="*60)
    bias_metrics = evaluator.evaluate_single_label(bias_preds, bias_gts)
    evaluator.print_results(bias_metrics, "Article-Bias Classification (FANTA)")

    # Filter out neutral for narrative evaluation
    narr_preds_filtered = [
        p for p, g in zip(narrative_preds, bias_gts) if g != "Neutral"
    ]
    narr_gts_filtered = [
        g for g in narrative_gts if g  # non-empty
    ]
    if narr_preds_filtered and narr_gts_filtered:
        narrative_metrics = evaluator.evaluate_multi_label(
            narr_preds_filtered,
            narr_gts_filtered,
        )
        evaluator.print_results(
            narrative_metrics, "Fine-Grained Narrative Classification (FANTA)"
        )
    else:
        narrative_metrics = {}

    return {
        "bias_metrics": bias_metrics,
        "narrative_metrics": narrative_metrics,
        "detailed_results": all_results,
    }


def run_tptc_evaluation(
    tptc: TPTCPipeline,
    test_data: List[Dict],
    evaluator: Evaluator,
) -> Dict:
    """Run TPTC on test set and evaluate."""
    print(f"\n{'#'*60}")
    print("  🔍 Running TPTC: Persuasive Technique Classification")
    print(f"{'#'*60}")

    technique_preds, technique_gts = [], []
    all_results = []

    for article_data in test_data:
        article_id = article_data["id"]
        article_text = article_data["text"]
        gt_techniques = article_data["techniques"]

        print(f"\n--- Article {article_id} ---")
        result = tptc.classify(article_text)

        pred_techniques = result["predicted_techniques"]
        technique_preds.append(pred_techniques)
        technique_gts.append(gt_techniques)

        print(f"  GT   Techniques: {gt_techniques}")
        print(f"  Pred Techniques: {pred_techniques}")

        overlap = set(pred_techniques) & set(gt_techniques)
        print(f"  Overlap: {len(overlap)}/{max(len(gt_techniques), 1)} → {list(overlap)}")

        result["ground_truth_techniques"] = gt_techniques
        all_results.append(result)

    # Evaluate
    technique_metrics = evaluator.evaluate_multi_label(
        technique_preds, technique_gts
    )
    evaluator.print_results(
        technique_metrics, "Persuasive Technique Classification (TPTC)"
    )

    return {
        "technique_metrics": technique_metrics,
        "detailed_results": all_results,
    }


def run_ablation_study(
    llm: OllamaClient,
    retriever: TFIDFRetriever,
    test_data: List[Dict],
    evaluator: Evaluator,
):
    """
    Ablation: Compare FANTA with vs without Dynamic Retrieval.
    This directly measures the contribution of our novelty.
    """
    print(f"\n{'#'*60}")
    print("  🧪 ABLATION: Effect of Dynamic Few-Shot Retrieval")
    print(f"{'#'*60}")

    # Without retrieval (original FANTA zero-shot style)
    fanta_no_retrieval = FANTAPipeline(
        llm, retriever, use_retrieval=False, verbose=False
    )
    # With retrieval (FANTA + our novelty)
    fanta_with_retrieval = FANTAPipeline(
        llm, retriever, use_retrieval=True, top_k=2, verbose=False
    )

    results_table = {}
    for name, model in [
        ("FANTA (No Retrieval)", fanta_no_retrieval),
        ("FANTA + Dynamic Retrieval (Ours)", fanta_with_retrieval),
    ]:
        print(f"\n  Running: {name}...")
        bias_preds, bias_gts = [], []
        for article_data in test_data:
            result = model.classify(article_data["text"], article_data["event"])
            bias_preds.append(result["predicted_bias"])
            bias_gts.append(article_data["bias"])

        metrics = evaluator.evaluate_single_label(bias_preds, bias_gts)
        results_table[name] = metrics

    # Print comparison
    print(f"\n{'='*65}")
    print(f"  📊 ABLATION RESULTS: Bias Classification F1 Scores")
    print(f"{'='*65}")
    print(f"  {'Model':<40} {'Micro F1':>9} {'Macro F1':>9} {'Wtd F1':>9}")
    print(f"  {'-'*57}")
    for name, metrics in results_table.items():
        print(
            f"  {name:<40} "
            f"{metrics['micro']['f1']:>9.3f} "
            f"{metrics['macro']['f1']:>9.3f} "
            f"{metrics['weighted']['f1']:>9.3f}"
        )
    print(f"{'='*65}")

    # Show improvement
    base = results_table.get("FANTA (No Retrieval)", {})
    ours = results_table.get("FANTA + Dynamic Retrieval (Ours)", {})
    if base and ours:
        delta = ours["micro"]["f1"] - base["micro"]["f1"]
        print(
            f"\n  ✨ Retrieval improvement: "
            f"Δ Micro F1 = {delta:+.3f} "
            f"({'better' if delta > 0 else 'worse'})"
        )

    return results_table


def print_demo_summary(article_text: str, fanta_result: Dict, tptc_result: Dict):
    """Print a clean human-readable demo summary for a single article."""
    print(f"\n{'═'*65}")
    print("  🗞️  INDI-PROP ANALYSIS DEMO RESULT")
    print(f"{'═'*65}")
    print(f"\n  Article:\n  {article_text[:250]}...")
    print(f"\n  ┌── BIAS CLASSIFICATION ────────────────────────────────┐")
    print(f"  │  Predicted: {fanta_result['predicted_bias']:<50}│")
    print(f"  └───────────────────────────────────────────────────────┘")
    print(f"\n  ┌── NARRATIVE FRAMES ────────────────────────────────────┐")
    for n in fanta_result["predicted_narratives"] or ["None detected"]:
        print(f"  │  • {n:<52}│")
    print(f"  └───────────────────────────────────────────────────────┘")
    print(f"\n  ┌── PERSUASIVE TECHNIQUES ───────────────────────────────┐")
    for t in tptc_result["predicted_techniques"] or ["None detected"]:
        print(f"  │  • {t:<52}│")
    print(f"  └───────────────────────────────────────────────────────┘")

    # Show retrieved examples (novelty showcase)
    retrieved = fanta_result.get("hops", {}).get("retrieval", {}).get("retrieved_examples", [])
    if retrieved:
        print(f"\n  ┌── DYNAMIC RETRIEVAL (NOVELTY) ─────────────────────────┐")
        for ex in retrieved:
            print(f"  │  Sim={ex['similarity']:.3f} | {ex['bias']:<10} | {ex['text'][:40]}...│")
        print(f"  └───────────────────────────────────────────────────────┘")
    print(f"\n{'═'*65}")


def main():
    parser = argparse.ArgumentParser(description="INDI-PROP Analysis Pipeline")
    parser.add_argument(
        "--model",
        default="llama3.1:8b",
        help="Ollama model name (e.g., llama3.1:8b, mistral:7b, llama3.2:3b)",
    )
    parser.add_argument(
        "--task",
        choices=["fanta", "tptc", "all"],
        default="all",
        help="Which pipeline to run",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run ablation study comparing with/without retrieval",
    )
    parser.add_argument(
        "--no-retrieval",
        action="store_true",
        help="Disable dynamic few-shot retrieval (baseline mode)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of examples to retrieve (default: 2)",
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Run demo on a single article only",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL",
    )
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  INDI-PROP Propaganda Analysis Pipeline")
    print(f"  Model: {args.model} | Ollama: {args.ollama_url}")
    print(f"  Retrieval: {'OFF (baseline)' if args.no_retrieval else 'ON (novelty)'}")
    print(f"{'='*60}")

    # Check Ollama
    llm = OllamaClient(
        model=args.model, base_url=args.ollama_url, temperature=0.05
    )
    print(f"\n🔌 Checking Ollama connection...")
    if llm.check_available():
        print(f"   ✅ Model '{args.model}' is ready!")
    else:
        available = llm.list_models()
        if available:
            print(f"   ⚠️  Model '{args.model}' not found. Available: {available}")
            print(f"   → Run: ollama pull {args.model}")
        else:
            print(
                f"   ❌ Ollama not reachable at {args.ollama_url}\n"
                f"   → Install Ollama: https://ollama.com\n"
                f"   → Start it: ollama serve"
            )
            sys.exit(1)

    # Load data
    train_data = get_train_data()
    test_data = get_test_data()
    print(f"\n📂 Data: {len(train_data)} train, {len(test_data)} test articles")

    # Build retriever
    retriever = build_retriever(train_data)

    # Initialize components
    use_retrieval = not args.no_retrieval
    evaluator = Evaluator()

    fanta = FANTAPipeline(
        llm, retriever, use_retrieval=use_retrieval, top_k=args.top_k
    )
    tptc = TPTCPipeline(
        llm, retriever, use_retrieval=use_retrieval, top_k=args.top_k
    )

    # ── Demo-only mode ────────────────────────────────────
    if args.demo_only:
        demo_article = test_data[0]
        print(f"\n🎬 Running demo on Article {demo_article['id']}...")
        fanta_result = fanta.classify(demo_article["text"], demo_article["event"])
        tptc_result = tptc.classify(demo_article["text"])
        print_demo_summary(demo_article["text"], fanta_result, tptc_result)
        return

    # ── Full evaluation ───────────────────────────────────
    all_final_results = {}

    if args.task in ("fanta", "all"):
        fanta_results = run_fanta_evaluation(fanta, test_data, evaluator)
        all_final_results["fanta"] = fanta_results

    if args.task in ("tptc", "all"):
        tptc_results = run_tptc_evaluation(tptc, test_data, evaluator)
        all_final_results["tptc"] = tptc_results

    if args.ablation:
        ablation_results = run_ablation_study(
            llm, retriever, test_data, evaluator
        )
        all_final_results["ablation"] = ablation_results

    # Save results
    results_path = "results/evaluation_results.json"
    import os
    os.makedirs("results", exist_ok=True)
    # Convert to serializable format
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(i) for i in obj]
        return obj

    with open(results_path, "w") as f:
        json.dump(make_serializable(all_final_results), f, indent=2)
    print(f"\n💾 Results saved to {results_path}")

    print("\n✅ Pipeline complete!\n")


if __name__ == "__main__":
    main()
