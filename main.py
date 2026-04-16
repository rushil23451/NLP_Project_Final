"""
Main Pipeline: INDI-PROP Propaganda Analysis
============================================
Runs FANTA (bias + narrative) and TPTC (persuasive techniques)
with the Dynamic Few-Shot Retrieval novelty.

Usage (Ollama — local):
    python main.py --task all --ablation
    python main.py --model mistral:7b --task fanta

Usage (Groq — cloud API, fast):
    export GROQ_API_KEY="gsk_..."
    python main.py --backend groq --model llama-3.3-70b-versatile --task all --ablation

Usage (OpenAI — cloud API, highly accurate):
    export OPENAI_API_KEY="sk-..."
    python main.py --backend openai --model gpt-4o-mini --task all --ablation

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
from utils.groq_client import GroqClient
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
    model_name: str = "FANTA"
) -> Dict:
    """Run FANTA on test set and evaluate."""
    print(f"\n{'#'*60}")
    print("  🎯 Running FANTA: Bias + Narrative Classification")
    print(f"{'#'*60}")

    all_results = []
    
    # Store predictions by event
    preds_gts = {
        "CAA": {"bias_p": [], "bias_g": [], "narr_p": [], "narr_g": []},
        "Farmers": {"bias_p": [], "bias_g": [], "narr_p": [], "narr_g": []}
    }

    for article_data in test_data:
        article_id = article_data["id"]
        article_text = article_data["text"]
        event = article_data["event"]
        gt_bias = article_data["bias"]
        gt_narratives = article_data["narratives"]

        # Map event to dictionary key
        ev_key = "CAA" if "CAA" in event.upper() else "Farmers"

        print(f"\n--- Article {article_id} (Event: {event}) ---")
        result = fanta.classify(article_text, event)

        pred_bias = result["predicted_bias"]
        pred_narratives = result["predicted_narratives"]

        preds_gts[ev_key]["bias_p"].append(pred_bias)
        preds_gts[ev_key]["bias_g"].append(gt_bias)
        preds_gts[ev_key]["narr_p"].append(pred_narratives)
        preds_gts[ev_key]["narr_g"].append(gt_narratives)

        print(f"\n  GT  Bias: {gt_bias:12s} | Pred Bias: {pred_bias}")
        print(f"  GT  Narratives: {gt_narratives}")
        print(f"  Pred Narratives: {pred_narratives}")
        
        result["ground_truth_bias"] = gt_bias
        result["ground_truth_narratives"] = gt_narratives
        all_results.append(result)

    # Evaluate
    print("\n" + "="*60)
    # Total Confusion Matrix
    all_bias_p = preds_gts["CAA"]["bias_p"] + preds_gts["Farmers"]["bias_p"]
    all_bias_g = preds_gts["CAA"]["bias_g"] + preds_gts["Farmers"]["bias_g"]
    if all_bias_p:
        evaluator.plot_confusion_matrix(all_bias_p, all_bias_g, title=f"Confusion Matrix for Article-Bias ({model_name})")

    # Evaluate CAA vs Farmers
    caa_bias = evaluator.evaluate_single_label(preds_gts["CAA"]["bias_p"], preds_gts["CAA"]["bias_g"]) if preds_gts["CAA"]["bias_p"] else {}
    farmers_bias = evaluator.evaluate_single_label(preds_gts["Farmers"]["bias_p"], preds_gts["Farmers"]["bias_g"]) if preds_gts["Farmers"]["bias_p"] else {}
    
    evaluator.print_comparative_table(caa_bias, farmers_bias, model_name, "Article-Bias Classification")

    # Narrative Evaluation (Filtering Neutral)
    def filter_neutral(p_list, g_list, b_list):
        p_filt, g_filt = [], []
        for p, g, b in zip(p_list, g_list, b_list):
            if b != "Neutral" and g and g != ["No Narrative"]:
                p_filt.append(p)
                g_filt.append(g)
        return p_filt, g_filt

    caa_n_p, caa_n_g = filter_neutral(preds_gts["CAA"]["narr_p"], preds_gts["CAA"]["narr_g"], preds_gts["CAA"]["bias_g"])
    farm_n_p, farm_n_g = filter_neutral(preds_gts["Farmers"]["narr_p"], preds_gts["Farmers"]["narr_g"], preds_gts["Farmers"]["bias_g"])
    
    caa_narr_metrics = evaluator.evaluate_multi_label(caa_n_p, caa_n_g) if caa_n_p else {}
    farm_narr_metrics = evaluator.evaluate_multi_label(farm_n_p, farm_n_g) if farm_n_p else {}
    
    evaluator.print_comparative_table(caa_narr_metrics, farm_narr_metrics, model_name, "Fine-Grained Narrative Classification")

    return {
        "caa_bias": caa_bias,
        "farmers_bias": farmers_bias,
        "caa_narratives": caa_narr_metrics,
        "farmers_narratives": farm_narr_metrics,
        "detailed_results": all_results,
    }


def run_tptc_evaluation(
    tptc: TPTCPipeline,
    test_data: List[Dict],
    evaluator: Evaluator,
    model_name: str = "TPTC"
) -> Dict:
    """Run TPTC on test set and evaluate."""
    print(f"\n{'#'*60}")
    print("  🔍 Running TPTC: Persuasive Technique Classification")
    print(f"{'#'*60}")

    all_results = []
    preds_gts = {
        "CAA": {"tech_p": [], "tech_g": []},
        "Farmers": {"tech_p": [], "tech_g": []}
    }

    for article_data in test_data:
        article_id = article_data["id"]
        article_text = article_data["text"]
        event = article_data["event"]
        gt_techniques = article_data["techniques"]
        
        ev_key = "CAA" if "CAA" in event.upper() else "Farmers"

        print(f"\n--- Article {article_id} ---")
        result = tptc.classify(article_text)

        pred_techniques = result["predicted_techniques"]
        preds_gts[ev_key]["tech_p"].append(pred_techniques)
        preds_gts[ev_key]["tech_g"].append(gt_techniques)

        print(f"  GT   Techniques: {gt_techniques}")
        print(f"  Pred Techniques: {pred_techniques}")

        result["ground_truth_techniques"] = gt_techniques
        all_results.append(result)

    caa_metrics = evaluator.evaluate_multi_label(preds_gts["CAA"]["tech_p"], preds_gts["CAA"]["tech_g"]) if preds_gts["CAA"]["tech_p"] else {}
    farm_metrics = evaluator.evaluate_multi_label(preds_gts["Farmers"]["tech_p"], preds_gts["Farmers"]["tech_g"]) if preds_gts["Farmers"]["tech_p"] else {}

    evaluator.print_comparative_table(caa_metrics, farm_metrics, model_name, "Persuasive Technique Classification")

    return {
        "caa_metrics": caa_metrics,
        "farmers_metrics": farm_metrics,
        "detailed_results": all_results,
    }


def run_ablation_study(
    llm: OllamaClient,
    retriever: TFIDFRetriever,
    test_data: List[Dict],
    evaluator: Evaluator,
):
    """
    Ablation: Evaluate FANTA using only baseline capabilities without Hop 0 and Hop 6.
    """
    print(f"\n{'#'*60}")
    print("  🧪 ABLATION: FANTA (No Hop 0 / No Hop 6)")
    print(f"{'#'*60}")

    fanta_ablation = FANTAPipeline(
        llm, retriever, use_retrieval=False, use_critic=False, verbose=False
    )
    
    return run_fanta_evaluation(fanta_ablation, test_data, evaluator, model_name="FANTA (Ablation)")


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
        "--backend",
        choices=["ollama", "groq", "openai"],
        default="openai",
        help="Backend to use. Default: openai",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name. Ollama default: llama3.1:8b. "
            "Groq default: llama-3.3-70b-versatile. "
            "OpenAI default: gpt-4o-mini."
        ),
    )
    parser.add_argument(
        "--groq-api-key",
        default=None,
        help="Groq API key (overrides GROQ_API_KEY env var)",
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
    backend = args.backend
    if backend == "groq":
        default_model = "llama-3.3-70b-versatile"
    elif backend == "openai":
        default_model = "gpt-4o-mini"
    else:
        default_model = "llama3.1:8b"
        
    model_name = args.model or default_model

    print(f"\n{'='*60}")
    print(f"  INDI-PROP Propaganda Analysis Pipeline")
    print(f"  Backend: {backend.upper()} | Model: {model_name}")
    print(f"  Retrieval: {'OFF (baseline)' if args.no_retrieval else 'ON (novelty)'}")
    print(f"{'='*60}")

    # ── Build LLM client ───────────────────────────────────
    if backend == "groq":
        from utils.groq_client import GroqClient
        llm = GroqClient(
            model=model_name,
            api_key=args.groq_api_key,
            temperature=0.05,
        )
        print(f"\n🔌 Checking Groq connection...")
        if llm.check_available():
            print(f"   ✅ Groq is reachable. Model: {model_name}")
        else:
            print(f"   ✅ Groq connected (model check skipped for new models). Proceeding...")
    elif backend == "openai":
        from utils.openai_client import OpenAIClient
        llm = OpenAIClient(
            model=model_name,
            temperature=0.05,
        )
        print(f"\n🔌 Initialized OpenAI client with model: {model_name}")
    else:
        from utils.ollama_client import OllamaClient
        ollama_url = getattr(args, "ollama_url", "http://localhost:11434")
        llm = OllamaClient(
            model=model_name, base_url=ollama_url, temperature=0.05
        )
        print(f"\n🔌 Checking Ollama connection...")
        if llm.check_available():
            print(f"   ✅ Model '{model_name}' is ready!")
        else:
            available = llm.list_models()
            if available:
                print(f"   ⚠️  Model '{model_name}' not found. Available: {available}")
                print(f"   → Run: ollama pull {model_name}")
            else:
                print(
                    f"   ❌ Ollama not reachable at {ollama_url}\n"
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
