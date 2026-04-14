"""
TPTC: Two-stage Persuasion Technique Classification
====================================================
Stage 1: Classify into 7 coarse-grained persuasion categories + extract spans
Stage 2: Map each coarse category to fine-grained techniques

Also integrates the Dynamic Few-Shot Retrieval novelty in Stage 1
for improved coarse-to-fine mapping.
"""

import re
from typing import Dict, List, Tuple

from utils.ollama_client import OllamaClient
from utils.retriever import TFIDFRetriever
from data.sample_data import COARSE_TECHNIQUES


SYSTEM_PROMPT = """You are an expert at detecting propaganda and persuasive techniques 
in news articles. You identify specific linguistic patterns of manipulation with precision.
Always follow the exact output format requested."""


class TPTCPipeline:
    """Two-stage Persuasion Technique Classification with retrieval augmentation."""

    def __init__(
        self,
        llm: OllamaClient,
        retriever: TFIDFRetriever,
        use_retrieval: bool = True,
        top_k: int = 2,
        verbose: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.use_retrieval = use_retrieval
        self.top_k = top_k
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    # ─────────────────────────────────────────────
    # STAGE 1: Coarse-Grained Classification
    # ─────────────────────────────────────────────
    def stage1_coarse_classification(
        self, article: str, retrieved_examples: str = ""
    ) -> Tuple[str, List[str]]:
        """
        Classify article into coarse persuasion categories.
        Returns raw output and list of detected coarse categories.
        """
        self._log("  [Stage 1] 🎯 Coarse Persuasion Classification...")

        coarse_labels = list(COARSE_TECHNIQUES.keys())
        labels_str = "\n".join(f"  - {label}" for label in coarse_labels)

        retrieval_block = ""
        if self.use_retrieval and retrieved_examples:
            retrieval_block = f"""
[Retrieved Similar Examples with Technique Labels]
{retrieved_examples}
"""

        prompt = f"""Analyze the following article for persuasion techniques.
First, identify which COARSE PERSUASION CATEGORIES are present.

COARSE CATEGORIES:
{labels_str}

Category Definitions:
- G1: Emotional Manipulation — Appeals to fear, pride, or strong emotions
- G2: Distraction and Misdirection — Changing topic, irrelevant analogies
- G3: Simplistic Thinking — Oversimplification, false dichotomies
- G4: Attack and Defamation — Direct attacks on credibility or character
- G5: Manipulation through Popularity — Authority figures, bandwagon
- G6: Misrepresentation and Distortion — Strawman arguments, exaggeration
- G7: Undermining Trust — Creating doubt, vagueness, obfuscation
{retrieval_block}
Article:
\"\"\"{article}\"\"\"

List ALL coarse categories present (1-4 expected). For each, quote the SHORT TEXT SPAN that triggered it.

FORMAT:
COARSE_CATEGORIES: [G1: Emotional Manipulation], [G3: Simplistic Thinking] (example)
SPANS:
G1: "exact short span from article"
G3: "exact short span from article"
"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        coarse_cats = self._parse_coarse_categories(result, coarse_labels)
        self._log(f"         Detected {len(coarse_cats)} coarse categories: {coarse_cats}")
        return result, coarse_cats

    # ─────────────────────────────────────────────
    # STAGE 2: Fine-Grained Classification
    # ─────────────────────────────────────────────
    def stage2_fine_classification(
        self, article: str, coarse_categories: List[str]
    ) -> Tuple[str, List[str]]:
        """
        For each detected coarse category, identify fine-grained techniques.
        Only considers techniques within the relevant coarse category subset.
        """
        self._log("  [Stage 2] 🔬 Fine-Grained Technique Classification...")

        if not coarse_categories:
            return "No coarse categories detected", []

        # Build targeted fine-grained label list
        candidate_techniques = []
        for cat in coarse_categories:
            candidate_techniques.extend(COARSE_TECHNIQUES.get(cat, []))
        candidate_techniques = list(dict.fromkeys(candidate_techniques))  # dedup

        if not candidate_techniques:
            return "No candidate techniques found", []

        techniques_str = "\n".join(
            f"  {i+1}. {tech}" for i, tech in enumerate(candidate_techniques)
        )

        prompt = f"""You previously identified these coarse persuasion categories in the article:
{', '.join(coarse_categories)}

Now identify the SPECIFIC fine-grained techniques from this narrowed list:
{techniques_str}

Article:
\"\"\"{article}\"\"\"

For each technique detected, briefly explain WHY with a quote from the article.

FORMAT:
TECHNIQUES: [Technique Name 1], [Technique Name 2], ...
EVIDENCE:
- Technique Name 1: "quote" — explanation
- Technique Name 2: "quote" — explanation"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        fine_techniques = self._parse_fine_techniques(result, candidate_techniques)
        self._log(f"         Detected techniques: {fine_techniques}")
        return result, fine_techniques

    # ─────────────────────────────────────────────
    # Main Pipeline Entry
    # ─────────────────────────────────────────────
    def classify(self, article: str) -> Dict:
        """
        Run full TPTC pipeline on a single article.

        Args:
            article: Raw article text

        Returns:
            Dictionary with stage outputs and final technique predictions
        """
        self._log(f"\n{'='*60}")
        self._log("🔍 TPTC Pipeline — Persuasive Technique Classification")
        self._log(f"{'='*60}")

        results = {"article": article, "stages": {}}

        # Retrieve examples for technique few-shot
        retrieved_examples = ""
        retrieved_raw = []
        if self.use_retrieval:
            self._log("  [Hop 0] 🔍 Retrieving similar examples for techniques...")
            retrieved = self.retriever.retrieve(article, top_k=self.top_k)
            retrieved_raw = [
                {
                    "text": d["text"][:200],
                    "techniques": d.get("techniques", []),
                    "similarity": round(score, 3),
                }
                for d, score in retrieved
            ]
            retrieved_examples = self.retriever.format_examples_for_prompt(
                retrieved, task="technique"
            )

        results["stages"]["retrieval"] = {"retrieved_examples": retrieved_raw}

        # Stage 1: Coarse classification
        coarse_raw, coarse_cats = self.stage1_coarse_classification(
            article, retrieved_examples
        )
        results["stages"]["coarse"] = {
            "raw_output": coarse_raw,
            "detected_categories": coarse_cats,
        }

        # Stage 2: Fine-grained classification
        fine_raw, fine_techniques = self.stage2_fine_classification(
            article, coarse_cats
        )
        results["stages"]["fine"] = {
            "raw_output": fine_raw,
            "detected_techniques": fine_techniques,
        }

        results["predicted_techniques"] = fine_techniques
        self._log(f"\n✅ Done! Techniques={fine_techniques}")
        return results

    # ─────────────────────────────────────────────
    # Parsing helpers
    # ─────────────────────────────────────────────
    def _parse_coarse_categories(
        self, text: str, valid_labels: List[str]
    ) -> List[str]:
        found = []
        for label in valid_labels:
            if label.lower() in text.lower():
                found.append(label)
        return found

    def _parse_fine_techniques(
        self, text: str, candidate_techniques: List[str]
    ) -> List[str]:
        found = []
        # Check TECHNIQUES: line first
        for line in text.split("\n"):
            if "techniques:" in line.lower():
                for tech in candidate_techniques:
                    if tech.lower() in line.lower():
                        found.append(tech)

        # Fallback: search entire text
        if not found:
            for tech in candidate_techniques:
                if tech.lower() in text.lower():
                    found.append(tech)

        return list(dict.fromkeys(found))
