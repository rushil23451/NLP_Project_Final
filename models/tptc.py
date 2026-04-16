"""
TPTC: Two-stage Persuasion Technique Classification
====================================================
Stage 1: Classify into 7 coarse-grained persuasion categories + extract spans
Stage 2: Map each coarse category to fine-grained techniques

Also integrates the Dynamic Few-Shot Retrieval novelty in Stage 1
for improved coarse-to-fine mapping.
"""

import re
import json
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
    # HOPS 1-3 (Two-Stage Architecture + Critic)
    # ─────────────────────────────────────────────
    def hop1_coarse(self, article: str, retrieved_examples: str) -> List[str]:
        self._log("  [Hop 1] 🔬 Classifying Coarse Categories...")
        coarse_list = list(COARSE_TECHNIQUES.keys())
        
        note = f"\n[NOVELTY: Retrieved Similar Examples]\n{retrieved_examples}\n" if self.use_retrieval and retrieved_examples else ""
        prompt = f"""Article:\n{article}\n{note}
COARSE CATEGORIES:
{coarse_list}

Identify 0-4 COARSE CATEGORIES present in the article from the list above. If the article is purely factual or lacks manipulative logic, return an empty array.
Return exactly this JSON format: {{"coarse_categories": ["cat1", "cat2"]}}"""
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"coarse_categories": {"type": "array", "items": {"type": "string"}}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("coarse_categories", [])
        except Exception as e:
            self._log(f"  [Hop 1] ⚠️ JSON parse error or empty: {e}")
            return []

    def hop2_fine(self, article: str, coarse_categories: List[str]) -> List[str]:
        self._log("  [Hop 2] 🔬 Classifying Fine Techniques...")
        if not coarse_categories:
            return []
            
        taxonomy_info = ""
        for c in coarse_categories:
            if c in COARSE_TECHNIQUES:
                taxonomy_info += f"\n{c}:\n" + "\n".join([f" - {t}" for t in COARSE_TECHNIQUES[c]])
                
        prompt = f"""Article:\n{article}\n
Detected Coarse Categories: {coarse_categories}

FINE TECHNIQUES TAXONOMY for these categories:
{taxonomy_info}

Identify the specific FINE TECHNIQUES from the taxonomy above that appear in the article. Extract 1-5 techniques.
Return exactly this JSON format: {{"fine_techniques": ["tech1", "tech2"]}}"""
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"fine_techniques": {"type": "array", "items": {"type": "string"}}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("fine_techniques", [])
        except Exception as e:
            self._log(f"  [Hop 2] ⚠️ JSON parse error or empty: {e}")
            return []

    def hop3_critic(self, article: str, fine_techniques: List[str]) -> List[str]:
        self._log("  [Hop 3] 🔍 Self-Reflection Critic...")
        if not fine_techniques:
            return []
            
        all_possible_techs = []
        for fines in COARSE_TECHNIQUES.values():
            all_possible_techs.extend(fines)
            
        prompt = f"""Article:\n{article}\n
You previously identified these propaganda techniques: {fine_techniques}

Verify each technique. Does the text contain explicitly manipulative logic for it? If it is just factual reporting, discard it.
Return the final verified techniques strictly matching the list names.
Return exactly this JSON format: {{"verified_techniques": ["verified_tech1"]}}"""
        
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"verified_techniques": {"type": "array", "items": {"type": "string"}}}})
            raw_techs = json.loads(re.sub(r"```json|```", "", res).strip()).get("verified_techniques", [])
            
            final_techniques = []
            for raw in raw_techs:
                for valid in all_possible_techs:
                    if valid.lower() in str(raw).lower() and valid not in final_techniques:
                        final_techniques.append(valid)
            return final_techniques
        except Exception as e:
            self._log(f"  [Hop 3] ⚠️ JSON parse error or empty: {e}")
            return fine_techniques

    # ─────────────────────────────────────────────
    # Main Pipeline Entry
    # ─────────────────────────────────────────────
    def classify(self, article: str) -> Dict:
        """
        Run full TPTC pipeline on a single article using the new Multi-Hop architecture.
        """
        self._log(f"\n{'='*60}")
        self._log("🔍 TPTC Pipeline (Two-Stage + Critic)")
        self._log(f"{'='*60}")

        results = {"article": article, "hops": {}}

        # Novelty: Retrieve similar annotated examples
        retrieved_examples = ""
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

        results["hops"]["retrieval"] = {"retrieved_examples": retrieved_raw}

        # Multi-Hop Execution
        coarse_cats = self.hop1_coarse(article, retrieved_examples)
        fine_techs = self.hop2_fine(article, coarse_cats)
        final_techs = self.hop3_critic(article, fine_techs)

        results["hops"]["coarse_categories"] = str(coarse_cats)
        results["hops"]["fine_techniques_raw"] = str(fine_techs)
        results["predicted_techniques"] = final_techs

        self._log(f"\n✅ Done! Techniques={final_techs}")
        return results
