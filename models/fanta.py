"""
FANTA: FinegrAined NarraTive ClAssification Framework
======================================================
Multi-hop reasoning pipeline for bias and narrative classification.

Original FANTA hops:
  Hop 1: NER + Coreference Resolution
  Hop 2: Entity-Relation Extraction
  Hop 3: Context Framing
  Hop 4: Article-Bias Classification
  Hop 5: Fine-Grained Narrative Classification

NOVELTY ADDED — Hop 0: Dynamic Few-Shot Retrieval
  Before any reasoning, retrieve the top-k most similar labeled
  training articles using TF-IDF similarity and inject them as
  dynamic few-shot examples. This replaces the paper's static
  zero/few-shot approach.
"""

import re
import json
from typing import Dict, List, Optional, Tuple

from utils.ollama_client import OllamaClient
from utils.retriever import TFIDFRetriever
from data.sample_data import NARRATIVE_TAXONOMY, get_narrative_labels


SYSTEM_PROMPT = """You are an expert analyst specializing in propaganda detection, 
media bias analysis, and narrative framing in Indian political news. 
You analyze articles with precision and provide structured, concise outputs.
Always follow the exact output format requested. Be analytical, not political."""


class FANTAPipeline:
    """
    FANTA pipeline with Dynamic Few-Shot Retrieval novelty.
    """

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
    # HOP 0 (NOVELTY): Dynamic Few-Shot Retrieval
    # ─────────────────────────────────────────────
    def hop0_retrieve_examples(
        self, article: str, event: str
    ) -> Tuple[str, List]:
        """
        NOVELTY: Retrieve top-k similar labeled training examples.
        Returns formatted few-shot block and raw retrieved docs.
        """
        if not self.use_retrieval:
            return "", []

        self._log("  [Hop 0] 🔍 Retrieving similar training examples...")
        retrieved = self.retriever.retrieve(
            article,
            top_k=self.top_k,
            filter_event=event if event else None,
        )
        few_shot_block = self.retriever.format_examples_for_prompt(
            retrieved, task="bias"
        )
        self._log(
            f"         Retrieved {len(retrieved)} examples "
            f"(top sim: {retrieved[0][1]:.3f if retrieved else 0:.3f})"
        )
        return few_shot_block, retrieved

    # ─────────────────────────────────────────────
    # HOP 1: NER + Coreference Resolution
    # ─────────────────────────────────────────────
    def hop1_ner_coref(self, article: str) -> str:
        """Extract named entities and resolve coreferences."""
        self._log("  [Hop 1] 🏷️  NER + Coreference Resolution...")
        prompt = f"""Analyze the following news article and extract:
1. Named Entities: List all PERSONS, ORGANIZATIONS, LAWS, LOCATIONS, and POLITICAL GROUPS
2. Coreference Chains: Link pronouns/aliases to their referent entities

Article:
\"\"\"{article}\"\"\"

Respond in this exact format:
PERSONS: [list key individuals]
ORGANIZATIONS: [list key organizations/parties]
LAWS/POLICIES: [list any laws, acts, policies mentioned]
LOCATIONS: [list key locations]
COREFERENCE_CHAINS: [e.g., "he/him → Person X", "the act → CAA"]"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        self._log(f"         Done. ({len(result.split())} words)")
        return result

    # ─────────────────────────────────────────────
    # HOP 2: Entity-Relation Extraction
    # ─────────────────────────────────────────────
    def hop2_entity_relations(self, article: str, ner_output: str) -> str:
        """Extract relationships between key entities."""
        self._log("  [Hop 2] 🔗 Entity-Relation Extraction...")
        prompt = f"""Given the article and entity list below, extract key ENTITY-RELATION-ENTITY triples.
Focus on: supports, opposes, blames, defends, victimizes, legitimizes, delegitimizes.

Article:
\"\"\"{article}\"\"\"

Entities identified:
{ner_output}

List up to 5 most important entity-relation triples in format:
[Entity A] → [Relation] → [Entity B]
Example: [Government] → [defends] → [CAA]
Example: [Opposition] → [blames] → [Government]"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        self._log(f"         Done. ({len(result.split())} words)")
        return result

    # ─────────────────────────────────────────────
    # HOP 3: Context Framing
    # ─────────────────────────────────────────────
    def hop3_context_framing(
        self, article: str, ner_output: str, relations: str
    ) -> str:
        """Determine ideological framing patterns."""
        self._log("  [Hop 3] 🖼️  Context Framing Analysis...")
        prompt = f"""Analyze how different actors and institutions are framed ideologically in this article.
Consider: tone, emphasis, moral positioning, who is portrayed positively vs negatively,
what is legitimized vs delegitimized, and what emotional valence is attached to each entity.

Article:
\"\"\"{article}\"\"\"

Entities: {ner_output[:500]}
Relations: {relations}

Describe the FRAMING in 3-5 sentences. Focus on:
- Which side (government/opposition/protesters) is framed favorably?  
- What tone is used (moral outrage, celebration, suspicion, sympathy)?
- Are any groups portrayed as victims, heroes, villains, or threats?
- What is the dominant communicative intent (legitimize, delegitimize, vilify, glorify)?"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        self._log(f"         Done. ({len(result.split())} words)")
        return result

    # ─────────────────────────────────────────────
    # HOP 4: Article-Bias Classification
    # ─────────────────────────────────────────────
    def hop4_bias_classification(
        self,
        article: str,
        framing: str,
        few_shot_block: str = "",
    ) -> str:
        """Classify article bias using context framing + retrieved examples."""
        self._log("  [Hop 4] ⚖️  Article-Bias Classification...")

        retrieval_note = ""
        if few_shot_block and self.use_retrieval:
            retrieval_note = f"""
[NOVELTY: Retrieved Similar Examples for Reference]
{few_shot_block}
Use these examples to calibrate your classification.
"""

        prompt = f"""Based on the article and its framing analysis, classify the IDEOLOGICAL BIAS.

Labels:
- Pro-Govt: Article aligns with government/nationalist/conservative perspective
- Pro-Opp: Article aligns with opposition/liberal/activist perspective questioning govt
- Neutral: Balanced factual reporting without ideological lean

Article:
\"\"\"{article}\"\"\"

Framing Analysis:
{framing}
{retrieval_note}
Respond with EXACTLY one of: Pro-Govt | Pro-Opp | Neutral
Then on the next line, give a 1-sentence justification.

FORMAT:
BIAS: <label>
REASON: <one sentence>"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        bias = self._parse_label(result, "BIAS:", ["Pro-Govt", "Pro-Opp", "Neutral"])
        self._log(f"         Predicted Bias: {bias}")
        return result, bias

    # ─────────────────────────────────────────────
    # HOP 5: Fine-Grained Narrative Classification
    # ─────────────────────────────────────────────
    def hop5_narrative_classification(
        self,
        article: str,
        framing: str,
        bias: str,
        event: str,
        retrieved: List,
    ) -> Tuple[str, List[str]]:
        """Classify fine-grained narrative using bias-restricted taxonomy."""
        self._log("  [Hop 5] 📖 Fine-Grained Narrative Classification...")

        if bias == "Neutral":
            self._log("         Skipped (Neutral article has no narrative)")
            return "Neutral article — no narrative classification", []

        narrative_labels = get_narrative_labels(event, bias)
        if not narrative_labels:
            return "No narrative labels available for this event/bias", []

        # Build narrative few-shot block from retrieved examples
        narrative_examples = ""
        if self.use_retrieval and retrieved:
            narrative_examples = self.retriever.format_examples_for_prompt(
                retrieved, task="narrative"
            )

        labels_str = "\n".join(
            f"  {i+1}. {label}" for i, label in enumerate(narrative_labels)
        )
        prompt = f"""The following article has been classified as {bias} regarding the {event} event.
Your task is to identify the DOMINANT NARRATIVE FRAME(S) from the taxonomy below.

NARRATIVE TAXONOMY ({bias} - {event}):
{labels_str}

Article:
\"\"\"{article}\"\"\"

Framing Context:
{framing}
{narrative_examples if self.use_retrieval else ''}
Guidelines:
- Select 1-3 narrative labels that best describe the article's dominant storyline
- Look for: legitimization (justifying one side) or delegitimization (attacking the other side)
- Base it on the overall framing, not isolated quotes

Respond in FORMAT:
NARRATIVES: [Label 1], [Label 2] (use exact label names from the taxonomy above)
REASONING: <2 sentences explaining your choice>"""

        result = self.llm.generate(prompt, SYSTEM_PROMPT)
        narratives = self._parse_narratives(result, narrative_labels)
        self._log(f"         Predicted Narratives: {narratives}")
        return result, narratives

    # ─────────────────────────────────────────────
    # Main Pipeline Entry
    # ─────────────────────────────────────────────
    def classify(self, article: str, event: str) -> Dict:
        """
        Run the full FANTA pipeline on a single article.

        Args:
            article: Raw article text
            event: "CAA" or "Farmers"

        Returns:
            Dictionary with all hop outputs and final predictions
        """
        self._log(f"\n{'='*60}")
        self._log(f"🚀 FANTA Pipeline | Event: {event}")
        self._log(f"{'='*60}")
        self._log(f"Article preview: {article[:120]}...")

        results = {"article": article, "event": event, "hops": {}}

        # Hop 0: Dynamic Retrieval (NOVELTY)
        few_shot_block, retrieved = self.hop0_retrieve_examples(article, event)
        results["hops"]["retrieval"] = {
            "retrieved_count": len(retrieved),
            "retrieved_examples": [
                {
                    "text": d["text"][:200],
                    "bias": d["bias"],
                    "narratives": d.get("narratives", []),
                    "similarity": round(score, 3),
                }
                for d, score in retrieved
            ],
        }

        # Hop 1: NER + Coreference
        ner_output = self.hop1_ner_coref(article)
        results["hops"]["ner_coref"] = ner_output

        # Hop 2: Entity Relations
        relations = self.hop2_entity_relations(article, ner_output)
        results["hops"]["entity_relations"] = relations

        # Hop 3: Context Framing
        framing = self.hop3_context_framing(article, ner_output, relations)
        results["hops"]["context_framing"] = framing

        # Hop 4: Bias Classification
        bias_raw, bias = self.hop4_bias_classification(
            article, framing, few_shot_block
        )
        results["hops"]["bias_raw"] = bias_raw
        results["predicted_bias"] = bias

        # Hop 5: Narrative Classification
        narrative_raw, narratives = self.hop5_narrative_classification(
            article, framing, bias, event, retrieved
        )
        results["hops"]["narrative_raw"] = narrative_raw
        results["predicted_narratives"] = narratives

        self._log(f"\n✅ Done! Bias={bias} | Narratives={narratives}")
        return results

    # ─────────────────────────────────────────────
    # Parsing helpers
    # ─────────────────────────────────────────────
    def _parse_label(self, text: str, prefix: str, valid_labels: List[str]) -> str:
        """Extract a classification label from LLM output."""
        for line in text.split("\n"):
            if prefix.lower() in line.lower():
                for label in valid_labels:
                    if label.lower() in line.lower():
                        return label
        # Fallback: search entire text
        for label in valid_labels:
            if label.lower() in text.lower():
                return label
        return "Neutral"

    def _parse_narratives(self, text: str, valid_labels: List[str]) -> List[str]:
        """Extract narrative labels from LLM output."""
        found = []
        # Look for NARRATIVES: line
        for line in text.split("\n"):
            if "narratives:" in line.lower():
                for label in valid_labels:
                    if label.lower() in line.lower():
                        found.append(label)

        # Fallback: scan entire text
        if not found:
            for label in valid_labels:
                if label.lower() in text.lower():
                    found.append(label)

        return list(dict.fromkeys(found))  # deduplicate preserving order
