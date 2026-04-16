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


SYSTEM_PROMPT = """You are an expert analyst specializing in propaganda detection, media bias analysis, and narrative framing in political news. 
Your primary task is to distinguish between the 'author's voice' (the journalist's framing) and 'quoted speech' (what actors in the news say).
You analyze articles with strict objectivity and provide structured, concise outputs. 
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
        use_critic: bool = True,
        top_k: int = 2,
        verbose: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.use_retrieval = use_retrieval
        self.use_critic = use_critic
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
        top_sim = retrieved[0][1] if retrieved else 0.0
        self._log(
            f"         Retrieved {len(retrieved)} examples "
            f"(top sim: {top_sim:.3f})"
        )
        return few_shot_block, retrieved

    # ─────────────────────────────────────────────
    # HOPS 1-6 (Multi-Hop Architecture + Critic)
    # ─────────────────────────────────────────────
    def hop1_ner(self, article: str) -> List[str]:
        self._log("  [Hop 1] 🧠 Extracting Entities (NER)...")
        prompt = f"Article:\n{article}\n\nExtract key entities (Persons, Organizations, Laws) that are central to the article. Note whether the AUTHOR of the article (not the quoted subjects) portrays them favorably, unfavorably, or neutrally.\nReturn exactly this JSON format: {{\"entities\": [\"Entity1 (Role): Author's portrayal\", \"Entity2...\"]}}"
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"entities": {"type": "array", "items": {"type": "string"}}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("entities", [])
        except Exception as e:
            self._log(f"  [Hop 1] ⚠️ JSON parse error or empty: {e}")
            return []

    def hop2_relations(self, article: str, entities: List[str]) -> List[str]:
        self._log("  [Hop 2] 🧠 Extracting Relations...")
        prompt = f"Article:\n{article}\n\nEntities: {entities}\n\nExtract key relationships and actions between entities. Distinguish between objective facts (e.g., 'A sued B') and authorial framing (e.g., 'A bravely fought against B').\nReturn exactly this JSON format: {{\"relations\": [\"rel1\", \"rel2\"]}}"
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"relations": {"type": "array", "items": {"type": "string"}}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("relations", [])
        except Exception as e:
            self._log(f"  [Hop 2] ⚠️ JSON parse error or empty: {e}")
            return []

    def hop3_framing(self, article: str, entities: List[str], relations: List[str]) -> str:
        self._log("  [Hop 3] 🧠 Determining Context Framing...")
        prompt = f"Article:\n{article}\n\nEntities: {entities}\nRelations: {relations}\n\nDetermine the ideological framing in 2-3 sentences. Focus strictly on the AUTHOR's tone, emphasis, lexical choices (adjectives/adverbs), and what information is highlighted or omitted. Do not confuse quotes from politicians with the author's own bias.\nReturn exactly this JSON format: {{\"framing\": \"your analysis\"}}"
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"framing": {"type": "string"}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("framing", "")
        except Exception as e:
            self._log(f"  [Hop 3] ⚠️ JSON parse error or empty: {e}")
            return ""

    def hop4_bias(self, article: str, framing: str, few_shot_block: str) -> str:
        self._log("  [Hop 4] 🧠 Classifying Bias (with Retrieval Novlety)...")
        note = f"\n[NOVELTY: Retrieved Similar Bias Examples]\n{few_shot_block}\n" if few_shot_block else ""
        prompt = f"""Article:\n{article}\n{note}
Framing Analysis: {framing}

IDEOLOGICAL BIAS DEFINITIONS AND CLASSIFICATION RULES:
- Neutral: Journalistic, objective reporting. States facts, events, and appropriately attributes quotes (e.g., 'Minister X stated Y') without the author endorsing those claims. Offers balanced coverage or straightforward, unembellished factual delivery. (CRITICAL RULE: Merely reporting on a government action or policy does NOT make an article Pro-Govt. Merely reporting on an opposition protest does NOT make it Pro-Opp).
- Pro-Govt: The author's voice actively defends, praises, or promotes the ruling government/policies. The author uses supportive adjectives for government actions, downplays criticism, or heavily relies on government sources as absolute "truth" while marginalizing opposition.
- Pro-Opp: The author's voice actively champions opposition, liberal, or activist stances. The author uses critical/attacking adjectives toward the ruling party, amplifies government failures, and legitimizes dissenting voices while treating government claims with skepticism.

Determine the BIAS based strictly on the author's tone and framing, not the events being reported.
Return exactly this JSON format: {{"bias": "BiasLabel"}} (Choose from: Pro-Govt, Pro-Opp, Neutral)"""
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"bias": {"type": "string", "enum": ["Pro-Govt", "Pro-Opp", "Neutral"]}}})
            
            # Make parsing more robust against case errors
            parsed = json.loads(re.sub(r"```json|```", "", res).strip())
            # Search for anything that looks like the predicted bias if the exact key is missing
            if "bias" in parsed: return parsed["bias"]
            if "BIAS" in parsed: return parsed["BIAS"]
            for v in parsed.values():
                if v in ["Pro-Govt", "Pro-Opp", "Neutral"]: return v
                
            return parsed.get("bias", "Neutral")
        except Exception as e:
            self._log(f"  [Hop 4] ⚠️ ERROR: Model output could not be parsed: {e}")
            # Try naive text matching if JSON completely fails
            res_str = str(res) if 'res' in locals() else ""
            if "Pro-Govt" in res_str: return "Pro-Govt"
            if "Pro-Opp" in res_str: return "Pro-Opp"
            return "Neutral"

    def hop5_narratives(self, article: str, event: str, bias: str) -> List[str]:
        self._log("  [Hop 5] 🧠 Classifying Narratives...")
        
        # Avoid short-circuiting on Neutral. Provide all possible event narratives.
        if bias == "Neutral":
            labels = get_narrative_labels(event, "Pro-Govt") + get_narrative_labels(event, "Pro-Opp")
        else:
            labels = get_narrative_labels(event, bias)
            
        if not labels:
            return []
            
        taxonomy_info = "\n".join([f" - {l}" for l in labels])
        
        prompt = f"""Article:\n{article}\n\nEvent: {event}\nPredicted Bias: {bias}\n
NARRATIVE TAXONOMY:
{taxonomy_info}

Choose 1-3 NARRATIVES exactly from the taxonomy list that are actively promoted by the article's framing. 
Consider if the narrative is just mentioned vs. actually pushed by the author. If none apply or it's just factual reporting, return an empty list.
Return exactly this JSON format: {{"narratives": ["narrative1", "narrative2"]}}"""
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"narratives": {"type": "array", "items": {"type": "string"}}}})
            return json.loads(re.sub(r"```json|```", "", res).strip()).get("narratives", [])
        except Exception as e:
            self._log(f"  [Hop 5] ⚠️ JSON parse error or empty: {e}")
            return []

    def hop6_critic(self, article: str, event: str, bias: str, narratives: List[str]) -> List[str]:
        self._log("  [Hop 6] 🔍 Self-Reflection Critic...")
        if not narratives:
            return []
            
        all_possible_narrs = []
        for b_type in ["Pro-Govt", "Pro-Opp"]:
            all_possible_narrs.extend(get_narrative_labels(event, b_type))
            
        prompt = f"""Article:\n{article}\n\nYou previously classified these narratives: {narratives}
Read the article again. Focus on the AUTHOR's framing, not quoted speech. Does the AUTHOR's framing actively promote these narratives? If yes, keep them. If it is a hallucination, merely objective facts, or only found in a quote, discard them.
Return the final verified narratives strictly matching the labels. Do not invent new narrative labels.
Return exactly this JSON format: {{"verified_narratives": ["verified_narrative1"]}}"""
        try:
            res = self.llm.generate(prompt, SYSTEM_PROMPT, response_format={"type": "object", "properties": {"verified_narratives": {"type": "array", "items": {"type": "string"}}}})
            raw_narrs = json.loads(re.sub(r"```json|```", "", res).strip()).get("verified_narratives", [])
            
            clean_narrs = []
            for raw in raw_narrs:
                raw_lower = str(raw).lower().strip()
                for valid in all_possible_narrs:
                    if raw_lower == valid.lower().strip() and valid not in clean_narrs:
                        clean_narrs.append(valid)
            return clean_narrs
        except Exception as e:
            self._log(f"  [Hop 6] ⚠️ Critic encountered error: {e}, falling back to unverified narratives.")
            return narratives # Fallback to hop 5 output

    # ─────────────────────────────────────────────
    # Main Pipeline Entry
    # ─────────────────────────────────────────────
    def classify(self, article: str, event: str) -> Dict:
        self._log(f"\n{'='*60}")
        self._log(f"🚀 FANTA Pipeline (Multi-Hop + Critic) | Event: {event}")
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

        # Multi-Hop Execution
        entities = self.hop1_ner(article)
        relations = self.hop2_relations(article, entities)
        framing = self.hop3_framing(article, entities, relations)
        bias = self.hop4_bias(article, framing, few_shot_block)
        narratives = self.hop5_narratives(article, event, bias)
        
        if self.use_critic:
            final_narratives = self.hop6_critic(article, event, bias, narratives)
        else:
            final_narratives = narratives
            
        if not final_narratives:
            final_narratives = ["No Narrative"]

        # Mapping to format evaluated by Evaluator.py
        results["hops"]["ner_coref"] = ", ".join(entities)
        results["hops"]["entity_relations"] = ", ".join(relations)
        results["hops"]["context_framing"] = framing
        results["hops"]["bias_raw"] = bias
        results["hops"]["narrative_raw"] = str(final_narratives)

        results["predicted_bias"] = bias
        results["predicted_narratives"] = final_narratives

        self._log(f"\n✅ Done! Bias={bias} | Narratives={final_narratives}")
        return results
