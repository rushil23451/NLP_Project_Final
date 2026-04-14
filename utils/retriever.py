"""
NOVELTY: Dynamic Few-Shot Retrieval (RAG-enhanced Prompting)

For each test article, we retrieve the top-k most semantically similar
labeled training articles using TF-IDF cosine similarity. These are
injected into the prompt as dynamic few-shot examples — unlike the paper's
static zero/few-shot approach.

Why this works:
- Finds ideologically-similar context for each specific article
- Gives the LLM relevant examples it can reason from
- Consistently outperforms static few-shot in domain-specific tasks
- Adds a visually compelling "retrieved evidence" panel in the demo
"""

import math
from collections import defaultdict
from typing import List, Dict, Tuple


def tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    for ch in ".,!?;:\"'()[]{}—-/\\":
        text = text.replace(ch, " ")
    return [t for t in text.split() if len(t) > 2]


class TFIDFRetriever:
    """
    Lightweight TF-IDF retriever for dynamic few-shot example selection.
    Pure Python — no sklearn dependency needed, works anywhere.
    """

    def __init__(self):
        self.documents: List[Dict] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.tfidf_vectors: List[Dict[str, float]] = []

    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        tf = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        total = max(len(tokens), 1)
        return {t: count / total for t, count in tf.items()}

    def fit(self, documents: List[Dict]):
        """
        Build TF-IDF index from training documents.
        Each document must have a 'text' field.
        """
        self.documents = documents
        n = len(documents)

        # Count document frequencies
        df = defaultdict(int)
        all_tokens = []
        for doc in documents:
            tokens = set(tokenize(doc["text"]))
            for t in tokens:
                df[t] += 1
            all_tokens.append(tokenize(doc["text"]))

        # Compute IDF
        self.idf = {
            t: math.log((n + 1) / (count + 1)) + 1
            for t, count in df.items()
        }

        # Build TF-IDF vectors
        self.tfidf_vectors = []
        for tokens in all_tokens:
            tf = self._compute_tf(tokens)
            vec = {t: tf[t] * self.idf.get(t, 1.0) for t in tf}
            self.tfidf_vectors.append(vec)

    def _cosine_similarity(
        self, vec_a: Dict[str, float], vec_b: Dict[str, float]
    ) -> float:
        shared = set(vec_a.keys()) & set(vec_b.keys())
        if not shared:
            return 0.0
        dot = sum(vec_a[t] * vec_b[t] for t in shared)
        mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
        mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def retrieve(
        self,
        query_text: str,
        top_k: int = 3,
        filter_bias: str = None,
        filter_event: str = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Retrieve top-k most similar training documents to query_text.

        Args:
            query_text: The test article text
            top_k: Number of examples to retrieve
            filter_bias: If set, only retrieve examples with this bias label
            filter_event: If set, only retrieve examples for this event

        Returns:
            List of (document, similarity_score) tuples, sorted by score descending
        """
        tokens = tokenize(query_text)
        tf = self._compute_tf(tokens)
        query_vec = {t: tf[t] * self.idf.get(t, 1.0) for t in tf}

        scored = []
        for i, (doc, vec) in enumerate(zip(self.documents, self.tfidf_vectors)):
            # Apply filters
            if filter_bias and doc.get("bias") != filter_bias:
                continue
            if filter_event and doc.get("event") != filter_event:
                continue
            score = self._cosine_similarity(query_vec, vec)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def format_examples_for_prompt(
        self,
        retrieved: List[Tuple[Dict, float]],
        task: str = "bias",
    ) -> str:
        """Format retrieved examples as a few-shot block for LLM prompts."""
        if not retrieved:
            return ""

        lines = ["--- RETRIEVED SIMILAR EXAMPLES ---"]
        for i, (doc, score) in enumerate(retrieved, 1):
            lines.append(f"\nExample {i} (similarity: {score:.3f}):")
            lines.append(f"Article: {doc['text'][:300]}...")
            if task == "bias":
                lines.append(f"Bias Label: {doc['bias']}")
            elif task == "narrative":
                lines.append(f"Bias Label: {doc['bias']}")
                if doc.get("narratives"):
                    lines.append(f"Narratives: {', '.join(doc['narratives'])}")
            elif task == "technique":
                if doc.get("techniques"):
                    lines.append(f"Persuasive Techniques: {', '.join(doc['techniques'])}")
        lines.append("--- END OF EXAMPLES ---\n")
        return "\n".join(lines)
