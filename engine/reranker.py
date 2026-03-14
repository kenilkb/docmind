"""
engine/reranker.py — Cross-Encoder Reranker

Reranks retrieved candidates using ms-marco-MiniLM-L6-v2 for
a ~35% precision boost (per MTEB benchmarks).

Degrades gracefully: if the model isn't available, returns
candidates in original order without failing.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:
    """Cross-encoder reranker for precision improvement."""

    def __init__(self, model_name: str = DEFAULT_RERANKER):
        self.model_name = model_name
        self._model = None
        self._available = True

    def load(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, max_length=512)
            logger.info("Reranker ready.")
        except Exception as e:
            logger.warning("Reranker unavailable (%s). Falling back to no reranking.", e)
            self._available = False

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[Tuple[int, float, str]]:
        """
        Rerank documents by relevance to query.

        Returns: List of (original_index, score, text) sorted by score descending.
        """
        if not documents:
            return []

        if not self._available:
            # Graceful degradation — return in original order
            return [(i, 1.0, doc) for i, doc in enumerate(documents[:top_k])]

        if self._model is None:
            self.load()
            if not self._available:
                return [(i, 1.0, doc) for i, doc in enumerate(documents[:top_k])]

        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)

        ranked = sorted(
            [(i, float(scores[i]), documents[i]) for i in range(len(documents))],
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:top_k]
