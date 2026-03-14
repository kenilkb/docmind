"""
engine/embedder.py — Sentence-Transformer Embedding Engine

Encodes text chunks into dense vectors using sentence-transformers.
Default model: all-MiniLM-L6-v2 (80MB, 14k docs/s, proven MTEB scores).
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Encode text chunks into dense vectors."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        logger.info("Embedding model ready.")

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Batch-encode texts into vectors."""
        if self._model is None:
            self.load()
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.array(vectors)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query."""
        if self._model is None:
            self.load()
        return self._model.encode(
            [query],
            normalize_embeddings=True,
        )[0]

    @property
    def dimension(self) -> int:
        if self._model is None:
            self.load()
        return self._model.get_sentence_embedding_dimension()
