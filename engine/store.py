"""
engine/store.py — ChromaDB Vector Store

Persistent, embedded vector database with metadata filtering.
Stores document chunks and enables similarity search with source tracing.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "documents"
DEFAULT_PERSIST_DIR = ".chromadb"


class VectorStore:
    """ChromaDB-backed persistent vector store."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        persist_dir: str = DEFAULT_PERSIST_DIR,
    ):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self._client = None
        self._collection = None

    def load(self) -> None:
        import chromadb
        logger.info("Initializing ChromaDB at: %s", self.persist_dir)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB ready. Collection: %s (%d docs)",
                     self.collection_name, self._collection.count())

    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add document chunks to the store."""
        if self._collection is None:
            self.load()

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Added %d documents to store.", len(ids))

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 20,
        where: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Query the store for similar documents."""
        if self._collection is None:
            self.load()

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self._collection.count() or 1),
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        return results

    def count(self) -> int:
        if self._collection is None:
            self.load()
        return self._collection.count()

    def clear(self) -> None:
        """Delete all documents. Idempotent."""
        if self._client is None:
            self.load()
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Store cleared.")
        except Exception as e:
            logger.warning("Clear failed: %s", e)

    def list_sources(self) -> List[str]:
        """Return unique source files in the store."""
        if self._collection is None:
            self.load()
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])
        sources = set()
        for m in (all_meta.get("metadatas") or []):
            if m and "source_file" in m:
                sources.add(m["source_file"])
        return sorted(sources)
