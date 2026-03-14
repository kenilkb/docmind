"""
engine/pipeline.py — Full RAG Pipeline Orchestrator

Connects all engine modules into a single coherent pipeline:
  ingest (parse → chunk → embed → store)
  query  (embed query → retrieve → rerank → generate)
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

from engine.parser import DocumentParser
from engine.chunker import RecursiveChunker
from engine.embedder import Embedder
from engine.store import VectorStore
from engine.reranker import Reranker
from engine.generator import Generator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline with ingest and query modes."""

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_engine: str = "local",
        llm_model: str = "llama3",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        persist_dir: str = ".chromadb",
    ):
        self.parser = DocumentParser()
        self.chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = Embedder(model_name=embedding_model)
        self.store = VectorStore(persist_dir=persist_dir)
        self.reranker = Reranker()
        self.generator = Generator(engine=llm_engine, model=llm_model)

        self._loaded = False

    def load(self) -> None:
        """Load all models. Called once at startup."""
        if self._loaded:
            return
        logger.info("Loading RAG pipeline...")
        t0 = time.time()
        self.embedder.load()
        self.store.load()
        self.reranker.load()
        self.generator.load()
        self._loaded = True
        logger.info("Pipeline ready in %.1fs", time.time() - t0)

    def ingest(self, file_paths: List[str | Path]) -> Dict[str, int]:
        """
        Ingest documents into the vector store.

        Returns: dict with ingestion stats.
        """
        if not self._loaded:
            self.load()

        total_chunks = 0
        total_files = 0

        for fp in file_paths:
            path = Path(fp)
            if not path.exists():
                logger.warning("File not found: %s", fp)
                continue

            # Parse
            blocks = self.parser.parse(path)
            if not blocks:
                continue

            # Chunk
            chunks = self.chunker.chunk_blocks(blocks)
            if not chunks:
                continue

            # Embed
            texts = [c.text for c in chunks]
            vectors = self.embedder.encode(texts)

            # Generate unique IDs using content hash
            ids = []
            metadatas = []
            for i, chunk in enumerate(chunks):
                content_hash = hashlib.md5(
                    f"{chunk.source_file}:{chunk.chunk_index}:{chunk.text[:100]}".encode()
                ).hexdigest()
                ids.append(content_hash)
                metadatas.append({
                    "source_file": chunk.source_file,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "block_type": chunk.block_type,
                })

            # Store
            self.store.add_documents(
                ids=ids,
                embeddings=vectors.tolist(),
                documents=texts,
                metadatas=metadatas,
            )

            total_chunks += len(chunks)
            total_files += 1
            logger.info("Ingested %s: %d chunks", path.name, len(chunks))

        return {
            "files_ingested": total_files,
            "chunks_created": total_chunks,
            "total_in_store": self.store.count(),
        }

    def query(
        self,
        question: str,
        top_k: int = 5,
        retrieve_k: int = 20,
    ) -> Dict:
        """
        Ask a question against the ingested documents.

        Returns: dict with answer, sources, and timing.
        """
        if not self._loaded:
            self.load()

        if self.store.count() == 0:
            return {
                "answer": "No documents have been ingested yet. Please upload documents first.",
                "sources": [],
                "timing": {},
            }

        t0 = time.time()

        # 1. Embed query
        query_vec = self.embedder.encode_query(question)
        t_embed = time.time() - t0

        # 2. Retrieve top-K candidates
        results = self.store.query(
            query_embedding=query_vec.tolist(),
            n_results=retrieve_k,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        t_retrieve = time.time() - t0 - t_embed

        if not documents:
            return {
                "answer": "No relevant documents found for your question.",
                "sources": [],
                "timing": {"embed": t_embed, "retrieve": t_retrieve},
            }

        # 3. Rerank
        reranked = self.reranker.rerank(question, documents, top_k=top_k)
        t_rerank = time.time() - t0 - t_embed - t_retrieve

        # Build context chunks with metadata
        context_chunks = []
        sources = []
        for orig_idx, score, text in reranked:
            meta = metadatas[orig_idx] if orig_idx < len(metadatas) else {}
            context_chunks.append({
                "text": text,
                "source_file": meta.get("source_file", "unknown"),
                "page": meta.get("page", 0),
                "score": score,
            })
            sources.append({
                "file": meta.get("source_file", "unknown"),
                "page": meta.get("page", 0),
                "relevance": f"{score:.2f}",
            })

        # 4. Generate answer
        answer = self.generator.generate(question, context_chunks)
        t_generate = time.time() - t0 - t_embed - t_retrieve - t_rerank
        t_total = time.time() - t0

        return {
            "answer": answer,
            "sources": sources,
            "timing": {
                "embed_ms": round(t_embed * 1000),
                "retrieve_ms": round(t_retrieve * 1000),
                "rerank_ms": round(t_rerank * 1000),
                "generate_ms": round(t_generate * 1000),
                "total_ms": round(t_total * 1000),
            },
        }

    def get_stats(self) -> Dict:
        """Return current pipeline statistics."""
        return {
            "documents_in_store": self.store.count(),
            "sources": self.store.list_sources(),
            "embedding_model": self.embedder.model_name,
            "llm_engine": self.generator.engine,
            "llm_model": self.generator.model,
        }

    def clear_store(self) -> None:
        """Clear all ingested documents. Idempotent."""
        self.store.clear()
