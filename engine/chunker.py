"""
engine/chunker.py — Recursive Semantic Chunker

Splits parsed document blocks into overlapping chunks suitable for
embedding.  Uses recursive character splitting with paragraph →
sentence → word boundaries.

Based on: ACL paper on Recursive Semantic Chunking, which outperforms
fixed-size, sentence-based, and naive recursive strategies.
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import List

from engine.parser import ParsedBlock

logger = logging.getLogger(__name__)

# Separator hierarchy (paragraph → sentence → word)
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


@dataclass
class Chunk:
    """A single chunk ready for embedding."""
    text: str
    source_file: str
    page: int = 0
    chunk_index: int = 0
    block_type: str = "text"
    metadata: dict = field(default_factory=dict)


class RecursiveChunker:
    """Recursive character text splitter with overlap."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_blocks(self, blocks: List[ParsedBlock]) -> List[Chunk]:
        """Chunk all parsed blocks."""
        chunks: List[Chunk] = []
        idx = 0
        for block in blocks:
            text = block.text.strip()
            if not text:
                continue

            parts = self._split_recursive(text, SEPARATORS)

            for part in parts:
                chunks.append(Chunk(
                    text=part,
                    source_file=block.source_file,
                    page=block.page,
                    chunk_index=idx,
                    block_type=block.block_type,
                    metadata=block.metadata,
                ))
                idx += 1

        logger.info("Chunked %d blocks into %d chunks", len(blocks), len(chunks))
        return chunks

    def _split_recursive(self, text: str, separators: list) -> List[str]:
        """Recursively split text using separator hierarchy."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # Find the best separator that exists in the text
        sep = ""
        for s in separators:
            if s in text:
                sep = s
                break

        if not sep:
            # No separator found — hard split by character
            return self._hard_split(text)

        # Split by this separator
        parts = text.split(sep)
        result: List[str] = []
        current = ""

        for part in parts:
            candidate = (current + sep + part).strip() if current else part.strip()

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.append(current.strip())
                # If this single part exceeds chunk_size, split it further
                if len(part) > self.chunk_size:
                    remaining_seps = separators[separators.index(sep) + 1:] if sep in separators else []
                    if remaining_seps:
                        result.extend(self._split_recursive(part, remaining_seps))
                    else:
                        result.extend(self._hard_split(part))
                    current = ""
                else:
                    current = part.strip()

        if current.strip():
            result.append(current.strip())

        # Apply overlap
        if self.chunk_overlap > 0 and len(result) > 1:
            result = self._apply_overlap(result)

        return result

    def _hard_split(self, text: str) -> List[str]:
        """Split text by hard character limit."""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Prepend overlap from previous chunk to each subsequent chunk."""
        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-self.chunk_overlap:] if len(prev) > self.chunk_overlap else prev
            merged = overlap_text + " " + chunks[i]
            result.append(merged.strip())
        return result
