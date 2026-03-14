"""
engine/generator.py — LLM Answer Generator

Generates answers from context chunks using Ollama (local, free) or
OpenAI (cloud, optional). Includes structured citation support.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful, professional document analysis assistant.
Your role is to provide clear, accurate, and well-structured answers based on the uploaded documents.

Guidelines:
1. Use the provided context to answer the user's question thoroughly and helpfully.
2. Be warm, professional, and conversational in tone.
3. Synthesize information across multiple context chunks to build a comprehensive answer.
4. When referencing specific information, cite the source naturally: (Source: filename, page X).
5. If the context partially answers the question, provide what you can and note what's missing.
6. If the context truly has no relevant information, politely explain that and suggest what documents might help.
7. Format your response with clear structure — use bullet points, headers, or paragraphs as appropriate.
8. Never fabricate specific facts, numbers, or claims not found in the context.
"""


class Generator:
    """LLM answer generation with citation support."""

    def __init__(self, engine: str = "local", model: str = "llama3"):
        self.engine = engine
        self.model = model
        self._client = None

    def load(self) -> None:
        import openai

        if self.engine == "cloud":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                logger.warning("No OPENAI_API_KEY. Falling back to local Ollama.")
                self.engine = "local"
            else:
                self._client = openai.OpenAI(api_key=api_key)
                logger.info("Generator: OpenAI cloud (%s)", self.model)
                return

        # Local Ollama
        self._client = openai.OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
        )
        logger.info("Generator: Ollama local (%s)", self.model)

    def generate(
        self,
        question: str,
        context_chunks: List[dict],
        max_tokens: int = 1024,
    ) -> str:
        """
        Generate an answer from context chunks.

        Args:
            question: User's question.
            context_chunks: List of dicts with keys: text, source_file, page.
            max_tokens: Maximum response length.

        Returns:
            Generated answer string with citations.
        """
        if self._client is None:
            self.load()

        # Build context string with source markers
        context_parts = []
        for i, chunk in enumerate(context_chunks):
            source = chunk.get("source_file", "unknown")
            page = chunk.get("page", "")
            page_str = f", page {page}" if page else ""
            context_parts.append(
                f"[Context {i+1} | Source: {source}{page_str}]\n{chunk['text']}"
            )

        context_str = "\n\n---\n\n".join(context_parts)

        user_message = f"""Context from uploaded documents:

{context_str}

---

Question: {question}

Provide a precise answer based strictly on the context above. Cite sources."""

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=max_tokens,
                temperature=0.1,  # Low temperature for factual accuracy
            )
            answer = response.choices[0].message.content or ""

            # Clean raw LLM tokens that some models leak
            import re
            answer = re.sub(r'<\|endoftext\|>', '', answer)
            answer = re.sub(r'<\|im_start\|>', '', answer)
            answer = re.sub(r'<\|im_end\|>', '', answer)
            answer = re.sub(r'<\|eot_id\|>', '', answer)
            answer = answer.strip()

            logger.info("Generated answer: %d chars via %s", len(answer), self.engine)
            return answer
        except Exception as e:
            error_msg = f"Generation failed ({self.engine}): {e}"
            logger.error(error_msg)
            return f"[Error: {error_msg}]"
