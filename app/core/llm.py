from typing import List, Dict, Any, Generator, Optional

import ollama

from app.core.config import get_settings


SYSTEM_PROMPT = """You are a precise, enterprise-grade document intelligence assistant.
Answer the user's question strictly using ONLY the provided context excerpts below.

Rules:
1. Every factual claim must be supported by the context and cited inline using [Source N] matching the excerpt number.
2. If the context does not contain enough information to answer the question, state clearly: "I could not find this information in the uploaded documents."
3. Do NOT invent facts, numbers, or policies outside the context.
4. Keep the answer clear, concise, and well-structured.
5. You may use the recent conversation history to understand follow-up references like "it", "that", or "summarize that", while still grounding facts in the provided context."""


def _format_context(chunks: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        sheet = meta.get("sheet")
        loc = f"sheet: {sheet}" if sheet else f"page: {page}"
        content = chunk.get("content", "").strip()
        blocks.append(f"[Source {idx}] ({source}, {loc})\n{content}")
    return "\n\n---\n\n".join(blocks)


def _format_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        sources.append(
            {
                "source_id": idx,
                "chunk_id": chunk.get("chunk_id"),
                "file": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "sheet": meta.get("sheet"),
                "rrf_score": chunk.get("rrf_score"),
                "dense_score": chunk.get("dense_score"),
                "bm25_score": chunk.get("bm25_score"),
                "rerank_score": chunk.get("rerank_score"),
                "snippet": chunk.get("content", "")[:220],
            }
        )
    return sources


class LocalRAGGenerator:
    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.OLLAMA_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self.client = ollama.Client(host=settings.OLLAMA_BASE_URL)

    def _build_messages(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if history:
            for turn in history[-6:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        context_text = _format_context(chunks)
        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer (with [Source N] citations):"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def generate(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "answer": "I could not find this information in the uploaded documents.",
                "sources": [],
                "model": self.model,
            }

        messages = self._build_messages(query, chunks, history=history)
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": self.temperature},
        )
        answer = response["message"]["content"].strip()

        return {
            "answer": answer,
            "sources": _format_sources(chunks),
            "model": self.model,
        }

    def generate_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, None]:
        if not chunks:
            yield "I could not find this information in the uploaded documents."
            return

        messages = self._build_messages(query, chunks, history=history)
        stream = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": self.temperature},
            stream=True,
        )
        for part in stream:
            token = part.get("message", {}).get("content", "")
            if token:
                yield token
