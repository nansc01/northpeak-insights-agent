"""Retrieval-augmented generation: retrieve chunks, then answer only from them, with citations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings, gemini_client, generate_with_fallback
from .index import Hit, VectorIndex

SYSTEM_PROMPT = """You are Northpeak Outdoor's marketing analytics assistant.
Answer ONLY from the numbered context passages. Cite every fact with its passage number, like [2].
If the context does not contain the answer, say "I don't have that in the knowledge base." Do not guess.
Keep answers under 120 words. Use plain language a marketing manager can act on."""


@dataclass
class Answer:
    text: str
    sources: list[str]
    hits: list[Hit] = field(default_factory=list)
    mode: str = "offline"


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.chunk.source} > {h.chunk.heading})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def answer(question: str, index: VectorIndex, settings: Settings, k: int | None = None) -> Answer:
    hits = index.search(question, k=k or settings.top_k)
    sources = list(dict.fromkeys(h.chunk.source for h in hits))
    if settings.backend == "gemini":
        return Answer(_gemini_answer(question, hits, settings), sources, hits, mode="gemini")
    return Answer(_extractive_answer(question, hits), sources, hits, mode="offline")


def _gemini_answer(question: str, hits: list[Hit], settings: Settings) -> str:
    from google.genai import types

    client = gemini_client(settings)
    resp, _ = generate_with_fallback(
        client, settings,
        contents=f"Context:\n{build_context(hits)}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1),
    )
    return resp.text


_WORD = re.compile(r"[a-z0-9$%.]+")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "in", "on", "for", "what", "how", "was", "were",
         "did", "do", "does", "we", "our", "which", "why", "it", "this", "that", "with", "by", "be", "are"}


def _terms(text: str) -> set[str]:
    return {w.strip(".") for w in _WORD.findall(text.lower())} - _STOP


def _extractive_answer(question: str, hits: list[Hit], max_sentences: int = 3) -> str:
    """No-LLM fallback: return the sentences that best overlap the question, each with its citation.
    It never invents text, which makes it a useful baseline for evaluating retrieval."""
    if not hits:
        return "I don't have that in the knowledge base."
    q = _terms(question)
    scored = []
    for rank, h in enumerate(hits, 1):
        for sent in re.split(r"(?<!vs\.)(?<=[.!?])\s+|\n+", h.chunk.text):
            s = sent.strip(" -|")
            if len(s) < 25 or s.startswith("|---"):
                continue
            overlap = len(q & _terms(s))
            if overlap:
                scored.append((overlap + h.score, rank, s))
    if not scored:
        return "I don't have that in the knowledge base."
    scored.sort(key=lambda x: -x[0])
    return " ".join(f"{s} [{rank}]" for _, rank, s in scored[:max_sentences])
