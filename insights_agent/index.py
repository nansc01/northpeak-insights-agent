"""A small vector index: chunk metadata in JSONL, vectors in a .npy file, cosine search.

The same interface could sit on Vertex AI Vector Search or BigQuery vector search
for a large corpus; for 20 documents an in-memory matrix is plenty.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, load_corpus
from .config import Settings, gemini_client
from .embeddings import Embedder, GeminiEmbedder, LocalEmbedder


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks, self.vectors, self.embedder = chunks, vectors, embedder

    @classmethod
    def build(cls, settings: Settings, embedder: Embedder | None = None) -> "VectorIndex":
        chunks = load_corpus(settings.docs_dir)
        embedder = embedder or make_embedder(settings)
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        return cls(chunks, vectors, embedder)

    def search(self, query: str, k: int = 4, source_prefix: str | None = None) -> list[Hit]:
        q = self.embedder.embed_query(query)
        scores = self.vectors @ q
        order = np.argsort(-scores)
        hits = []
        for i in order:
            c = self.chunks[i]
            if source_prefix and not c.source.startswith(source_prefix):
                continue
            hits.append(Hit(c, float(scores[i])))
            if len(hits) == k:
                break
        return hits

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        with open(out / "chunks.jsonl", "w") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict()) + "\n")
        (out / "backend.txt").write_text(self.embedder.name)
        self.embedder.save(out / "embedder.bin")

    @classmethod
    def load(cls, settings: Settings) -> "VectorIndex":
        out = settings.index_dir
        chunks = [Chunk(**json.loads(line)) for line in (out / "chunks.jsonl").read_text().splitlines()]
        vectors = np.load(out / "vectors.npy")
        backend = (out / "backend.txt").read_text().strip()
        if backend == LocalEmbedder.name:
            embedder: Embedder = LocalEmbedder.load(out / "embedder.bin")
        else:
            embedder = GeminiEmbedder(gemini_client(settings), (out / "embedder.bin").read_text().strip())
        return cls(chunks, vectors, embedder)


def make_embedder(settings: Settings) -> Embedder:
    if settings.backend == "gemini":
        return GeminiEmbedder(gemini_client(settings), settings.embed_model)
    return LocalEmbedder()


def get_index(settings: Settings) -> VectorIndex:
    """Load the saved index, or build and save it on first use."""
    if (settings.index_dir / "chunks.jsonl").exists():
        return VectorIndex.load(settings)
    idx = VectorIndex.build(settings)
    idx.save(settings.index_dir)
    return idx
