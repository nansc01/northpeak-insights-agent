"""Embedding backends.

LocalEmbedder  - TF-IDF vectors (scikit-learn). Runs anywhere, no API key; used in CI.
GeminiEmbedder - Gemini embeddings through google-genai (API key or Vertex AI), with
                 separate task types for documents and queries, as Google recommends.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embedder(Protocol):
    name: str
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def save(self, path: Path) -> None: ...


class LocalEmbedder:
    name = "local-tfidf"

    def __init__(self, vectorizer=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = vectorizer or TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        m = self.vectorizer.fit_transform(texts).toarray()
        return _normalize(m.astype(np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self.vectorizer.transform([text]).toarray().astype(np.float32))[0]

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self.vectorizer))

    @classmethod
    def load(cls, path: Path) -> "LocalEmbedder":
        return cls(vectorizer=pickle.loads(path.read_bytes()))


class GeminiEmbedder:
    name = "gemini"

    def __init__(self, client, model: str, batch_size: int = 50):
        self.client, self.model, self.batch_size = client, model, batch_size

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        vectors = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.models.embed_content(
                model=self.model,
                contents=texts[i:i + self.batch_size],
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(e.values for e in resp.embeddings)
        return _normalize(np.array(vectors, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def save(self, path: Path) -> None:
        path.write_text(self.model)  # nothing to persist beyond the model name
