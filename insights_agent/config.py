"""Settings, read from environment variables so the same code runs offline or on Google Cloud."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # "offline" runs with no API key (TF-IDF embeddings + extractive answers).
    # "gemini" uses Gemini for embeddings, answers and the agent (API key or Vertex AI).
    backend: str = field(default_factory=lambda: os.getenv("NORTHPEAK_BACKEND", "offline"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "gemini-embedding-001"))
    use_vertex: bool = field(default_factory=lambda: os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true"})
    project: str | None = field(default_factory=lambda: os.getenv("GOOGLE_CLOUD_PROJECT"))
    location: str = field(default_factory=lambda: os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))
    docs_dir: Path = ROOT / "data" / "docs"
    db_path: Path = ROOT / "data" / "northpeak.duckdb"
    index_dir: Path = ROOT / "data" / "index"
    top_k: int = 4


def gemini_client(settings: Settings):
    """Build a google-genai client: Vertex AI when GOOGLE_GENAI_USE_VERTEXAI=true, else an API key."""
    from google import genai

    if settings.use_vertex:
        return genai.Client(vertexai=True, project=settings.project, location=settings.location)
    return genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
