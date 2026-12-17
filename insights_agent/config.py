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
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    # Tried in order if the main model is retired (404), overloaded or slow (500/503/504) or rate-limited (429).
    fallback_models: tuple = field(default_factory=lambda: tuple(
        m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-flash-latest").split(",") if m.strip()))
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

    from google.genai import types

    # Fail fast (120 s timeout, 2 attempts) so an overloaded model doesn't look like a hang;
    # generate_with_fallback() then moves on to the next model.
    try:  # retry_options exists in newer SDK versions only
        http = types.HttpOptions(timeout=120_000, retry_options=types.HttpRetryOptions(attempts=2))
    except (AttributeError, TypeError, ValueError):
        http = types.HttpOptions(timeout=120_000)
    if settings.use_vertex:
        return genai.Client(vertexai=True, project=settings.project, location=settings.location, http_options=http)
    return genai.Client(http_options=http)  # reads GEMINI_API_KEY / GOOGLE_API_KEY


def generate_with_fallback(client, settings: Settings, **kwargs):
    """Call generate_content on the main model, then each fallback model if Google returns 404/429/500/503/504."""
    from google.genai import errors

    models = list(dict.fromkeys([settings.gemini_model, *settings.fallback_models]))
    last = None
    for model in models:
        try:
            return client.models.generate_content(model=model, **kwargs), model
        except (errors.ServerError, errors.ClientError) as e:
            if getattr(e, "code", None) not in (404, 429, 500, 503, 504):
                raise
            print(f"[{model} unavailable ({e.code}); trying the next model]")
            last = e
    raise last
