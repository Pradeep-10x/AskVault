"""Embedding provider factory.

Returns a process-wide singleton so the (expensive) model is loaded once.
Selection is driven by ``settings.embedding_provider`` making it trivial to add
new backends without touching call sites.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.core.exceptions import AppError
from app.embeddings.base import EmbeddingProvider
from app.embeddings.sentence_transformer import SentenceTransformerProvider


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Resolve the configured embedding provider."""
    provider = settings.embedding_provider
    if provider == "sentence_transformer":
        return SentenceTransformerProvider()
    raise AppError(f"Unknown embedding provider: {provider}")
