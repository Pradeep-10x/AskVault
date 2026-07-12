"""Embedding provider abstraction and factory."""

from app.embeddings.base import EmbeddingProvider
from app.embeddings.factory import get_embedding_provider
from app.embeddings.sentence_transformer import SentenceTransformerProvider

__all__ = [
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "get_embedding_provider",
]
