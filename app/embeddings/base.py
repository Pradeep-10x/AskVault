"""Embedding provider interface.

New providers (OpenAI-compatible endpoints, Cohere, a hosted TEI server, …) only
need to implement this small protocol and be registered in the factory.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence


class EmbeddingProvider(abc.ABC):
    """Abstract base class for text embedding backends."""

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying model (persisted with each embedding)."""

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""

    @abc.abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents/passages for indexing."""

    @abc.abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query.

        Kept separate from :meth:`embed_documents` because some models use an
        asymmetric query/passage prefix (as bge models do).
        """
