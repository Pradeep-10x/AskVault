"""SentenceTransformers embedding provider.

The model is loaded lazily on first use and cached for the lifetime of the
process (the Celery embedding worker keeps a single warm model in memory). CPU
inference is offloaded to a thread so the async event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.config import settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.embeddings.base import EmbeddingProvider

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

# bge models are trained with an instruction prefix on the query side only.
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerProvider(EmbeddingProvider):
    """Local embedding provider backed by ``sentence-transformers``."""

    _model: SentenceTransformer | None = None
    _load_lock = threading.Lock()

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        batch_size: int | None = None,
        use_query_instruction: bool | None = None,
    ) -> None:
        self._model_name = model_name or settings.embedding_model
        self._device = device or settings.embedding_device
        self._batch_size = batch_size or settings.embedding_batch_size
        # Only bge-style models benefit from the asymmetric query prefix.
        self._use_query_instruction = (
            "bge" in self._model_name.lower()
            if use_query_instruction is None
            else use_query_instruction
        )

    # ------------------------------------------------------------ metadata
    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return settings.embedding_dimension

    # ----------------------------------------------------------- lifecycle
    def _get_model(self) -> SentenceTransformer:
        """Load and cache the transformer model (thread-safe, idempotent)."""
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:  # pragma: no cover
                        raise ExternalServiceError(
                            "sentence-transformers is not installed"
                        ) from exc
                    logger.info(
                        "loading_embedding_model",
                        model=self._model_name,
                        device=self._device,
                    )
                    type(self)._model = SentenceTransformer(
                        self._model_name, device=self._device
                    )
        assert self._model is not None
        return self._model

    # ------------------------------------------------------------- encode
    def fits_document(self, text: str) -> bool:
        model = self._get_model()
        return len(model.tokenizer.encode(text, truncation=False)) <= model.max_seq_length

    def _encode(self, texts: Sequence[str], *, normalize: bool = True) -> list[list[float]]:
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return await asyncio.to_thread(self._encode, texts)
        except Exception as exc:  # pragma: no cover - defensive
            raise ExternalServiceError(f"Embedding generation failed: {exc}") from exc

    async def embed_query(self, text: str) -> list[float]:
        prepared = f"{_QUERY_INSTRUCTION}{text}" if self._use_query_instruction else text
        vectors = await self.embed_documents([prepared])
        return vectors[0]
