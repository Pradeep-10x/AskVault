"""In-memory test doubles for external providers.

These are the only "mocks" in the suite and they exist because the real
providers reach out to infrastructure (an Ollama server, a downloaded embedding
model). Everything else is exercised with the genuine implementation.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.embeddings.base import EmbeddingProvider
from app.llm.base import ChatMessage, LLMProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding provider: hashes text into a fixed-size vector."""

    def __init__(self, dimension: int = 8, model_name: str = "fake-embed") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vectorise(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i % len(digest)] / 255.0 for i in range(self._dimension)]
        norm = sum(v * v for v in raw) ** 0.5 or 1.0
        return [v / norm for v in raw]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vectorise(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vectorise(text)


class FakeLLMProvider(LLMProvider):
    """LLM that echoes a canned answer and streams it token by token."""

    def __init__(self, answer: str = "This is a grounded answer [1].") -> None:
        self._answer = answer
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return "fake-llm"

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(list(messages))
        return self._answer

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append(list(messages))
        for token in self._answer.split(" "):
            yield token + " "

    async def health_check(self) -> bool:
        return True


class FakeCache:
    """In-memory cache implementing the RedisCache surface used by services."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}

    @staticmethod
    def make_key(namespace: str, *parts: Any) -> str:
        raw = "|".join(str(p) for p in parts)
        return f"rag:{namespace}:{hashlib.sha256(raw.encode()).hexdigest()}"

    async def get_json(self, key: str) -> Any | None:
        return self.store.get(key)

    async def set_json(self, key: str, value: Any, ttl: int) -> None:
        self.store[key] = value

    async def delete_pattern(self, pattern: str) -> int:
        return 0

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None
