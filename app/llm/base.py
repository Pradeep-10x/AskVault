"""LLM provider interface.

The abstraction intentionally mirrors the OpenAI-style ``messages`` contract so
additional providers can be dropped in behind the same interface. Streaming is a
first-class citizen because the chat API surfaces tokens over SSE.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from app.core.enums import MessageRole


@dataclass(slots=True)
class ChatMessage:
    """A single message in an LLM conversation."""

    role: MessageRole
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role.value, "content": self.content}


class LLMProvider(abc.ABC):
    """Abstract base class for chat completion backends."""

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying model."""

    @abc.abstractmethod
    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return a complete chat completion for the given messages."""

    @abc.abstractmethod
    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield completion tokens as they are produced."""

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Return whether the backend is reachable and the model is available."""
