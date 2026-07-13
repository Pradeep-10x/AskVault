"""Ollama chat provider.

Talks to a local/remote Ollama server over its native ``/api/chat`` endpoint.
Supports both buffered generation and token streaming (NDJSON). Model, base URL
and generation parameters are all configuration driven, so switching between
``llama3``, ``qwen3``, ``deepseek-r1`` or ``gemma`` is an environment change.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider

logger = get_logger(__name__)


class OllamaProvider(LLMProvider):
    """LLM provider backed by an Ollama runtime."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        timeout: int | None = None,
    ) -> None:
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._model = model or settings.ollama_model
        self._timeout = timeout or settings.llm_timeout_seconds

    @property
    def model_name(self) -> str:
        return self._model

    def _options(self, temperature: float | None, max_tokens: int | None) -> dict:
        return {
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "num_predict": settings.llm_max_tokens if max_tokens is None else max_tokens,
        }

    def _payload(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict:
        return {
            "model": self._model,
            "messages": [m.to_dict() for m in messages],
            "stream": stream,
            "options": self._options(temperature, max_tokens),
        }

    # ------------------------------------------------------------ generate
    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=5),
        reraise=True,
    )
    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload = self._payload(
            messages, stream=False, temperature=temperature, max_tokens=max_tokens
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(f"{self._base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"Ollama returned {exc.response.status_code}",
                details={"body": exc.response.text[:500]},
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Ollama request failed: {exc}") from exc

        return data.get("message", {}).get("content", "")

    # -------------------------------------------------------------- stream
    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload = self._payload(
            messages, stream=True, temperature=temperature, max_tokens=max_tokens
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
                    "POST", f"{self._base_url}/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"Ollama stream returned {exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Ollama stream failed: {exc}") from exc

    # -------------------------------------------------------------- health
    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self._base_url}/api/tags")
                response.raise_for_status()
            return True
        except httpx.HTTPError:
            logger.warning("ollama_health_check_failed", base_url=self._base_url)
            return False
