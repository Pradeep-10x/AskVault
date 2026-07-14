"""OpenAI-compatible chat provider.

Talks to any endpoint that implements the OpenAI ``/chat/completions`` contract
over httpx — no SDK — keeping the async, streaming design of the rest of the app.
Selected via ``LLM_PROVIDER=openai``.

A single provider covers many hosted vendors because they all speak the same
wire format: OpenAI itself, Alibaba **Qwen / DashScope** (compatible mode),
OpenRouter, Together, DeepSeek, Groq, and self-hosted vLLM. Point
``OPENAI_BASE_URL`` / ``OPENAI_MODEL`` at the vendor you want; authentication is
a single ``OPENAI_API_KEY`` bearer token.

Role mapping is a no-op: the abstraction's SYSTEM / USER / ASSISTANT enum values
already equal OpenAI's ``system`` / ``user`` / ``assistant`` strings, so
``ChatMessage.to_dict()`` is emitted verbatim.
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


class OpenAICompatibleProvider(LLMProvider):
    """LLM provider backed by any OpenAI ``/chat/completions`` endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.openai_api_key
        self._model = model or settings.openai_model
        self._base_url = (base_url or settings.openai_base_url).rstrip("/")
        self._timeout = timeout or settings.llm_timeout_seconds
        if not self._api_key:
            logger.warning("openai_api_key_missing")

    @property
    def model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------ payloads
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _build_payload(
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
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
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
        payload = self._build_payload(
            messages, stream=False, temperature=temperature, max_tokens=max_tokens
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"OpenAI-compatible endpoint returned {exc.response.status_code}",
                details={"body": exc.response.text[:500]},
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"OpenAI-compatible request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "") or ""

    # -------------------------------------------------------------- stream
    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload = self._build_payload(
            messages, stream=True, temperature=temperature, max_tokens=max_tokens
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        chunk = line[len("data:"):].strip()
                        if not chunk or chunk == "[DONE]":
                            continue
                        try:
                            data = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        token = choices[0].get("delta", {}).get("content", "")
                        if token:
                            yield token
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"OpenAI-compatible stream returned {exc.response.status_code}",
                details={"body": exc.response.text[:500]},
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"OpenAI-compatible stream failed: {exc}") from exc

    # -------------------------------------------------------------- health
    async def health_check(self) -> bool:
        if not self._api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(
                    f"{self._base_url}/models", headers=self._headers()
                )
                response.raise_for_status()
            return True
        except httpx.HTTPError:
            logger.warning("openai_health_check_failed", model=self._model)
            return False
