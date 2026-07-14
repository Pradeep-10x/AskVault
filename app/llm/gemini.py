"""Google Gemini chat provider.

Talks to the Gemini REST API (``generativelanguage.googleapis.com``) directly
over httpx — no heavy SDK — so it stays consistent with the async, streaming
design of the rest of the app. Selected via ``LLM_PROVIDER=gemini``.

Ideal for cloud deployments (e.g. AWS) where running a local GPU model is
undesirable: the application box stays small and generation is offloaded to a
managed, pay-per-use (with a free tier) API.

Role mapping: the abstraction's SYSTEM message becomes Gemini's
``systemInstruction``; USER stays ``user``; ASSISTANT becomes ``model``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings
from app.core.enums import MessageRole
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider

logger = get_logger(__name__)


class GeminiProvider(LLMProvider):
    """LLM provider backed by Google's Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._model = model or settings.gemini_model
        self._base_url = (base_url or settings.gemini_base_url).rstrip("/")
        self._timeout = timeout or settings.llm_timeout_seconds
        if not self._api_key:
            logger.warning("gemini_api_key_missing")

    @property
    def model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------ payloads
    def _build_payload(
        self,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict:
        """Translate the neutral message list into Gemini's request schema."""
        contents: list[dict] = []
        system_parts: list[dict] = []
        for m in messages:
            if m.role == MessageRole.SYSTEM:
                system_parts.append({"text": m.content})
                continue
            role = "model" if m.role == MessageRole.ASSISTANT else "user"
            contents.append({"role": role, "parts": [{"text": m.content}]})

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": settings.llm_temperature if temperature is None else temperature,
                "maxOutputTokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    @staticmethod
    def _extract_text(data: dict) -> str:
        """Pull the concatenated text out of a Gemini response chunk."""
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", []) or []
        return "".join(part.get("text", "") for part in parts)

    def _url(self, method: str, *, sse: bool = False) -> str:
        url = f"{self._base_url}/models/{self._model}:{method}?key={self._api_key}"
        if sse:
            url += "&alt=sse"
        return url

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
        payload = self._build_payload(messages, temperature, max_tokens)
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(self._url("generateContent"), json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"Gemini returned {exc.response.status_code}",
                details={"body": exc.response.text[:500]},
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Gemini request failed: {exc}") from exc
        return self._extract_text(data)

    # -------------------------------------------------------------- stream
    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload = self._build_payload(messages, temperature, max_tokens)
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
                    "POST", self._url("streamGenerateContent", sse=True), json=payload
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
                        text = self._extract_text(data)
                        if text:
                            yield text
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"Gemini stream returned {exc.response.status_code}",
                details={"body": exc.response.text[:500]},
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Gemini stream failed: {exc}") from exc

    # -------------------------------------------------------------- health
    async def health_check(self) -> bool:
        if not self._api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(
                    f"{self._base_url}/models/{self._model}?key={self._api_key}"
                )
                response.raise_for_status()
            return True
        except httpx.HTTPError:
            logger.warning("gemini_health_check_failed", model=self._model)
            return False
