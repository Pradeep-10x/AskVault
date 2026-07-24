"""Unit tests for the OpenAI-compatible LLM provider.

The provider builds its own ``httpx.AsyncClient`` internally, so we patch
``httpx.AsyncClient`` to inject a ``MockTransport`` — no network, no new
dependency. This exercises payload construction, auth headers, and both the
buffered (JSON) and streaming (SSE) response parsers.
"""

from __future__ import annotations

import functools
import json

import httpx
import pytest

from app.core.enums import MessageRole
from app.llm.base import ChatMessage
from app.llm.openai_compatible import OpenAICompatibleProvider

pytestmark = pytest.mark.unit


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    """Force every ``httpx.AsyncClient`` to route through ``handler``."""
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        httpx, "AsyncClient", functools.partial(httpx.AsyncClient, transport=transport)
    )


def _messages() -> list[ChatMessage]:
    return [
        ChatMessage(role=MessageRole.SYSTEM, content="be brief"),
        ChatMessage(role=MessageRole.USER, content="hello"),
    ]


@pytest.mark.asyncio
async def test_generate_returns_message_content_and_sends_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi there"}}]})

    _install_transport(monkeypatch, handler)

    provider = OpenAICompatibleProvider(
        api_key="sk-test", model="qwen-plus", base_url="https://example.test/v1"
    )
    out = await provider.generate(_messages())

    assert out == "hi there"
    assert seen["url"] == "https://example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "qwen-plus"
    assert seen["body"]["stream"] is False
    # Role mapping is a passthrough — system/user survive verbatim.
    assert seen["body"]["messages"][0] == {"role": "system", "content": "be brief"}


@pytest.mark.asyncio
async def test_stream_yields_delta_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        'data: {"choices":[{"delta":{"content":"He"}}]}',
        'data: {"choices":[{"delta":{"content":"llo"}}]}',
        'data: {"choices":[{"delta":{}}]}',
        "data: [DONE]",
    ]
    body = ("\n".join(lines) + "\n").encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    _install_transport(monkeypatch, handler)

    provider = OpenAICompatibleProvider(api_key="sk-test", base_url="https://example.test/v1")
    tokens = [tok async for tok in provider.stream(_messages())]

    assert tokens == ["He", "llo"]


@pytest.mark.asyncio
async def test_generate_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.exceptions import ExternalServiceError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    _install_transport(monkeypatch, handler)

    provider = OpenAICompatibleProvider(api_key="bad", base_url="https://example.test/v1")
    with pytest.raises(ExternalServiceError):
        await provider.generate(_messages())


@pytest.mark.asyncio
async def test_health_check_false_without_key() -> None:
    provider = OpenAICompatibleProvider(api_key="", base_url="https://example.test/v1")
    assert await provider.health_check() is False
