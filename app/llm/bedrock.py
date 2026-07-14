"""AWS Bedrock chat provider.

Uses the Bedrock **Converse API**, which exposes a single, model-agnostic
interface (and Converse streaming) across Anthropic Claude, Amazon Nova, Meta
Llama, Mistral, etc. Switching models is just a config change of
``BEDROCK_MODEL_ID``.

Credentials follow the standard AWS resolution chain: explicit env vars
(``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``), an attached IAM role
(recommended on EC2/ECS), or ``~/.aws``. On AWS this is the most native option —
generation is billed to your AWS account and data stays in-region.

boto3 is synchronous, so blocking calls run in a worker thread and streaming is
bridged into an async generator via a queue, keeping the event loop unblocked.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.config import settings
from app.core.enums import MessageRole
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider

logger = get_logger(__name__)

_STREAM_SENTINEL = object()


class BedrockProvider(LLMProvider):
    """LLM provider backed by AWS Bedrock (Converse API)."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        region: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self._model_id = model_id or settings.bedrock_model_id
        self._region = region or settings.aws_region
        self._timeout = timeout or settings.llm_timeout_seconds
        self._client: Any = None
        self._client_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_id

    # ----------------------------------------------------------- client
    def _get_client(self) -> Any:
        """Lazily build a cached bedrock-runtime client (thread-safe)."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    try:
                        import boto3
                        from botocore.config import Config
                    except ImportError as exc:  # pragma: no cover
                        raise ExternalServiceError("boto3 is not installed") from exc

                    kwargs: dict[str, Any] = {
                        "region_name": self._region,
                        "config": Config(
                            read_timeout=self._timeout,
                            connect_timeout=10,
                            retries={"max_attempts": 2, "mode": "standard"},
                        ),
                    }
                    # Explicit keys are optional; the default chain (IAM role) is
                    # preferred in production.
                    if settings.aws_access_key_id and settings.aws_secret_access_key:
                        kwargs["aws_access_key_id"] = settings.aws_access_key_id
                        kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
                    self._client = boto3.client("bedrock-runtime", **kwargs)
        return self._client

    # ---------------------------------------------------------- payloads
    @staticmethod
    def _split_messages(
        messages: Sequence[ChatMessage],
    ) -> tuple[list[dict], list[dict]]:
        """Split into Converse ``system`` blocks and alternating messages."""
        system: list[dict] = []
        converse: list[dict] = []
        for m in messages:
            if m.role == MessageRole.SYSTEM:
                system.append({"text": m.content})
                continue
            role = "assistant" if m.role == MessageRole.ASSISTANT else "user"
            converse.append({"role": role, "content": [{"text": m.content}]})
        return system, converse

    def _inference_config(self, temperature: float | None, max_tokens: int | None) -> dict:
        return {
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "maxTokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
        }

    # ---------------------------------------------------------- generate
    def _converse_sync(
        self,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
    ) -> str:
        system, converse = self._split_messages(messages)
        client = self._get_client()
        try:
            kwargs: dict[str, Any] = {
                "modelId": self._model_id,
                "messages": converse,
                "inferenceConfig": self._inference_config(temperature, max_tokens),
            }
            if system:
                kwargs["system"] = system
            response = client.converse(**kwargs)
        except Exception as exc:  # botocore ClientError etc.
            raise ExternalServiceError(f"Bedrock converse failed: {exc}") from exc
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        return "".join(b.get("text", "") for b in blocks)

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        return await asyncio.to_thread(self._converse_sync, messages, temperature, max_tokens)

    # ------------------------------------------------------------ stream
    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Bridge Bedrock's synchronous event stream into an async generator."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()

        def _produce() -> None:
            system, converse = self._split_messages(messages)
            client = self._get_client()
            try:
                kwargs: dict[str, Any] = {
                    "modelId": self._model_id,
                    "messages": converse,
                    "inferenceConfig": self._inference_config(temperature, max_tokens),
                }
                if system:
                    kwargs["system"] = system
                response = client.converse_stream(**kwargs)
                for event in response.get("stream", []):
                    delta = event.get("contentBlockDelta", {}).get("delta", {})
                    text = delta.get("text")
                    if text:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception as exc:  # surfaced to the async side below
                loop.call_soon_threadsafe(queue.put_nowait, ExternalServiceError(
                    f"Bedrock stream failed: {exc}"
                ))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _STREAM_SENTINEL)

        threading.Thread(target=_produce, daemon=True).start()

        while True:
            item = await queue.get()
            if item is _STREAM_SENTINEL:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    # ------------------------------------------------------------ health
    async def health_check(self) -> bool:
        """A minimal generation confirms credentials + model access."""
        try:
            await asyncio.to_thread(
                self._converse_sync,
                [ChatMessage(role=MessageRole.USER, content="ping")],
                0.0,
                8,
            )
            return True
        except Exception:
            logger.warning("bedrock_health_check_failed", model=self._model_id)
            return False
