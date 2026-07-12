"""Async Redis cache with JSON serialisation and namespaced keys.

Used to cache search results (keyed by a hash of the query parameters) and query
embeddings (keyed by a hash of the text + model). All operations fail open: a
Redis outage degrades to a cache miss rather than an error, so the request path
never hard-depends on the cache being available.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

import redis.asyncio as aioredis

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RedisCache:
    """Thin async wrapper around a Redis client for JSON values."""

    def __init__(self, client: aioredis.Redis) -> None:
        self._client = client

    @staticmethod
    def make_key(namespace: str, *parts: Any) -> str:
        """Build a deterministic, collision-resistant cache key."""
        raw = "|".join(str(p) for p in parts)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"rag:{namespace}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        try:
            value = await self._client.get(key)
        except Exception as exc:  # pragma: no cover - resilience path
            logger.warning("cache_get_failed", key=key, error=str(exc))
            return None
        if value is None:
            return None
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None

    async def set_json(self, key: str, value: Any, ttl: int) -> None:
        try:
            payload = json.dumps(value, default=str)
            await self._client.set(key, payload, ex=ttl if ttl > 0 else None)
        except Exception as exc:  # pragma: no cover - resilience path
            logger.warning("cache_set_failed", key=key, error=str(exc))

    async def delete_pattern(self, pattern: str) -> int:
        """Delete all keys matching a glob pattern (used for invalidation)."""
        deleted = 0
        try:
            async for key in self._client.scan_iter(match=pattern, count=200):
                await self._client.delete(key)
                deleted += 1
        except Exception as exc:  # pragma: no cover - resilience path
            logger.warning("cache_delete_failed", pattern=pattern, error=str(exc))
        return deleted

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()


@lru_cache(maxsize=1)
def get_redis_client() -> aioredis.Redis:
    """Return a process-wide async Redis client."""
    return aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )


@lru_cache(maxsize=1)
def get_cache() -> RedisCache:
    """Return the process-wide :class:`RedisCache`."""
    return RedisCache(get_redis_client())
