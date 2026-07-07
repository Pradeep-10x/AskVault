"""Rate limiting via slowapi (backed by Redis in production).

A single shared limiter is created here and attached to the app in
:mod:`app.main`. The key function prefers the authenticated user id (so limits
are per-account) and falls back to the client IP for anonymous endpoints.
"""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.requests import Request

from app.config import settings


def _rate_limit_key(request: Request) -> str:
    """Rate-limit per authenticated user when possible, else per client IP."""
    user = getattr(request.state, "user_id", None)
    if user:
        return f"user:{user}"
    return get_remote_address(request)


limiter = Limiter(
    key_func=_rate_limit_key,
    default_limits=[settings.rate_limit_default],
    storage_uri=settings.redis_url,
    strategy="fixed-window",
    headers_enabled=True,
)
