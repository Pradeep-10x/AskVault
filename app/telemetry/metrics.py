"""Prometheus instrumentation.

Exposes HTTP, search, indexing and LLM metrics. HTTP metrics are collected by an
ASGI middleware that records latency and status per route *template* (not the raw
path) to keep cardinality bounded.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from app.config import settings

# ------------------------------------------------------------------- metrics
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
SEARCH_REQUESTS = Counter(
    "search_requests_total",
    "Search operations",
    ["search_type", "cached"],
)
SEARCH_LATENCY = Histogram(
    "search_duration_seconds",
    "Search latency in seconds",
    ["search_type"],
)
INDEXING_TASKS = Counter(
    "indexing_tasks_total",
    "Document indexing task outcomes",
    ["status"],
)
INDEXING_LATENCY = Histogram(
    "indexing_duration_seconds",
    "Document indexing latency in seconds",
    buckets=(0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
LLM_REQUESTS = Counter(
    "llm_requests_total",
    "LLM generation calls",
    ["mode", "status"],
)
LLM_LATENCY = Histogram(
    "llm_duration_seconds",
    "LLM generation latency in seconds",
    ["mode"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
)


def observe_search(search_type: str, *, cached: bool, duration: float) -> None:
    SEARCH_REQUESTS.labels(search_type=search_type, cached=str(cached).lower()).inc()
    SEARCH_LATENCY.labels(search_type=search_type).observe(duration)


def observe_indexing(status: str, duration: float) -> None:
    INDEXING_TASKS.labels(status=status).inc()
    INDEXING_LATENCY.observe(duration)


def observe_llm(mode: str, status: str, duration: float) -> None:
    LLM_REQUESTS.labels(mode=mode, status=status).inc()
    LLM_LATENCY.labels(mode=mode).observe(duration)


def render_metrics() -> tuple[bytes, str]:
    """Return the metrics payload and its content type for the /metrics route."""
    registry: CollectorRegistry | None = None
    try:  # Support multiprocess mode if configured (gunicorn/uvicorn workers).
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        data = generate_latest(registry)
    except (ValueError, KeyError):
        data = generate_latest()
    return data, CONTENT_TYPE_LATEST


class PrometheusMiddleware:
    """ASGI middleware recording per-request HTTP metrics."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):  # type: ignore[no-untyped-def]
        if scope["type"] != "http" or not settings.metrics_enabled:
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        method = request.method
        start = time.perf_counter()
        status_holder = {"code": 500}

        async def send_wrapper(message):  # type: ignore[no-untyped-def]
            if message["type"] == "http.response.start":
                status_holder["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.perf_counter() - start
            path = self._route_template(request)
            HTTP_LATENCY.labels(method=method, path=path).observe(duration)
            HTTP_REQUESTS.labels(
                method=method, path=path, status=str(status_holder["code"])
            ).inc()

    @staticmethod
    def _route_template(request: Request) -> str:
        """Use the matched route path template to bound label cardinality."""
        route = request.scope.get("route")
        if route is not None and hasattr(route, "path"):
            return route.path
        return request.url.path


# Response helper for the metrics endpoint.
def metrics_response() -> Response:
    data, content_type = render_metrics()
    return Response(content=data, media_type=content_type)
