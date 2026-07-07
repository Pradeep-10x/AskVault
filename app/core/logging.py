"""Structured logging configuration built on structlog.

Logs are emitted as JSON in production (machine parseable, ready for shipping to
a log aggregator) and as coloured key-value pairs in development. A
context-local ``request_id`` is bound by the request-id middleware and is
automatically included in every log line for the duration of a request.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar

import structlog

# Correlation id bound per-request by middleware / per-task by Celery signals.
request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)


def _add_request_id(_: object, __: str, event_dict: dict) -> dict:
    """Structlog processor that injects the current request id."""
    request_id = request_id_ctx.get()
    if request_id is not None:
        event_dict["request_id"] = request_id
    return event_dict


def configure_logging(*, log_level: str = "INFO", json_logs: bool = True) -> None:
    """Configure structlog and the stdlib logging bridge.

    Called exactly once at application (and worker) startup.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        _add_request_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if json_logs:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, sqlalchemy, celery) through structlog format.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(level)

    for noisy in ("uvicorn.access", "sqlalchemy.engine", "aiosqlite"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return structlog.get_logger(name)


def bind_request_id(request_id: str) -> None:
    """Bind a request id to the current context."""
    request_id_ctx.set(request_id)


def clear_request_id() -> None:
    """Clear the request id from the current context."""
    request_id_ctx.set(None)
