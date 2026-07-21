"""FastAPI application factory and composition root.

Wires together configuration, logging, middleware, exception handling, rate
limiting and the versioned API router. This module is the single ASGI entrypoint
referenced by uvicorn (``app.main:app``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded

from app.api.deps import get_request_id
from app.api.routes import api_router
from app.config import settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import limiter
from app.db.session import dispose_engine
from app.llm.factory import get_llm_provider
from app.middleware.request_context import RequestContextMiddleware
from app.telemetry.metrics import PrometheusMiddleware

configure_logging(log_level=settings.log_level, json_logs=settings.log_json)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application startup/shutdown lifecycle."""
    logger.info(
        "application_starting",
        app_name=settings.app_name,
        env=settings.app_env.value,
        embedding_model=settings.embedding_model,
        llm_provider=settings.llm_provider,
        llm_model=get_llm_provider().model_name,
    )
    yield
    await dispose_engine()
    logger.info("application_stopped")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Enterprise Retrieval Augmented Generation backend.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.api_v1_prefix}/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------ state
    app.state.limiter = limiter

    # ------------------------------------------------------- middleware
    # Order matters: request-context (outermost) -> metrics -> CORS.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(PrometheusMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # ------------------------------------------------- exception handlers
    _register_exception_handlers(app)

    # ------------------------------------------------------------ routes
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    # ---------------------------------------------------- static frontend
    # Served last so the API routes and docs take precedence. The bundled SPA
    # (frontend/index.html) is a zero-build client for the API. ``html=True``
    # serves index.html at the root path.
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Map domain and framework exceptions to uniform JSON error responses."""

    def _error_body(code: str, message: str, details: dict, request: Request) -> dict:
        return {
            "code": code,
            "message": message,
            "details": details,
            "request_id": get_request_id(request),
        }

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("app_error", code=exc.code, message=exc.message, details=exc.details)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, exc.details, request),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_body(
                "validation_error",
                "Request validation failed",
                {"errors": exc.errors()},
                request,
            ),
        )

    @app.exception_handler(RateLimitExceeded)
    async def _handle_rate_limit(
        request: Request, exc: RateLimitExceeded
    ) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content=_error_body(
                "rate_limited",
                f"Rate limit exceeded: {exc.detail}",
                {},
                request,
            ),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", error=str(exc))
        return JSONResponse(
            status_code=500,
            content=_error_body(
                "internal_error",
                "An unexpected error occurred",
                {},
                request,
            ),
        )


app = create_app()
