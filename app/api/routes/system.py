"""System routes: liveness, readiness and Prometheus metrics.

* ``/health``  — liveness: the process is up (cheap, no dependencies).
* ``/ready``   — readiness: database, cache and the LLM are reachable.
* ``/metrics`` — Prometheus exposition format.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Response
from sqlalchemy import text

from app.api.deps import SessionDep
from app.core.cache import get_cache
from app.llm.factory import get_llm_provider
from app.telemetry.metrics import metrics_response

router = APIRouter(tags=["system"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe — always cheap and dependency-free."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(session: SessionDep) -> Response:
    """Readiness probe — verifies critical dependencies are reachable."""
    checks: dict[str, bool] = {}

    try:
        await session.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception:
        checks["database"] = False

    checks["cache"] = await get_cache().ping()

    try:
        checks["llm"] = await get_llm_provider().health_check()
    except Exception:
        checks["llm"] = False

    all_ready = all(checks.values())
    status_code = 200 if all_ready else 503
    body = {"status": "ready" if all_ready else "not_ready", "checks": checks}
    return Response(
        content=json.dumps(body),
        media_type="application/json",
        status_code=status_code,
    )


@router.get("/metrics")
async def metrics() -> Response:
    """Expose Prometheus metrics."""
    return metrics_response()
