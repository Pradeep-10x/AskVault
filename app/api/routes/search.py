"""Search route."""

from __future__ import annotations

import time

from fastapi import APIRouter

from app.api.deps import CurrentUser, SessionDep
from app.schemas.search import SearchRequest, SearchResponse
from app.services.project_service import ProjectService
from app.services.search_service import SearchService
from app.telemetry.metrics import observe_search

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search(
    payload: SearchRequest,
    session: SessionDep,
    current_user: CurrentUser,
) -> SearchResponse:
    """Run semantic, keyword or hybrid retrieval over a project's chunks."""
    # Enforce project ownership before querying.
    await ProjectService(session).get_for_user(payload.project_id, current_user)

    start = time.perf_counter()
    results, cached = await SearchService(session).search(
        payload.project_id,
        payload.query,
        search_type=payload.search_type,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
    observe_search(
        payload.search_type.value,
        cached=cached,
        duration=time.perf_counter() - start,
    )

    return SearchResponse(
        query=payload.query,
        search_type=payload.search_type,
        results=results,
        count=len(results),
        cached=cached,
        duration_ms=round((time.perf_counter() - start) * 1000, 2),
    )
