"""Project CRUD routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query, Response, status

from app.api.deps import CurrentUser, SessionDep
from app.schemas.common import PaginatedResponse
from app.schemas.project import ProjectCreate, ProjectRead, ProjectUpdate
from app.services.project_service import ProjectService

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    session: SessionDep,
    current_user: CurrentUser,
) -> ProjectRead:
    """Create a new project owned by the current user."""
    project = await ProjectService(session).create(current_user, payload)
    return ProjectRead.model_validate(project)


@router.get("", response_model=PaginatedResponse[ProjectRead])
async def list_projects(
    session: SessionDep,
    current_user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PaginatedResponse[ProjectRead]:
    """List the current user's projects."""
    items, total = await ProjectService(session).list_for_user(
        current_user, limit=limit, offset=offset
    )
    return PaginatedResponse[ProjectRead](
        items=[ProjectRead.model_validate(p) for p in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{project_id}", response_model=ProjectRead)
async def get_project(
    project_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
) -> ProjectRead:
    """Fetch a single project by id."""
    project = await ProjectService(session).get_for_user(project_id, current_user)
    return ProjectRead.model_validate(project)


@router.put("/{project_id}", response_model=ProjectRead)
async def update_project(
    project_id: uuid.UUID,
    payload: ProjectUpdate,
    session: SessionDep,
    current_user: CurrentUser,
) -> ProjectRead:
    """Update a project's name/description."""
    project = await ProjectService(session).update(project_id, current_user, payload)
    return ProjectRead.model_validate(project)


@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_project(
    project_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
) -> Response:
    """Soft-delete a project and all of its contents."""
    await ProjectService(session).delete(project_id, current_user)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
