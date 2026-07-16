"""Project management service."""

from __future__ import annotations

import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.models.project import Project
from app.models.user import User
from app.repositories.project import ProjectRepository
from app.schemas.project import ProjectCreate, ProjectUpdate


class ProjectService:
    """CRUD and ownership enforcement for projects."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.projects = ProjectRepository(session)

    async def create(self, owner: User, payload: ProjectCreate) -> Project:
        project = Project(
            owner_id=owner.id,
            name=payload.name,
            description=payload.description,
        )
        try:
            return await self.projects.add(project)
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError("A project with this name already exists") from exc

    async def get_for_user(self, project_id: uuid.UUID, user: User) -> Project:
        """Fetch a project enforcing ownership (admins may access any)."""
        if user.is_admin:
            project = await self.projects.get(project_id)
        else:
            project = await self.projects.get_owned(project_id, user.id)
        if project is None:
            raise NotFoundError("Project not found")
        return project

    async def list_for_user(
        self,
        user: User,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[Project], int]:
        items = await self.projects.list_for_owner(user.id, limit=limit, offset=offset)
        total = await self.projects.count_for_owner(user.id)
        return items, total

    async def update(
        self,
        project_id: uuid.UUID,
        user: User,
        payload: ProjectUpdate,
    ) -> Project:
        project = await self.get_for_user(project_id, user)
        values = payload.model_dump(exclude_unset=True)
        if not values:
            return project
        try:
            return await self.projects.update(project, values)
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError("A project with this name already exists") from exc

    async def delete(self, project_id: uuid.UUID, user: User) -> None:
        project = await self.get_for_user(project_id, user)
        await self.projects.soft_delete(project)
