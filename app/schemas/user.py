"""User schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import EmailStr, Field

from app.core.enums import UserRole
from app.schemas.common import ORMModel


class UserRead(ORMModel):
    """Public representation of a user."""

    id: uuid.UUID
    email: EmailStr
    full_name: str | None = None
    role: UserRole
    is_active: bool
    created_at: datetime


class UserCreate(ORMModel):
    """Internal payload used by the auth service to create a user."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=255)
    role: UserRole = UserRole.USER
