"""Shared schema primitives: pagination and error envelopes."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ORMModel(BaseModel):
    """Base for schemas materialised from SQLAlchemy ORM objects."""

    model_config = ConfigDict(from_attributes=True)


class Pagination(BaseModel):
    """Standard limit/offset pagination query parameters."""

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class PaginatedResponse(BaseModel, Generic[T]):
    """Envelope for a page of results with total count metadata."""

    items: list[T]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ErrorResponse(BaseModel):
    """Uniform error body returned for every handled failure."""

    code: str = Field(examples=["not_found"])
    message: str = Field(examples=["Resource not found"])
    details: dict = Field(default_factory=dict)
    request_id: str | None = None
