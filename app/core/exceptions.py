"""Application-level exception hierarchy.

Services and repositories raise these domain exceptions instead of ``HTTPException``
so that business logic stays framework-agnostic. A single exception handler
(registered in :mod:`app.main`) maps them to HTTP responses.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for all expected application errors.

    Attributes:
        message: Human readable error message.
        status_code: HTTP status code the API layer should return.
        code: Stable machine-readable error identifier.
        details: Optional structured context for the client.
    """

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        code: str | None = None,
    ) -> None:
        self.message = message or self.__class__.__doc__ or "Application error"
        self.details = details or {}
        if code is not None:
            self.code = code
        super().__init__(self.message)


class NotFoundError(AppError):
    """The requested resource does not exist."""

    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    """The request conflicts with the current state of the resource."""

    status_code = 409
    code = "conflict"


class ValidationError(AppError):
    """The request payload failed domain validation."""

    status_code = 422
    code = "validation_error"


class AuthenticationError(AppError):
    """Authentication failed or credentials are missing/invalid."""

    status_code = 401
    code = "authentication_error"


class PermissionDeniedError(AppError):
    """The authenticated principal lacks permission for this action."""

    status_code = 403
    code = "permission_denied"


class RateLimitError(AppError):
    """The client exceeded the allowed request rate."""

    status_code = 429
    code = "rate_limited"


class UnprocessableFileError(AppError):
    """An uploaded file is invalid or unsupported."""

    status_code = 400
    code = "unprocessable_file"


class ExternalServiceError(AppError):
    """A downstream dependency (LLM, embeddings, vector store) failed."""

    status_code = 502
    code = "external_service_error"
