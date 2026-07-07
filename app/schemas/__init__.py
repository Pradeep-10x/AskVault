"""Pydantic v2 request/response schemas (the API contract)."""

from app.schemas.auth import (
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
)
from app.schemas.chat import (
    ChatRequest,
    ConversationRead,
    MessageRead,
    SourceCitation,
)
from app.schemas.common import ErrorResponse, PaginatedResponse, Pagination
from app.schemas.document import DocumentRead, DocumentUploadResponse
from app.schemas.project import ProjectCreate, ProjectRead, ProjectUpdate
from app.schemas.search import SearchRequest, SearchResponse, SearchResult
from app.schemas.user import UserRead

__all__ = [
    "ChatRequest",
    "ConversationRead",
    "DocumentRead",
    "DocumentUploadResponse",
    "ErrorResponse",
    "LoginRequest",
    "MessageRead",
    "PaginatedResponse",
    "Pagination",
    "ProjectCreate",
    "ProjectRead",
    "ProjectUpdate",
    "RefreshRequest",
    "RegisterRequest",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "SourceCitation",
    "TokenPair",
    "UserRead",
]
