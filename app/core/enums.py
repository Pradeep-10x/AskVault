"""Domain enumerations shared across models, schemas and services."""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    """Role Based Access Control roles."""

    ADMIN = "admin"
    USER = "user"


class DocumentStatus(str, Enum):
    """Lifecycle of a document as it moves through the indexing pipeline."""

    UPLOADING = "uploading"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class MessageRole(str, Enum):
    """Chat message authorship."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class SearchType(str, Enum):
    """Supported retrieval strategies."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class TokenType(str, Enum):
    """JWT token purpose discriminator."""

    ACCESS = "access"
    REFRESH = "refresh"
