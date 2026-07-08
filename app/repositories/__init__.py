"""Repository layer — the only place raw SQLAlchemy queries are written.

Services depend on repositories, never on the ORM directly. This keeps data
access testable, cacheable and swappable.
"""

from app.repositories.base import BaseRepository
from app.repositories.chunk import ChunkRepository
from app.repositories.conversation import ConversationRepository
from app.repositories.document import DocumentRepository
from app.repositories.embedding import EmbeddingRepository
from app.repositories.message import MessageRepository
from app.repositories.project import ProjectRepository
from app.repositories.refresh_token import RefreshTokenRepository
from app.repositories.search import SearchRepository
from app.repositories.user import UserRepository

__all__ = [
    "BaseRepository",
    "ChunkRepository",
    "ConversationRepository",
    "DocumentRepository",
    "EmbeddingRepository",
    "MessageRepository",
    "ProjectRepository",
    "RefreshTokenRepository",
    "SearchRepository",
    "UserRepository",
]
