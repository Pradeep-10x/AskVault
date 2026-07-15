"""Service layer — orchestrates repositories, providers and cache.

All business rules live here. Routes call services; services never import FastAPI.
"""

from app.services.auth_service import AuthService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.indexing_service import IndexingService
from app.services.project_service import ProjectService
from app.services.search_service import SearchService

__all__ = [
    "AuthService",
    "ChatService",
    "DocumentService",
    "IndexingService",
    "ProjectService",
    "SearchService",
]
