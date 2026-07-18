"""Versioned API routers aggregated into a single router."""

from fastapi import APIRouter

from app.api.routes import auth, chat, documents, projects, search, system

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(projects.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(chat.router)
api_router.include_router(system.router)

__all__ = ["api_router"]
