"""Authentication routes: register, login, refresh, logout.

Routes are thin: they parse the request, delegate to :class:`AuthService`, and
serialise the result. No business logic lives here.

Note: this module intentionally does *not* use ``from __future__ import
annotations``. The slowapi ``@limiter.limit`` decorator wraps the handlers, and
FastAPI must resolve their parameter annotations against this module's globals;
string (deferred) annotations would not resolve through the wrapper.
"""

from fastapi import APIRouter, Request, Response, status

from app.api.deps import CurrentUser, SessionDep
from app.core.rate_limit import limiter
from app.config import settings
from app.schemas.auth import (
    LoginRequest,
    LogoutResponse,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
)
from app.schemas.user import UserRead
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_auth)
async def register(
    request: Request,
    response: Response,
    payload: RegisterRequest,
    session: SessionDep,
) -> UserRead:
    """Create a new user account."""
    user = await AuthService(session).register(payload)
    return UserRead.model_validate(user)


@router.post("/login", response_model=TokenPair)
@limiter.limit(settings.rate_limit_auth)
async def login(
    request: Request,
    response: Response,
    payload: LoginRequest,
    session: SessionDep,
) -> TokenPair:
    """Exchange credentials for an access/refresh token pair."""
    return await AuthService(session).login(
        payload.email,
        payload.password,
        user_agent=request.headers.get("user-agent"),
        ip_address=request.client.host if request.client else None,
    )


@router.post("/refresh", response_model=TokenPair)
@limiter.limit(settings.rate_limit_auth)
async def refresh(
    request: Request,
    response: Response,
    payload: RefreshRequest,
    session: SessionDep,
) -> TokenPair:
    """Rotate a refresh token for a new token pair."""
    return await AuthService(session).refresh(
        payload.refresh_token,
        user_agent=request.headers.get("user-agent"),
        ip_address=request.client.host if request.client else None,
    )


@router.post("/logout", response_model=LogoutResponse)
async def logout(payload: RefreshRequest, session: SessionDep) -> LogoutResponse:
    """Revoke a refresh token, ending the session."""
    revoked = await AuthService(session).logout(payload.refresh_token)
    return LogoutResponse(revoked=revoked)


@router.get("/me", response_model=UserRead)
async def me(current_user: CurrentUser) -> UserRead:
    """Return the currently authenticated user."""
    return UserRead.model_validate(current_user)
