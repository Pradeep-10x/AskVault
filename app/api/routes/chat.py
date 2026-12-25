"""Chat routes: buffered answer, conversation retrieval and SSE streaming."""

from __future__ import annotations

import json
import time
import uuid

from anyio import CancelScope
from fastapi import APIRouter, Query
from sse_starlette.sse import EventSourceResponse

from app.api.deps import CurrentUser, SessionDep
from app.core.enums import SearchType
from app.core.logging import get_logger
from app.schemas.chat import ChatRequest, ChatResponse, ConversationRead, MessageRead
from app.services.chat_service import ChatService
from app.telemetry.metrics import observe_llm

logger = get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    session: SessionDep,
    current_user: CurrentUser,
) -> ChatResponse:
    """Ask a question and receive a complete, source-grounded answer."""
    start = time.perf_counter()
    service = ChatService(session)
    try:
        conversation, message, citations = await service.answer(
            payload.project_id,
            current_user,
            payload.message,
            conversation_id=payload.conversation_id,
            search_type=payload.search_type,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
        )
    except Exception:
        observe_llm("buffered", "error", time.perf_counter() - start)
        raise
    observe_llm("buffered", "success", time.perf_counter() - start)

    return ChatResponse(
        conversation_id=conversation.id,
        message=MessageRead.model_validate(message),
        sources=citations,
    )


@router.get("")
async def list_chats(
    project_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> list[dict]:
    from app.repositories.conversation import ConversationRepository
    from app.services.project_service import ProjectService

    await ProjectService(session).get_for_user(project_id, current_user)
    rows = await ConversationRepository(session).list_for_user(
        current_user.id, project_id, limit=limit, offset=offset
    )
    return [{"id": row.id, "title": row.title, "updated_at": row.updated_at} for row in rows]


@router.put("/{conversation_id}/feedback/{message_id}")
async def flag_answer(
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    unsupported: bool = True,
) -> dict:
    from app.core.enums import MessageRole
    from app.core.exceptions import NotFoundError

    chat = await ChatService(session).get_conversation(conversation_id, current_user)
    for message in chat.messages:
        if message.id == message_id and message.role == MessageRole.ASSISTANT:
            message.unsupported = unsupported
            return {"unsupported": unsupported}
    raise NotFoundError("Answer not found")


@router.get("/{conversation_id}", response_model=ConversationRead)
async def get_conversation(
    conversation_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
) -> ConversationRead:
    """Return a conversation with its full message history and citations."""
    conversation = await ChatService(session).get_conversation(conversation_id, current_user)
    return ConversationRead.model_validate(conversation)


@router.post("/stream")
async def chat_stream(
    payload: ChatRequest,
    session: SessionDep,
    current_user: CurrentUser,
) -> EventSourceResponse:
    """Stream a source-grounded answer token-by-token over Server-Sent Events.

    Event sequence: ``metadata`` (conversation id + sources), a series of
    ``token`` events, then a terminal ``done`` event.
    """
    service = ChatService(session)

    async def event_generator():  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        try:
            async for event in service.stream_answer(
                payload.project_id,
                current_user,
                payload.message,
                conversation_id=payload.conversation_id,
                search_type=payload.search_type,
                top_k=payload.top_k,
                document_ids=payload.document_ids,
            ):
                yield {"event": event["event"], "data": json.dumps(event["data"])}
            observe_llm("stream", "success", time.perf_counter() - start)
        except Exception:
            observe_llm("stream", "error", time.perf_counter() - start)
            logger.exception("chat_stream_failed")
            await session.rollback()
            yield {
                "event": "error",
                "data": json.dumps({"message": "Could not finish the answer."}),
            }
        finally:
            with CancelScope(shield=True):
                await session.close()

    return EventSourceResponse(event_generator())


@router.get("/{conversation_id}/stream")
async def chat_stream_existing(
    conversation_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
    project_id: uuid.UUID = Query(...),
    message: str = Query(..., min_length=1, max_length=8000),
    search_type: SearchType = Query(default=SearchType.HYBRID),
    top_k: int = Query(default=5, ge=1, le=50),
) -> EventSourceResponse:
    """SSE stream a new turn within an existing conversation (browser EventSource).

    Browsers' native ``EventSource`` only issues GET requests, so this endpoint
    mirrors :func:`chat_stream` using query parameters and a path conversation id.
    """
    service = ChatService(session)

    async def event_generator():  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        try:
            async for event in service.stream_answer(
                project_id,
                current_user,
                message,
                conversation_id=conversation_id,
                search_type=search_type,
                top_k=top_k,
            ):
                yield {"event": event["event"], "data": json.dumps(event["data"])}
            observe_llm("stream", "success", time.perf_counter() - start)
        except Exception:
            observe_llm("stream", "error", time.perf_counter() - start)
            logger.exception("chat_stream_failed")
            await session.rollback()
            yield {
                "event": "error",
                "data": json.dumps({"message": "Could not finish the answer."}),
            }
        finally:
            with CancelScope(shield=True):
                await session.close()

    return EventSourceResponse(event_generator())
