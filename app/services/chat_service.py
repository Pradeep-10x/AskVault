"""RAG chat service.

Orchestrates the full question-answering flow:

    resolve/create conversation -> persist user turn -> retrieve context ->
    build prompt -> call the LLM (buffered or streamed) -> persist assistant
    turn with citations.

Both a buffered :meth:`answer` and a streaming :meth:`stream_answer` are exposed;
the streaming variant yields tokens for SSE and persists the full message once
the stream completes.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from time import perf_counter

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.enums import MessageRole, SearchType
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider
from app.llm.factory import get_llm_provider
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import User
from app.prompts.rag import ContextPassage, build_rag_messages, build_standalone_query_messages
from app.repositories.conversation import ConversationRepository
from app.repositories.message import MessageRepository
from app.schemas.chat import SourceCitation
from app.schemas.search import SearchResult
from app.services.project_service import ProjectService
from app.services.search_service import SearchService

logger = get_logger(__name__)
_NO_EVIDENCE = "I couldn’t find evidence in the selected documents to answer that question."

_HISTORY_TURNS = 8
_TITLE_MAX_LEN = 80


class ChatService:
    """Retrieval-augmented conversational question answering."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        llm: LLMProvider | None = None,
        search_service: SearchService | None = None,
    ) -> None:
        self.session = session
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)
        self.projects = ProjectService(session)
        self.search = search_service or SearchService(session)
        self.llm = llm or get_llm_provider()

    # ---------------------------------------------------- conversation setup
    async def _resolve_conversation(
        self,
        project_id: uuid.UUID,
        user: User,
        conversation_id: uuid.UUID | None,
        first_message: str,
    ) -> Conversation:
        """Load an existing conversation or create a new one for this project."""
        await self.projects.get_for_user(project_id, user)

        if conversation_id is not None:
            conversation = await self.conversations.get_owned(conversation_id, user.id)
            if conversation is None or conversation.project_id != project_id:
                raise NotFoundError("Conversation not found")
            return conversation

        title = first_message.strip()[:_TITLE_MAX_LEN] or "New conversation"
        conversation = Conversation(project_id=project_id, user_id=user.id, title=title)
        return await self.conversations.add(conversation)

    async def get_conversation(
        self,
        conversation_id: uuid.UUID,
        user: User,
    ) -> Conversation:
        conversation = await self.conversations.get_with_messages(conversation_id, user.id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        await self.projects.get_for_user(conversation.project_id, user)
        return conversation

    # ----------------------------------------------------------- retrieval
    async def _context(
        self,
        conversation: Conversation,
        message: str,
        search_type: SearchType,
        top_k: int,
        document_ids: list[uuid.UUID] | None,
    ) -> tuple[list[SearchResult], list[ChatMessage], str, bool, dict[str, float]]:
        begin = perf_counter()
        history = await self._history_messages(conversation.id)
        query = message
        if history and settings.rewrite_followups:
            try:
                rewritten = await self.llm.generate(
                    build_standalone_query_messages(message, history)
                )
                query = rewritten.strip()[:4000] or message
            except Exception:
                logger.warning("query_rewrite_failed", conversation_id=str(conversation.id))
        search_started = perf_counter()
        results, cached = await self.search.search(
            conversation.project_id,
            query,
            search_type=search_type,
            top_k=top_k,
            document_ids=document_ids,
        )
        if settings.min_rerank_score is not None:
            results = [
                r
                for r in results
                if r.rerank_score is None or r.rerank_score >= settings.min_rerank_score
            ]
        # Prior answers may contain material from outside the selected files.
        prompt = build_rag_messages(
            message, self._to_passages(results), [] if document_ids else history
        )
        return (
            results,
            prompt,
            query,
            cached,
            {
                "query_preparation": round((search_started - begin) * 1000, 2),
                "retrieval": round((perf_counter() - search_started) * 1000, 2),
            },
        )

    @staticmethod
    def _used(answer: str, passages: list[SourceCitation]) -> list[SourceCitation]:
        used = {int(n) for n in re.findall(r"\[([1-9][0-9]{0,3})\]", answer)}
        return [item for item in passages if item.index in used]

    async def _history_messages(self, conversation_id: uuid.UUID) -> list[ChatMessage]:
        history = await self.messages.recent_history(conversation_id, limit=_HISTORY_TURNS)
        return [
            ChatMessage(role=m.role, content=m.content)
            for m in history
            if m.role in (MessageRole.USER, MessageRole.ASSISTANT)
        ]

    @staticmethod
    def _to_passages(results: list[SearchResult]) -> list[ContextPassage]:
        return [
            ContextPassage(index=i + 1, document_name=r.document_name, content=r.content)
            for i, r in enumerate(results)
        ]

    @staticmethod
    def _to_citations(results: list[SearchResult]) -> list[SourceCitation]:
        return [
            SourceCitation(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_name=r.document_name,
                score=r.score,
                index=i,
                excerpt=r.content,
                version=r.version,
                location=r.location,
            )
            for i, r in enumerate(results, 1)
        ]

    async def _persist_turn(
        self,
        conversation: Conversation,
        user_message: str,
        assistant_message: str,
        citations: list[SourceCitation],
    ) -> Message:
        """Persist both the user and assistant messages atomically."""
        # Allocate adjacent sequence numbers under the conversation lock.
        await self.session.execute(
            select(Conversation.id).where(Conversation.id == conversation.id).with_for_update()
        )
        last = await self.session.scalar(
            select(func.max(Message.sequence)).where(Message.conversation_id == conversation.id)
        )
        conversation.updated_at = datetime.now(UTC)
        self.session.add(
            Message(
                sequence=(last or 0) + 1,
                conversation_id=conversation.id,
                role=MessageRole.USER,
                content=user_message,
            )
        )
        assistant = Message(
            sequence=(last or 0) + 2,
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content=assistant_message,
            citations=[c.model_dump(mode="json") for c in citations],
        )
        self.session.add(assistant)
        await self.session.flush()
        await self.session.refresh(assistant)
        return assistant

    # ------------------------------------------------------------- buffered
    async def answer(
        self,
        project_id: uuid.UUID,
        user: User,
        message: str,
        *,
        conversation_id: uuid.UUID | None = None,
        search_type: SearchType = SearchType.HYBRID,
        top_k: int = 5,
        document_ids: list[uuid.UUID] | None = None,
    ) -> tuple[Conversation, Message, list[SourceCitation]]:
        """Produce a complete answer and persist the conversation turn."""
        conversation = await self._resolve_conversation(project_id, user, conversation_id, message)
        results, prompt, _, _, _ = await self._context(
            conversation, message, search_type, top_k, document_ids
        )
        candidates = self._to_citations(results)
        answer_text = await self.llm.generate(prompt) if results else _NO_EVIDENCE
        citations = self._used(answer_text, candidates)
        assistant = await self._persist_turn(conversation, message, answer_text, citations)

        logger.info(
            "chat_answered",
            conversation_id=str(conversation.id),
            sources=len(citations),
        )
        return conversation, assistant, citations

    # ------------------------------------------------------------ streaming
    async def stream_answer(
        self,
        project_id: uuid.UUID,
        user: User,
        message: str,
        *,
        conversation_id: uuid.UUID | None = None,
        search_type: SearchType = SearchType.HYBRID,
        top_k: int = 5,
        document_ids: list[uuid.UUID] | None = None,
    ) -> AsyncIterator[dict]:
        """Yield SSE-ready event dicts: metadata, tokens, then a done event.

        The complete assistant message (and the user turn) are persisted after
        the token stream finishes.
        """
        conversation = await self._resolve_conversation(project_id, user, conversation_id, message)
        results, prompt, query, cached, timings = await self._context(
            conversation, message, search_type, top_k, document_ids
        )
        candidates = self._to_citations(results)
        # Emit metadata first so the client can render sources immediately.
        yield {
            "event": "metadata",
            "data": {
                "conversation_id": str(conversation.id),
                "sources": [c.model_dump(mode="json") for c in candidates],
                "query": query,
                "timings_ms": timings,
                "cached": cached,
                "results": [r.model_dump(mode="json") for r in results],
            },
        }

        collected: list[str] = []
        if results:
            async for token in self.llm.stream(prompt):
                collected.append(token)
                yield {"event": "token", "data": {"content": token}}
        else:
            collected.append(_NO_EVIDENCE)
            yield {"event": "token", "data": {"content": _NO_EVIDENCE}}

        answer_text = "".join(collected)
        citations = self._used(answer_text, candidates)
        assistant = await self._persist_turn(conversation, message, answer_text, citations)
        await self.session.commit()

        yield {
            "event": "done",
            "data": {
                "conversation_id": str(conversation.id),
                "message_id": str(assistant.id),
                "citations": [c.model_dump(mode="json") for c in citations],
            },
        }
