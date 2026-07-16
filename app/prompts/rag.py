"""RAG prompt construction.

Prompt engineering is isolated here so it can be iterated on and tested
independently of the chat service. The system prompt instructs the model to
answer strictly from the supplied context and to cite sources by index.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.core.enums import MessageRole
from app.llm.base import ChatMessage

SYSTEM_PROMPT = (
    "You are a precise, helpful assistant answering questions using ONLY the "
    "context provided below. Follow these rules strictly:\n"
    "1. Base every claim on the provided context. If the answer is not contained "
    "in the context, say you don't have enough information.\n"
    "2. Be concise and factual. Do not invent facts, sources or numbers.\n"
    "3. Cite the sources you used with bracketed indices like [1], [2] that refer "
    "to the numbered context passages.\n"
    "4. If passages conflict, prefer the most specific and note the discrepancy."
)


@dataclass(slots=True)
class ContextPassage:
    """A retrieved passage rendered into the prompt with a citation index."""

    index: int
    document_name: str
    content: str


def _render_context(passages: Sequence[ContextPassage]) -> str:
    if not passages:
        return "No context passages were retrieved."
    blocks = [
        f"[{p.index}] (source: {p.document_name})\n{p.content.strip()}" for p in passages
    ]
    return "\n\n".join(blocks)


def build_rag_messages(
    question: str,
    passages: Sequence[ContextPassage],
    history: Sequence[ChatMessage] | None = None,
) -> list[ChatMessage]:
    """Assemble the full message list for a RAG completion.

    Structure: system prompt, prior conversation turns (for follow-ups), then a
    final user message combining the retrieved context with the question.
    """
    messages: list[ChatMessage] = [ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT)]

    if history:
        messages.extend(history)

    context_block = _render_context(passages)
    user_content = (
        f"Context passages:\n{context_block}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the context above and cite sources with [index]."
    )
    messages.append(ChatMessage(role=MessageRole.USER, content=user_content))
    return messages


def build_standalone_query_messages(
    question: str,
    history: Sequence[ChatMessage],
) -> list[ChatMessage]:
    """Prompt to rewrite a follow-up question into a standalone search query.

    Used to improve retrieval quality on multi-turn conversations by resolving
    pronouns/ellipsis against the recent history before embedding the query.
    """
    system = ChatMessage(
        role=MessageRole.SYSTEM,
        content=(
            "Given a conversation history and a follow-up question, rewrite the "
            "follow-up as a standalone search query that captures the user's intent. "
            "Return ONLY the rewritten query with no preamble."
        ),
    )
    rendered_history = "\n".join(f"{m.role.value}: {m.content}" for m in history)
    user = ChatMessage(
        role=MessageRole.USER,
        content=f"History:\n{rendered_history}\n\nFollow-up: {question}\n\nStandalone query:",
    )
    return [system, user]
