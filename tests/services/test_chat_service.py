"""Service tests for the RAG chat prompt assembly and streaming shape.

Focus on the pieces that don't require a database: passage/citation mapping and
the prompt builder wiring, plus the SSE event structure produced by the fake LLM.
"""

from __future__ import annotations

import uuid

import pytest

from app.prompts.rag import ContextPassage, build_rag_messages
from app.schemas.search import SearchResult
from app.services.chat_service import ChatService
from tests.fakes import FakeLLMProvider

pytestmark = pytest.mark.unit


def _result(name: str) -> SearchResult:
    return SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name=name,
        content=f"content from {name}",
        score=0.9,
        chunk_index=0,
    )


def test_to_passages_indexes_from_one() -> None:
    results = [_result("doc-a"), _result("doc-b")]
    passages = ChatService._to_passages(results)
    assert [p.index for p in passages] == [1, 2]
    assert passages[0].document_name == "doc-a"


def test_to_citations_preserves_provenance() -> None:
    results = [_result("doc-a")]
    citations = ChatService._to_citations(results)
    assert citations[0].document_id == results[0].document_id
    assert citations[0].chunk_id == results[0].chunk_id


def test_rag_prompt_contains_context_and_question() -> None:
    passages = [ContextPassage(index=1, document_name="doc", content="the earth is round")]
    messages = build_rag_messages("What shape is earth?", passages)
    assert messages[0].role.value == "system"
    user_content = messages[-1].content
    assert "the earth is round" in user_content
    assert "What shape is earth?" in user_content
    assert "[1]" in user_content or "[index]" in user_content


@pytest.mark.asyncio
async def test_fake_llm_streams_tokens() -> None:
    llm = FakeLLMProvider(answer="alpha beta gamma")
    tokens = [tok async for tok in llm.stream([])]
    assert "".join(tokens).strip() == "alpha beta gamma"


def test_citations_keep_passage_numbers_even_with_repeated_filenames():
    results = [_result("A"), _result("A"), _result("B")]
    passages = ChatService._to_citations(results)
    cited = ChatService._used("Facts [2] and [3]. Another [2], invalid [77].", passages)
    assert [c.index for c in cited] == [2, 3]
    assert cited[0].excerpt == results[1].content
    assert ChatService._used("No evidence", passages) == []
