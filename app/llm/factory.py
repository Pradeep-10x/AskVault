"""LLM provider factory driven by ``settings.llm_provider``."""

from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.core.exceptions import AppError
from app.llm.base import LLMProvider
from app.llm.bedrock import BedrockProvider
from app.llm.gemini import GeminiProvider
from app.llm.ollama import OllamaProvider
from app.llm.openai_compatible import OpenAICompatibleProvider


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Resolve the configured LLM provider (singleton per process)."""
    provider = settings.llm_provider
    if provider == "ollama":
        return OllamaProvider()
    if provider == "gemini":
        return GeminiProvider()
    if provider == "bedrock":
        return BedrockProvider()
    if provider == "openai":
        return OpenAICompatibleProvider()
    raise AppError(f"Unknown LLM provider: {provider}")
