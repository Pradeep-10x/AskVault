"""Centralised, strongly-typed application configuration.

All configuration is loaded from environment variables (or an ``.env`` file in
local development). Nothing in the codebase should read ``os.environ`` directly;
everything goes through :class:`Settings` so that configuration is validated
once, cached, and trivially mockable in tests.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Deployment environment identifiers."""

    LOCAL = "local"
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class ChunkStrategy(str, Enum):
    """Supported text chunking strategies."""

    FIXED = "fixed"
    RECURSIVE = "recursive"


class Settings(BaseSettings):
    """Runtime configuration resolved from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # ----------------------------------------------------------------- app
    app_name: str = Field(default="AI RAG Backend")
    app_env: Environment = Field(default=Environment.PRODUCTION)
    debug: bool = Field(default=False)
    api_v1_prefix: str = Field(default="/api/v1")
    # Stored as a raw comma-separated string to avoid pydantic-settings' JSON
    # decoding of list fields from the environment. Consumers use
    # ``cors_origins`` (computed) for the parsed list.
    cors_origins_raw: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")

    # -------------------------------------------------------------- security
    secret_key: str = Field(default="insecure-development-key-change-me", min_length=16)
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=30, ge=1)
    refresh_token_expire_days: int = Field(default=7, ge=1)

    rate_limit_default: str = Field(default="100/minute")
    rate_limit_auth: str = Field(default="10/minute")

    # -------------------------------------------------------------- postgres
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_user: str = Field(default="rag")
    postgres_password: str = Field(default="rag_password")
    postgres_db: str = Field(default="rag")

    # ----------------------------------------------------------------- redis
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)
    cache_ttl_seconds: int = Field(default=3600, ge=0)
    embedding_cache_ttl_seconds: int = Field(default=86400, ge=0)

    # -------------------------------------------------------------- rabbitmq
    rabbitmq_host: str = Field(default="localhost")
    rabbitmq_port: int = Field(default=5672)
    rabbitmq_user: str = Field(default="rag")
    rabbitmq_password: str = Field(default="rag_password")
    rabbitmq_vhost: str = Field(default="/")

    # Optional explicit Celery URLs. When set they take precedence over the
    # RabbitMQ-derived broker (e.g. use Redis as the broker to drop RabbitMQ).
    celery_broker_url_override: str = Field(default="", alias="CELERY_BROKER_URL")
    celery_result_backend_override: str = Field(default="", alias="CELERY_RESULT_BACKEND")

    # ------------------------------------------------------------ embeddings
    embedding_provider: Literal["sentence_transformer"] = Field(default="sentence_transformer")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dimension: int = Field(default=384, ge=1)
    embedding_device: str = Field(default="cpu")
    embedding_batch_size: int = Field(default=32, ge=1)

    # ------------------------------------------------------------------- llm
    llm_provider: Literal["ollama", "gemini", "bedrock", "openai"] = Field(default="ollama")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1)
    llm_timeout_seconds: int = Field(default=120, ge=1)

    # Ollama (local LLM runtime).
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3")

    # Google Gemini (hosted LLM). ``gemini_api_key`` is required when
    # ``llm_provider=gemini`` and must come from the environment only.
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.0-flash")
    gemini_base_url: str = Field(default="https://generativelanguage.googleapis.com/v1beta")

    # OpenAI-compatible endpoint (hosted LLM). Works with OpenAI itself and any
    # vendor speaking the same ``/chat/completions`` contract — e.g. Alibaba
    # Qwen/DashScope, OpenRouter, DeepSeek, vLLM. ``openai_api_key`` is required
    # when ``llm_provider=openai`` and must come from the environment only.
    # For Qwen cloud set:
    #   openai_base_url=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
    #   openai_model=qwen-plus
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_base_url: str = Field(default="https://api.openai.com/v1")

    # AWS Bedrock (hosted LLM, billed to your AWS account). Credentials resolve
    # from the standard AWS chain (env vars / IAM role); the explicit keys below
    # are optional and only used if provided.
    bedrock_model_id: str = Field(default="amazon.nova-lite-v1:0")
    aws_region: str = Field(default="us-east-1")
    aws_access_key_id: str = Field(default="")
    aws_secret_access_key: str = Field(default="")

    # -------------------------------------------------------------- chunking
    chunk_strategy: ChunkStrategy = Field(default=ChunkStrategy.RECURSIVE)
    chunk_size: int = Field(default=800, ge=64)
    chunk_overlap: int = Field(default=120, ge=0)

    # ---------------------------------------------------------------- search
    retired_version_days: int = Field(default=30, ge=0, le=365)
    min_rerank_score: float | None = None
    reranker_model: str = ""
    rewrite_followups: bool = True
    hybrid_max_per_document: int = Field(default=2, ge=1)
    hybrid_candidates: int = Field(default=20, ge=1, le=200)
    search_default_top_k: int = Field(default=5, ge=1)
    search_max_top_k: int = Field(default=50, ge=1)
    rrf_k: int = Field(default=60, ge=1)

    # --------------------------------------------------------------- uploads
    upload_dir: str = Field(default="/app/storage/uploads")
    max_upload_size_mb: int = Field(default=25, ge=1)

    # ------------------------------------------------------------------- ocr
    tesseract_cmd: str = Field(default="/usr/bin/tesseract")
    ocr_language: str = Field(default="eng")

    # --------------------------------------------------------- observability
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=True)
    metrics_enabled: bool = Field(default=True)

    # --------------------------------------------------------------- testing
    # When set (typically in tests) it overrides the async database URL and
    # disables external service integrations that require infrastructure.
    database_url_override: str | None = Field(default=None)

    # ------------------------------------------------------------ validators
    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap(cls, value: int, info) -> int:  # type: ignore[no-untyped-def]
        chunk_size = info.data.get("chunk_size", 800)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    # ------------------------------------------------------- computed props
    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origins(self) -> list[str]:
        """Parsed list of allowed CORS origins."""
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def async_database_url(self) -> str:
        """Async SQLAlchemy connection string (asyncpg driver)."""
        if self.database_url_override:
            return self.database_url_override
        return str(
            PostgresDsn.build(
                scheme="postgresql+asyncpg",
                username=self.postgres_user,
                password=self.postgres_password,
                host=self.postgres_host,
                port=self.postgres_port,
                path=self.postgres_db,
            )
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sync_database_url(self) -> str:
        """Synchronous connection string (psycopg) used by Alembic."""
        return str(
            PostgresDsn.build(
                scheme="postgresql+psycopg2",
                username=self.postgres_user,
                password=self.postgres_password,
                host=self.postgres_host,
                port=self.postgres_port,
                path=self.postgres_db,
            )
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def redis_url(self) -> str:
        """Redis connection string used for caching."""
        return str(
            RedisDsn.build(
                scheme="redis",
                host=self.redis_host,
                port=self.redis_port,
                path=str(self.redis_db),
            )
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def celery_broker_url(self) -> str:
        """Celery broker URL.

        Defaults to RabbitMQ (AMQP), but ``CELERY_BROKER_URL`` can override it —
        e.g. ``redis://localhost:6379/2`` for a RabbitMQ-free / Docker-free
        deployment that reuses Redis as the broker.
        """
        if self.celery_broker_url_override:
            return self.celery_broker_url_override
        return (
            f"amqp://{self.rabbitmq_user}:{self.rabbitmq_password}"
            f"@{self.rabbitmq_host}:{self.rabbitmq_port}/{self.rabbitmq_vhost.lstrip('/')}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def celery_result_backend(self) -> str:
        """Celery result backend (Redis, separate logical DB)."""
        if self.celery_result_backend_override:
            return self.celery_result_backend_override
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db + 1}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.app_env == Environment.PRODUCTION


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance.

    Cached so the ``.env`` file and environment are parsed exactly once per
    process. Tests can clear the cache via ``get_settings.cache_clear()``.
    """
    return Settings()


# Module-level singleton for convenient imports.
settings: Settings = get_settings()
