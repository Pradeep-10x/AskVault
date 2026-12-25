# AskVault — AI RAG Backend

![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791)
![Celery](https://img.shields.io/badge/Celery-workers-37814A)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen%20%7C%20Gemini%20%7C%20Bedrock-8A2BE2)

An enterprise-grade **Retrieval Augmented Generation (RAG)** backend built with
FastAPI, PostgreSQL + pgvector and Celery. It ingests thousands of documents
(PDF, DOCX, TXT, Markdown and images via OCR), indexes them asynchronously into a
vector + full-text search store, and answers questions with streamed,
source-cited responses.

The LLM is **pluggable**: run it fully local and private with **Ollama**
(`llama3`, `qwen3`, `deepseek-r1`, `gemma`, …) or point it at a hosted,
pay-as-you-go endpoint — **Qwen / any OpenAI-compatible API**, **Google Gemini**,
or **AWS Bedrock** — via a single `LLM_PROVIDER` setting. Hosted providers need
no GPU, so the whole stack runs on a small box. Embeddings run locally with
**SentenceTransformers** (`BAAI/bge-small-en-v1.5` by default).

---

## Table of contents

1. [Feature highlights](#feature-highlights)
2. [Architecture](#architecture)
3. [Indexing pipeline](#indexing-pipeline)
4. [Folder structure](#folder-structure)
5. [Database schema](#database-schema)
6. [Setup](#setup)
7. [Choosing an LLM provider](#choosing-an-llm-provider)
8. [Deployment](#deployment)
9. [Environment variables](#environment-variables)
10. [Running workers](#running-workers)
11. [Running tests](#running-tests)
12. [API documentation](#api-documentation)
13. [Design decisions](#design-decisions)
14. [Future improvements](#future-improvements)

---

## Feature highlights

- **Clean architecture** — routes → services → repositories → models. Routes
  contain zero business logic; the ORM is never touched outside repositories.
- **JWT auth with refresh-token rotation** — access + refresh tokens, refresh
  tokens stored hashed and individually revocable; **RBAC** (`admin` / `user`).
- **Async indexing pipeline** — upload returns immediately (`202 Accepted`);
  extraction, OCR, chunking and embedding all run in Celery. Embeddings are
  **never** generated inside an HTTP request.
- **Hybrid search** — semantic (pgvector cosine + HNSW), keyword (PostgreSQL
  full-text search) and hybrid fusion via **Reciprocal Rank Fusion**.
- **Streaming RAG chat** — Server-Sent Events token streaming, persisted
  conversation history and source citations (chunk ids + document names).
- **Pluggable LLM providers** — swap between local **Ollama** and hosted
  **Qwen / OpenAI-compatible**, **Gemini** or **Bedrock** by changing one env
  var. `LLMProvider`/`EmbeddingProvider` abstractions with factory selection
  driven purely by configuration.
- **Runs small** — with a hosted LLM there's no GPU requirement; a lean
  [`docker-compose.min.yml`](docker-compose.min.yml) fits the whole stack on a
  ~4 GB box (Redis doubles as the Celery broker, so RabbitMQ is optional).
- **Production observability** — structured JSON logging (structlog) with
  per-request correlation ids, Prometheus metrics, health & readiness probes.
- **Security** — rate limiting, strict input & file validation, CORS, secrets
  from the environment only.

---

## Architecture

```
                         ┌──────────────────────────────────────────────┐
                         │                  Clients                      │
                         └───────────────┬──────────────────────────────┘
                                         │ HTTPS (JWT)
                                         ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                            FastAPI application                              │
│                                                                             │
│  Middleware:  RequestContext (request-id)  →  Prometheus  →  CORS           │
│                                                                             │
│  Routes ──────────► Services ──────────► Repositories ──────────► Models    │
│  (thin I/O)         (business logic)     (SQL only)              (ORM)       │
│                          │                                                   │
│        ┌─────────────────┼──────────────────┬───────────────────┐          │
│        ▼                 ▼                  ▼                   ▼            │
│  EmbeddingProvider   LLMProvider        RedisCache        RRF fusion        │
│  (SentenceTransf.)   (pluggable)        (search/emb)      (hybrid)          │
└─────────┬───────────────┬───────────────────┬───────────────────┬──────────┘
          │               │                   │                   │
          ▼               ▼                   ▼                   ▼
   ┌────────────┐   ┌────────────┐     ┌────────────┐      ┌────────────┐
   │ Postgres   │   │ LLM: local │     │   Redis    │      │  RabbitMQ  │
   │ + pgvector │   │ Ollama OR  │     │  (cache +  │      │  (broker;  │
   │            │   │ Qwen/Gemini│     │  broker)   │      │  optional) │
   └─────┬──────┘   └────────────┘     └────────────┘      └─────┬──────┘
         │                                                        │
         │                      Celery workers (queues)           │
         │        ┌───────────────────────────────────────────────┘
         ▼        ▼
   ┌──────────────────────────────────────────────────────────┐
   │  worker-ocr   │  worker-embedding  │  worker-indexing      │
   │  (Tesseract)  │  (SentenceTransf.) │  (pipeline + beat)    │
   └──────────────────────────────────────────────────────────┘

   Prometheus scrapes /api/v1/metrics
```

**Request flow (chat):** `POST /chat` → `ChatService` resolves the conversation,
`SearchService` retrieves context (semantic + keyword → RRF), `build_rag_messages`
assembles the prompt, the configured `LLMProvider` generates the answer, and both
turns are persisted with citations.

---

## Indexing pipeline

Indexing is fully asynchronous and idempotent. Each stage updates the document
status so progress and failures are observable through the documents API.

```
 POST /documents/upload
        │  validate type/size, store file, persist row (PROCESSING), commit
        ▼
 Celery task  tasks.index_document   (queue: indexing)
        │
        ├─► extract text  (PDF / DOCX / TXT / MD / image→Tesseract OCR)
        ├─► clean text    (normalise, collapse whitespace)
        ├─► chunk text    (fixed | recursive, size + overlap configurable)
        ├─► embed chunks  (SentenceTransformers, batched, off event loop)
        ├─► store chunks + embeddings (pgvector)
        └─► status = READY     (or FAILED with error, retried w/ backoff)
```

Status lifecycle: `UPLOADING → PROCESSING → READY` (or `→ FAILED`). Celery beat
periodically requeues `FAILED` documents so transient outages self-heal.

---

## Folder structure

```
app/
├── api/
│   ├── deps.py                 # DI: session, current user, RBAC guards
│   └── routes/                 # auth, projects, documents, search, chat, system
├── config/                     # Pydantic settings (single source of truth)
├── core/                       # security, logging, cache, exceptions, enums, rate limit
├── db/                         # declarative base, mixins, async session
├── middleware/                 # request-id / correlation middleware
├── models/                     # SQLAlchemy ORM models (8 tables)
├── repositories/               # data access (the only place SQL lives)
├── schemas/                    # Pydantic v2 request/response contracts
├── services/                   # business logic / orchestration
├── embeddings/                 # EmbeddingProvider → SentenceTransformerProvider
├── llm/                        # LLMProvider → Ollama / OpenAI-compatible / Gemini / Bedrock
├── search/                     # Reciprocal Rank Fusion
├── prompts/                    # RAG prompt construction
├── telemetry/                  # Prometheus metrics + middleware
├── utils/                      # chunking, extraction, cleaning, validation, storage
├── workers/                    # Celery app, runtime bridge
│   └── tasks/                  # indexing + maintenance tasks
└── main.py                     # ASGI app factory / composition root
alembic/                        # migrations (initial schema)
tests/                          # unit, services, repositories, api, workers
Dockerfile / docker-compose.yml # one-command stack
```

---

## Database schema

UUID primary keys, audit timestamps (`created_at`/`updated_at`), soft deletes
(`deleted_at`), foreign keys, unique constraints and purpose-built indexes.

```
users (id, email⧉, full_name, hashed_password, role, is_active, …)
  │ 1─N owns
  ├── refresh_tokens (id, user_id→users, jti⧉, token_hash⧉, expires_at, revoked, …)
  └── projects (id, owner_id→users, name, description, uq(owner_id,name), …)
        │ 1─N
        ├── documents (id, project_id→projects, filename, mime_type, size_bytes,
        │              status, chunk_count, uploaded_at, processed_at, …)
        │     │ 1─N
        │     └── chunks (id, document_id→documents, project_id→projects,
        │                 chunk_index, content, content_tsv[GIN],
        │                 uq(document_id,chunk_index), …)
        │           │ 1─1
        │           └── embeddings (id, chunk_id→chunks⧉, project_id→projects,
        │                           vector[HNSW cosine], model, …)
        └── conversations (id, project_id→projects, user_id→users, title, …)
              │ 1─N
              └── messages (id, conversation_id→conversations, role, content,
                            citations[JSONB], …)
```

Key indexes:
- `ix_embeddings_vector_hnsw` — HNSW index (`vector_cosine_ops`) for ANN search.
- `ix_chunks_content_tsv` — GIN index over the generated `tsvector` for FTS.
- Composite indexes on `(project_id, status)`, `(project_id, document_id)`, etc.

---

## Setup

### Prerequisites
- Docker + Docker Compose (the only hard requirement for the full stack).
- RAM: ~4 GB with a **hosted** LLM (Qwen/Gemini/Bedrock); ~8 GB if running
  **Ollama** locally. The embedding model needs ~1–1.5 GB either way.

### One-command startup

```bash
cp .env.example .env
# edit .env: at minimum set SECRET_KEY (openssl rand -hex 32)

docker compose up -d --build
```

This starts PostgreSQL (pgvector), Redis, RabbitMQ, Ollama, the API, all three
Celery workers, the beat scheduler and Prometheus. The API container runs
`alembic upgrade head` on boot.

If using **Ollama** (the default), pull a model the first time:

```bash
make pull-model            # pulls $OLLAMA_MODEL (default: llama3)
# or:  docker compose exec ollama ollama pull llama3
```

> Prefer a hosted LLM? Set `LLM_PROVIDER=openai` (Qwen) / `gemini` / `bedrock`
> with the matching key in `.env` — no model pull, no GPU. See
> [Choosing an LLM provider](#choosing-an-llm-provider).

Verify:

```bash
curl localhost:8000/api/v1/health     # {"status":"ok"}
curl localhost:8000/api/v1/ready      # dependency readiness
open http://localhost:8000/docs       # interactive Swagger UI
```

### Local development (without Docker for the app)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# Bring up infra only:
docker compose up -d postgres redis rabbitmq ollama

export POSTGRES_HOST=localhost REDIS_HOST=localhost RABBITMQ_HOST=localhost
export OLLAMA_BASE_URL=http://localhost:11434

alembic upgrade head
make dev        # uvicorn --reload
make worker     # Celery worker (all queues)
```

---

## Choosing an LLM provider

Set `LLM_PROVIDER` and the matching keys in `.env`. Everything else is identical.

| Provider | `LLM_PROVIDER` | Key config | Notes |
| --- | --- | --- | --- |
| **Ollama** (local) | `ollama` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL` | Private, free, needs RAM/GPU |
| **Qwen / OpenAI-compatible** | `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | Works with OpenAI, Qwen/DashScope, OpenRouter, DeepSeek, vLLM |
| **Google Gemini** | `gemini` | `GEMINI_API_KEY`, `GEMINI_MODEL` | Managed, free tier |
| **AWS Bedrock** | `bedrock` | `BEDROCK_MODEL_ID`, `AWS_REGION` | Credentials via the standard AWS chain |

Example — **Qwen cloud** (hosted, no GPU):

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=qwen-plus
OPENAI_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
```

---

## Deployment

The full dev stack is `docker-compose.yml`. Two production variants are provided:

| File | Stack | Use when |
| --- | --- | --- |
| `docker-compose.prod.yml` | Caddy (TLS) + Postgres + Redis + RabbitMQ + API (4 workers) + 3 Celery workers + beat + optional Ollama | Higher throughput / self-hosted LLM |
| [`docker-compose.min.yml`](docker-compose.min.yml) | Caddy + Postgres + Redis + API (1 worker) + 1 combined worker (beat folded in) | **Minimum footprint** (~4 GB) with a hosted LLM |

The minimal stack drops RabbitMQ (Redis is the broker) and holds a single copy of
the embedding model in each of the API and worker — no GPU needed.

```bash
# On a fresh Ubuntu box (target ~4 GB RAM, e.g. t3.medium / Hetzner CX22)
curl -fsSL https://get.docker.com | sh
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp && sudo ufw --force enable

git clone https://github.com/Pradeep-10x/AskVault.git && cd AskVault
cp deploy/.env.prod.example .env
# edit .env: DOMAIN, CORS_ORIGINS, SECRET_KEY, POSTGRES_PASSWORD,
#            LLM_PROVIDER=openai + OPENAI_* (Qwen), etc.

docker compose -f docker-compose.min.yml up -d --build
curl https://<your-domain>/api/v1/health     # {"status":"ok"}
```

Point a DNS `A` record at the server first so Caddy can obtain a TLS certificate.
Only ports 80/443 (and SSH) are exposed; Postgres/Redis stay on the internal
network.

---

## Environment variables

All configuration is loaded from the environment via `app/config/settings.py`.
See [`.env.example`](.env.example) for the full annotated list. Highlights:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | — | JWT signing key (**required in prod**) |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token TTL |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token TTL |
| `RATE_LIMIT_DEFAULT` / `RATE_LIMIT_AUTH` | `100/minute` / `10/minute` | Rate limits |
| `POSTGRES_*` | — | Database connection |
| `REDIS_*`, `CACHE_TTL_SECONDS`, `EMBEDDING_CACHE_TTL_SECONDS` | — | Cache |
| `RABBITMQ_*` | — | Celery broker (default) |
| `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND` | — | Optional overrides — set to `redis://…` to drop RabbitMQ |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `BAAI/bge-small-en-v1.5` / `384` | Embeddings |
| `LLM_PROVIDER` | `ollama` | LLM backend: `ollama` \| `openai` \| `gemini` \| `bedrock` |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `llama3` / … | Local Ollama (when `LLM_PROVIDER=ollama`) |
| `OPENAI_API_KEY` / `OPENAI_MODEL` / `OPENAI_BASE_URL` | — | OpenAI-compatible incl. Qwen/DashScope (`LLM_PROVIDER=openai`) |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | — | Google Gemini (`LLM_PROVIDER=gemini`) |
| `BEDROCK_MODEL_ID` / `AWS_REGION` | — | AWS Bedrock (`LLM_PROVIDER=bedrock`) |
| `CHUNK_STRATEGY` / `CHUNK_SIZE` / `CHUNK_OVERLAP` | `recursive` / `800` / `120` | Chunking |
| `SEARCH_DEFAULT_TOP_K` / `SEARCH_MAX_TOP_K` / `RRF_K` | `5` / `50` / `60` | Search |
| `MAX_UPLOAD_SIZE_MB` | `25` | Upload guard |
| `LOG_JSON` / `LOG_LEVEL` / `METRICS_ENABLED` | `true` / `INFO` / `true` | Observability |

> Changing `EMBEDDING_MODEL` implies changing `EMBEDDING_DIMENSION` to match the
> model's output size; regenerate the initial migration / re-index afterwards.

---

## Running workers

Three dedicated queues isolate workloads with different resource profiles:

| Queue | Task | Docker service |
| --- | --- | --- |
| `indexing` | `tasks.index_document`, `tasks.retry_failed_documents` | `worker-indexing` |
| `embedding` | embedding-heavy work | `worker-embedding` |
| `ocr` | Tesseract OCR | `worker-ocr` |

```bash
# All queues in one worker (local dev):
celery -A app.workers.celery_app.celery_app worker -Q indexing,embedding,ocr -l info

# Beat scheduler (periodic FAILED-document retries):
celery -A app.workers.celery_app.celery_app beat -l info
```

In Docker these run as `worker-indexing`, `worker-embedding`, `worker-ocr` and
`beat`, all started by `docker compose up`.

---

## Running tests

```bash
pip install -r requirements-dev.txt
pytest                       # full suite
pytest -m unit               # pure unit tests (no infra needed)
pytest --cov=app             # with coverage
```

The suite covers **unit** (chunking, RRF, security, cleaning, validation),
**service** (hybrid fusion + caching, prompt assembly), **worker** (indexing
retry / permanent-failure control flow), **repository** and **API** tests.

Repository and API integration tests require a PostgreSQL database and are
**skipped automatically** when none is reachable, so `pytest` is green on a bare
checkout. To run them, point `TEST_DATABASE_URL` at a pgvector-enabled database:

```bash
docker compose up -d postgres
createdb -h localhost -U rag rag_test   # or let the fixture create the schema
export TEST_DATABASE_URL="postgresql+asyncpg://rag:rag_password@localhost:5432/rag_test"
pytest -m integration
```

---

## API documentation

Interactive docs: **`/docs`** (Swagger UI) and **`/redoc`**. All endpoints are
served under the `API_V1_PREFIX` (default `/api/v1`).

### Authentication
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/auth/register` | Create an account |
| `POST` | `/auth/login` | Obtain access + refresh tokens |
| `POST` | `/auth/refresh` | Rotate refresh token → new pair |
| `POST` | `/auth/logout` | Revoke a refresh token |
| `GET`  | `/auth/me` | Current authenticated user |

### Projects
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/projects` | Create a project |
| `GET`  | `/projects` | List your projects (paginated) |
| `GET`  | `/projects/{id}` | Get a project |
| `PUT`  | `/projects/{id}` | Update a project |
| `DELETE` | `/projects/{id}` | Soft-delete a project |

### Documents
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/documents/upload` | Upload (multipart) → `202`, queues indexing |
| `GET`  | `/documents?project_id=…` | List documents (filter by `status`) |
| `GET`  | `/documents/{id}` | Get a document + indexing state |
| `DELETE` | `/documents/{id}` | Delete document, chunks, embeddings, file |

### Search
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/search` | `semantic` \| `keyword` \| `hybrid`, `top_k`, doc filter |

### Chat
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/chat` | Ask a question, get a cited answer |
| `GET`  | `/chat/{conversation_id}` | Full conversation history |
| `POST` | `/chat/stream` | SSE stream (metadata → tokens → done) |
| `GET`  | `/chat/{conversation_id}/stream` | SSE stream (browser `EventSource`) |

### System
| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness (DB, cache, LLM) |
| `GET` | `/metrics` | Prometheus exposition |

### Example: end-to-end

```bash
API=http://localhost:8000/api/v1

# 1. Register + login
curl -s -X POST $API/auth/register -H 'content-type: application/json' \
  -d '{"email":"me@example.com","password":"supersecret1"}'
TOKEN=$(curl -s -X POST $API/auth/login -H 'content-type: application/json' \
  -d '{"email":"me@example.com","password":"supersecret1"}' | jq -r .access_token)

# 2. Create a project
PID=$(curl -s -X POST $API/projects -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"name":"Handbook"}' | jq -r .id)

# 3. Upload a document (queued for async indexing)
curl -s -X POST $API/documents/upload -H "authorization: Bearer $TOKEN" \
  -F "project_id=$PID" -F "file=@handbook.pdf"

# 4. Hybrid search (after indexing reaches READY)
curl -s -X POST $API/search -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d "{\"project_id\":\"$PID\",\"query\":\"refund policy\",\"search_type\":\"hybrid\",\"top_k\":5}"

# 5. Ask a question
curl -s -X POST $API/chat -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d "{\"project_id\":\"$PID\",\"message\":\"What is the refund policy?\"}"
```

---

## Design decisions

- **pgvector + PostgreSQL FTS in one store.** A single database backs both
  semantic and keyword retrieval, so hybrid search needs no second system and
  results are transactionally consistent with the documents that produced them.
- **RRF for hybrid ranking.** Cosine similarity and `ts_rank` are not comparable;
  RRF fuses the two *rankings* (not scores) — robust and parameter-light.
- **1:1 chunk↔embedding split.** Vectors live in their own table so the HNSW
  index and its maintenance cost stay isolated from the chunk content table.
- **Short-lived engine per Celery task.** Avoids the asyncpg "future attached to
  a different event loop" pitfall when bridging sync tasks to async data access.
- **Provider abstractions + factories.** Adding an OpenAI-compatible endpoint or
  a hosted embedding server is a new class + one factory branch — no call-site
  changes.

---

## Future improvements

- **Reranking** — add a cross-encoder rerank stage after RRF for higher precision.
- **Object storage** — swap local disk for S3/GCS behind the `storage` module.
- **Streaming ingestion** — chunked/multipart uploads for very large files.
- **Per-tenant quotas & usage metering** — billing-grade counters per project.
- **Multi-vector / late-interaction** (ColBERT-style) retrieval option.
- **Answer evaluation** — automated groundedness / citation-coverage scoring.
- **Horizontal scaling** — pgvector read replicas and partitioned embeddings by
  project for very large corpora.
- **OpenTelemetry traces** — end-to-end spans across API → workers → providers.
```


## Document versions and retrieval evaluation

Uploads report their indexing status in the Documents panel. Celery Beat
redelivers overdue indexing jobs and cleans up deleted files. Keep Beat and at
least one indexing worker running alongside the API.

Use **Replace** on a ready document to index a new version. Existing queries
use the previous version until indexing succeeds. Citations keep their passage
excerpt and version number. The original from a replaced version remains
available for `RETIRED_VERSION_DAYS` days. Explicitly deleted documents are
removed by the cleanup task.

Select files in the Documents panel to limit chat to those files. Expand
**Inspect retrieval** below an answer to see its query, ranks, and timings.
Use the [evaluation guide](evaluation/README.md) to compare keyword, semantic,
hybrid, and reranked results on a repeatable corpus.
