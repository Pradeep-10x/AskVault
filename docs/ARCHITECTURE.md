# AI RAG Backend — Deep Architecture & Internals

> A complete, ground-up explanation of how this project works: the ideas, the
> flow of data, the internal mechanisms, and *why* each piece exists.
> Written to be readable even if this is your first backend.

---

## Table of contents

1. [What this project is (the 1-minute version)](#1-what-this-project-is)
2. [Jargon buster (read this first)](#2-jargon-buster)
3. [The technology stack — what & why](#3-the-technology-stack)
4. [System architecture (the running processes)](#4-system-architecture)
5. [Code architecture (the layers)](#5-code-architecture-the-layers)
6. [The data model (8 tables)](#6-the-data-model)
7. [Flow A — Indexing a document (deep)](#7-flow-a--indexing-a-document)
8. [Flow B — Asking a question / RAG (deep)](#8-flow-b--asking-a-question-rag)
9. [Deep dives on the hard parts](#9-deep-dives-on-the-hard-parts)
   - [9.1 Embeddings & vectors](#91-embeddings--vectors)
   - [9.2 Semantic search (pgvector)](#92-semantic-search-pgvector)
   - [9.3 Keyword search (Postgres full-text)](#93-keyword-search-postgres-full-text)
   - [9.4 Hybrid search & Reciprocal Rank Fusion](#94-hybrid-search--reciprocal-rank-fusion)
   - [9.5 Chunking](#95-chunking)
   - [9.6 The prompt](#96-the-prompt)
   - [9.7 Streaming (SSE)](#97-streaming-sse)
   - [9.8 Background jobs (Celery)](#98-background-jobs-celery)
   - [9.9 Authentication & security](#99-authentication--security)
   - [9.10 Caching](#910-caching)
   - [9.11 Provider abstraction (swapping AI vendors)](#911-provider-abstraction)
   - [9.12 Errors, logging & metrics](#912-errors-logging--metrics)
10. [The request lifecycle (middleware)](#10-the-request-lifecycle)
11. [Configuration reference (.env)](#11-configuration-reference)
12. [How to run it locally](#12-how-to-run-it-locally)
13. [File-by-file map](#13-file-by-file-map)

---

## 1. What this project is

**You upload documents. Later you ask questions in plain English, and the system
answers using only what's inside your documents — and tells you which document it
used.**

This is **RAG = Retrieval-Augmented Generation**:

- **Retrieval** — find the paragraphs in your files relevant to the question.
- **Augmented** — inject those paragraphs into the question.
- **Generation** — a local AI model writes the final answer, grounded in that context.

Why not just ask a chatbot directly? A raw model doesn't know your private files and
will confidently make things up ("hallucinate"). RAG forces it to answer from real,
retrieved text and cite sources.

The entire product is just **two flows**:

| Flow | Trigger | Result |
|------|---------|--------|
| **A. Indexing** | You upload a file | File → text → chunks → vectors, stored & searchable |
| **B. Chat** | You ask a question | Retrieve chunks → build prompt → stream a cited answer |

Everything else (auth, projects, queues, cache, logging) exists to make those two
flows safe, fast and reliable.

---

## 2. Jargon buster

Keep this handy; every term below appears later.

| Term | Plain meaning |
|------|---------------|
| **Chunk** | A small slice (~800 chars) of a document. We search chunks, not whole files. |
| **Embedding / vector** | A list of 384 numbers representing the *meaning* of a piece of text. Similar meaning → similar numbers. |
| **pgvector** | A PostgreSQL add-on that stores vectors and finds the "nearest" ones fast. |
| **Cosine similarity** | A number (−1..1) measuring how similar two vectors' *directions* are. Higher = more alike. |
| **Semantic search** | Finding text by meaning (via embeddings). |
| **Keyword search / FTS** | Finding text by exact words (Postgres full-text search). |
| **Hybrid search** | Doing both and merging the results. |
| **RRF** | Reciprocal Rank Fusion — the math that merges two ranked lists fairly. |
| **LLM** | Large Language Model — the AI that writes answers. Here: Ollama running `llama3.2:3b`. |
| **Prompt** | The full instruction + context + question we send the LLM. |
| **SSE** | Server-Sent Events — a one-way stream so answers appear word-by-word. |
| **Celery** | A background-job runner for slow work (so the web request stays fast). |
| **Redis** | In-memory store used here as (1) Celery's job queue and (2) a cache. |
| **JWT** | JSON Web Token — a signed string proving who you are on each request. |
| **Repository** | The only code allowed to talk to the database. |
| **Service** | The code holding the business logic / decisions. |
| **Provider / factory** | Interchangeable backends (Ollama/Gemini/Bedrock) chosen by config. |

---

## 3. The technology stack

| Layer | Technology | Why it's used |
|-------|-----------|---------------|
| Web framework | **FastAPI** (ASGI, `uvicorn`) | Async, fast, automatic validation & OpenAPI docs |
| Language | **Python 3.13** | Ecosystem for ML/embeddings; async support |
| Validation | **Pydantic v2** | Strongly-typed request/response & settings |
| Database | **PostgreSQL 18** | Reliable relational store |
| Vector search | **pgvector** (built from source for PG18) | Nearest-neighbour search *inside* Postgres — no separate vector DB |
| ORM | **SQLAlchemy 2.0 (async)** + **asyncpg** | Async DB access, models, queries |
| Migrations | **Alembic** | Versioned schema changes |
| Background jobs | **Celery** | Runs indexing off the HTTP request |
| Broker + cache | **Redis** | Job queue for Celery **and** result/embedding cache |
| Embeddings | **sentence-transformers** (`BAAI/bge-small-en-v1.5`) | Local, free, 384-dim vectors, no API key |
| LLM | **Ollama** (`llama3.2:3b`) | Local, free chat model; provider is swappable |
| Auth | **JWT** + **bcrypt** | Stateless access tokens, hashed passwords |
| Streaming | **sse-starlette** | Token-by-token answers over SSE |
| Logging | **structlog** | JSON structured logs with request IDs |
| Metrics | **prometheus-client** | Counters/latencies at `/metrics` |
| Rate limiting | **slowapi** | Throttles abusive callers |
| Frontend | Single `frontend/index.html` | Zero-build client served by FastAPI |

**Design constraints that shaped this:** no OpenAI (use local/self-hosted models),
embeddings via sentence-transformers, vectors only in pgvector (no Pinecone/Chroma),
and providers abstracted so the AI vendor is a config switch.

---

## 4. System architecture

At runtime, several cooperating processes are alive:

```
                                 ┌──────────────────────────┐
      Browser (frontend/  ─────► │  FastAPI  (uvicorn)      │  the web server
      index.html)           HTTP │  app.main:app  :8000     │  answers requests
                                 └───┬───────────────┬──────┘
                                     │               │
                         reads/writes│               │drops job ticket
                                     ▼               ▼
                        ┌────────────────────┐   ┌─────────────────┐
                        │ PostgreSQL 18 +    │   │ Redis           │
                        │ pgvector           │   │ (queue + cache) │
                        │ users, projects,   │   └────────┬────────┘
                        │ documents, chunks, │            │ picks up ticket
                        │ embeddings, chats  │            ▼
                        └─────────▲──────────┘   ┌─────────────────┐
                                  │              │ Celery worker    │
                     stores chunks│              │ (indexing) does  │
                     & vectors    └──────────────┤ the slow pipeline│
                                                 └────────┬─────────┘
                                                          │ calls
                                                          ▼
                                              (embeddings run in-process,
                                               sentence-transformers on CPU)

      For chat answers, FastAPI calls ─────►  Ollama (llama3.2:3b)  :11434
```

- **FastAPI** handles all HTTP: auth, projects, upload, search, chat.
- **PostgreSQL + pgvector** is the single source of truth *and* the vector index.
- **Redis** is both the Celery message queue and the cache for query embeddings/results.
- **Celery worker** performs indexing in the background.
- **Ollama** is a separate local server that runs the language model.

> Note: Celery's default config names RabbitMQ as broker, but this deployment
> overrides `CELERY_BROKER_URL`/`CELERY_RESULT_BACKEND` to **Redis**, so RabbitMQ
> isn't needed. See [app/config/settings.py](../app/config/settings.py).

---

## 5. Code architecture (the layers)

The code is split into strict layers. Each layer only talks to the one below it.
This is "clean architecture": **routes never hold business logic; only repositories
touch the database.**

```
HTTP request
   │
   ▼
1. ROUTES        app/api/routes/*.py      Parse & validate input, check auth,
   │                                       shape the HTTP response. No logic.
   ▼
2. SERVICES      app/services/*.py         Business logic & orchestration
   │                                       (retrieve → prompt → LLM → persist).
   ▼
3. REPOSITORIES  app/repositories/*.py     The ONLY DB access. "get", "save", "search".
   │
   ▼
4. MODELS        app/models/*.py           Table definitions (columns, relations).
   │
   ▼
PostgreSQL
```

Supporting building blocks:

- **Dependency Injection** — [app/api/deps.py](../app/api/deps.py) provides
  `SessionDep` (a request-scoped DB session) and `CurrentUser` (the authenticated
  user) to any route via FastAPI's `Depends`. Routes never build sessions or decode
  tokens themselves.
- **Schemas** — [app/schemas/](../app/schemas/) are Pydantic models defining the
  exact JSON shapes for requests/responses (separate from DB models).
- **Providers + factories** — [app/llm/](../app/llm/) and
  [app/embeddings/](../app/embeddings/) define an abstract interface plus swappable
  implementations, selected by config.

Directory map:

```
app/
├── main.py               # ASGI entrypoint: builds the app, middleware, routes
├── config/settings.py    # All configuration (typed, from .env)
├── api/
│   ├── deps.py           # DI: session, current user, role guards
│   └── routes/           # auth, projects, documents, search, chat, system
├── services/             # business logic (auth, project, document, indexing, search, chat)
├── repositories/         # DB access per entity + search.py (the raw SQL)
├── models/               # SQLAlchemy tables (8)
├── schemas/              # Pydantic request/response models
├── embeddings/           # EmbeddingProvider interface + sentence_transformer impl
├── llm/                  # LLMProvider interface + ollama / gemini / bedrock impls
├── search/fusion.py      # Reciprocal Rank Fusion
├── prompts/rag.py        # The system prompt & prompt assembly
├── utils/                # chunking, text extraction, cleaning, file validation, storage
├── core/                 # security, logging, cache, exceptions, enums, rate_limit
├── middleware/           # request-context (request IDs)
├── telemetry/metrics.py  # Prometheus
└── workers/              # celery_app.py + tasks/ (indexing, maintenance)
```

---

## 6. The data model

Eight tables, related like a family tree ([app/models/](../app/models/)):

```
User ──owns──► Project ──contains──► Document ──split into──► Chunk ──1:1──► Embedding
  │                 │                                                        (vector[384])
  │                 └──has──► Conversation ──contains──► Message
  │
  └──has──► RefreshToken
```

| Table | Key columns | Purpose |
|-------|-------------|---------|
| **User** | email, hashed_password, role, is_active | Login identity + RBAC role |
| **RefreshToken** | hashed token, expires_at, user_id | Long-lived login continuation |
| **Project** | name, owner (user_id) | Groups documents & conversations |
| **Document** | filename, mime_type, status, chunk_count, storage_path, deleted_at | One uploaded file + its indexing state |
| **Chunk** | content, chunk_index, token_count, `content_tsv`, document_id, project_id | One searchable text slice; `content_tsv` powers keyword search |
| **Embedding** | vector (384-dim), model, chunk_id, project_id | The meaning-vector for a chunk (pgvector column) |
| **Conversation** | title, project_id, user_id | One chat thread |
| **Message** | role (user/assistant), content, citations (JSON) | One line of a chat |

Notes on important columns:

- **`Document.status`** flows `processing → ready` (or `failed`). The UI badge reads this.
- **`Document.deleted_at`** implements *soft delete*: search queries filter
  `deleted_at IS NULL`, so "deleted" docs vanish from results without a hard row delete.
- **`Chunk.content_tsv`** is a generated `tsvector` column (indexed with GIN) — Postgres
  precomputes the searchable word representation for fast keyword ranking.
- **`Embedding.vector`** is a pgvector `vector(384)` column, indexed with **HNSW**
  (`vector_cosine_ops`) for fast approximate nearest-neighbour search.
- **`Message.citations`** stores the sources used, as JSON, so history shows citations.

Cascading deletes keep data consistent: delete a project and its documents, chunks,
embeddings and conversations go with it.

---

## 7. Flow A — Indexing a document

**Goal:** turn an uploaded file into searchable chunks + vectors, without ever making
the HTTP request wait for the slow part.

### Step-by-step

```
1. POST /documents/upload  (multipart: project_id + file)
      │  app/api/routes/documents.py
      ▼
2. DocumentService.upload():
      - validate file (type/size)   app/utils/file_validation.py
      - save bytes to disk          app/utils/storage.py
      - insert Document row, status = PROCESSING
      ▼
3. index_document_task.delay(document_id)   ← drops a job on the Redis queue
      ▼   (HTTP handler returns 202 Accepted immediately — browser is free)
      ▼
4. Celery worker picks up the job  app/workers/tasks/indexing.py
      ▼
5. IndexingService.index_document()  app/services/indexing_service.py
      a. set status PROCESSING
      b. delete any existing chunks (idempotency)
      c. extract_text()   PDF→pypdf, DOCX→python-docx, images→pytesseract OCR
      d. clean_text()     strip junk/whitespace
      e. chunk_text()     ~800-char recursive chunks with overlap
      f. embed_documents()  each chunk → 384 numbers (sentence-transformers)
      g. store Chunk rows + Embedding rows
      h. set status READY, chunk_count = N
      ▼
6. Browser polls GET /documents every 2.5s → badge flips PROCESSING → READY
```

### Why a background worker?

Embedding a large document takes many seconds (loading a model + encoding dozens of
chunks). If the HTTP handler did that inline, the browser would hang and the request
could time out. So the API only does the cheap part (save + queue) and returns `202
Accepted`. The heavy `extract → embed → store` runs in the Celery worker. This is the
golden rule: **never embed inside an HTTP request.**

### Reliability details (why it's production-grade)

From [app/workers/tasks/indexing.py](../app/workers/tasks/indexing.py):

- **Idempotent** — re-indexing first purges old chunks, so you never get duplicates.
- **Retries with backoff** — transient failures (e.g. embedding backend briefly down)
  retry up to 3 times with exponential delay (`2^retries × 10s`).
- **Permanent vs transient** — corrupt/unsupported files (`UnprocessableFileError`)
  fail immediately (no pointless retries) and mark the document `FAILED` with the reason.
- **Observable** — every outcome updates `Document.status` and emits metrics/logs, so
  a stuck document is visible via the API.
- **Self-healing** — a Celery *beat* schedule runs `retry_failed_documents` every 5
  minutes ([app/workers/celery_app.py](../app/workers/celery_app.py)).

### The sync↔async bridge

Celery tasks are plain synchronous functions, but the services are `async`. The task
uses `run_async_task(...)` ([app/workers/runtime.py](../app/workers/runtime.py)) to spin
up an event loop and a fresh DB session for the async service call — keeping all DB
logic in one async code path.

---

## 8. Flow B — Asking a question (RAG)

**Goal:** answer the question using retrieved context, stream it live, and remember it.

Orchestrated by [app/services/chat_service.py](../app/services/chat_service.py),
method `stream_answer` (the streaming path the UI uses):

```
POST /chat/stream  { project_id, message, conversation_id?, search_type }
   │ app/api/routes/chat.py  → wraps everything in an SSE EventSourceResponse
   ▼
1. _resolve_conversation()  — verify you own the project; load or create a Conversation
   ▼
2. _retrieve()  → SearchService.search()   (RETRIEVAL — the "R")
   ├─ embed the question → 384 numbers (cached in Redis)
   ├─ semantic_search()  pgvector nearest neighbours   ┐
   ├─ keyword_search()   Postgres full-text            ├─ hybrid
   └─ reciprocal_rank_fusion() → top 5 chunks          ┘
   ▼
3. build_rag_messages()  app/prompts/rag.py   (AUGMENT)
   ├─ system prompt: "use ONLY this context, cite [1], say 'I don't know' if absent"
   ├─ recent conversation history (last 8 turns) — for follow-ups
   └─ user message = numbered context passages + the question
   ▼
4. yield metadata event  → { conversation_id, sources[] }   (client shows source chips)
   ▼
5. async for token in llm.stream(prompt):   (GENERATION — the "G")
        yield token event  → { content: "word" }    (streamed live over SSE)
   ▼
6. _persist_turn()  — save the user message + assistant message (+citations); commit
   ▼
7. yield done event  → { conversation_id, message_id }
```

The non-streaming twin, `answer()`, does the same but returns the whole text at once
(used by `POST /chat`).

### Why metadata first?

The `metadata` event (sources) is emitted **before** the first token so the UI can render
the citation chips immediately, while the model is still "thinking". Then tokens stream in.

---

## 9. Deep dives on the hard parts

### 9.1 Embeddings & vectors

**What:** an embedding turns text into a fixed-length list of numbers (here **384**)
that encodes *meaning*. Texts with similar meaning have vectors pointing in similar
directions.

**How, here** ([app/embeddings/sentence_transformer.py](../app/embeddings/sentence_transformer.py)):

- Model: **`BAAI/bge-small-en-v1.5`**, run locally on CPU via `sentence-transformers`.
- The model is **loaded once** (lazy, thread-safe singleton) and kept warm in memory —
  loading it is expensive, encoding is cheap.
- Encoding runs via `asyncio.to_thread(...)` so CPU work never blocks the async event loop.
- **`normalize_embeddings=True`** — vectors are scaled to length 1. This matters: with
  unit vectors, cosine similarity equals a simple dot product, and distances behave nicely.
- **Asymmetric query instruction** — `bge` models are trained so *queries* get a prefix
  `"Represent this sentence for searching relevant passages: "` while *documents* don't.
  The provider adds it only on `embed_query()`. This measurably improves retrieval.

> Mental model: every chunk becomes a point on a 384-dimensional "meaning map". To
> answer a question, we drop the question onto the same map and grab the nearest points.

### 9.2 Semantic search (pgvector)

The raw SQL ([app/repositories/search.py](../app/repositories/search.py)):

```sql
SELECT c.id, c.document_id, d.filename, c.content, c.chunk_index,
       1 - (e.vector <=> CAST(:qvec AS vector)) AS score
FROM embeddings e
JOIN chunks c    ON c.id = e.chunk_id
JOIN documents d ON d.id = c.document_id
WHERE e.project_id = :project_id
  AND d.deleted_at IS NULL
ORDER BY e.vector <=> CAST(:qvec AS vector) ASC
LIMIT :top_k;
```

- `<=>` is pgvector's **cosine distance** operator. Smaller distance = more similar.
- `ORDER BY ... ASC` returns the closest chunks first; the **HNSW index** makes this fast.
- `score = 1 - distance` converts distance to **similarity** (higher = better), so it's
  directionally consistent with the keyword ranker.
- Results are scoped to the project and exclude soft-deleted documents.

### 9.3 Keyword search (Postgres full-text)

```sql
SELECT ..., ts_rank_cd(c.content_tsv, plainto_tsquery('english', :query)) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.project_id = :project_id
  AND d.deleted_at IS NULL
  AND c.content_tsv @@ plainto_tsquery('english', :query)
ORDER BY score DESC
LIMIT :top_k;
```

- `content_tsv` is a precomputed `tsvector` (words reduced to searchable stems), indexed
  with GIN for speed.
- `plainto_tsquery('english', ...)` turns the user's words into a text query.
- `@@` is the "matches" operator; `ts_rank_cd` scores by term frequency/proximity.
- This nails **exact terms** (names, codes, "VPN") that embeddings can blur.

### 9.4 Hybrid search & Reciprocal Rank Fusion

Semantic and keyword scores live on **incomparable scales** (cosine similarity vs.
`ts_rank_cd`). You can't just add them. **RRF** solves this by throwing away the raw
scores and using only each item's **rank position**
([app/search/fusion.py](../app/search/fusion.py)):

```
score(item) = Σ over each list   1 / (k + rank)        (k = 60, rank is 1-based)
```

**Worked example** (k = 60), two lists of chunk IDs:

```
Semantic: [A, B, C]      Keyword: [B, D, A]

A: 1/(60+1) + 1/(60+3) = 0.01639 + 0.01587 = 0.03226
B: 1/(60+2) + 1/(60+1) = 0.01613 + 0.01639 = 0.03252   ← highest (both liked it)
C: 1/(60+3)            = 0.01587
D: 1/(60+2)            = 0.01613

Fused order: B, A, D, C  → keep top_k
```

Chunks that **both** methods ranked well rise to the top. `k=60` is the canonical
constant that dampens the influence of any single top rank. Fusion is done in Python
(not SQL) so the algorithm is unit-testable without a database.

> The service over-fetches `top_k` from *each* list before fusing, giving RRF enough
> candidates to reorder before truncating ([search_service.py](../app/services/search_service.py)).

### 9.5 Chunking

[app/utils/chunking.py](../app/utils/chunking.py) offers two strategies; **recursive**
is the default:

- Split on progressively finer separators: paragraphs `\n\n` → lines `\n` →
  sentences `. ` → words ` ` → hard character cut.
- Then **greedily pack** those atomic pieces into windows close to `chunk_size`
  (default 800 chars), carrying a **tail overlap** (~120 chars) into the next chunk so a
  thought split across a boundary isn't lost.

This respects natural boundaries (chunks don't end mid-sentence) which improves both
retrieval and the readability of cited context. Both strategies are **pure functions**,
so they're trivial to unit test.

### 9.6 The prompt

[app/prompts/rag.py](../app/prompts/rag.py) builds the message list:

1. **System prompt** — the rules: *answer only from context; be concise; don't invent
   facts/numbers; cite with `[1]`, `[2]`; if info is missing, say so; on conflict prefer
   the most specific.* This is what keeps answers grounded and honest.
2. **History** — recent turns, so "what about the second one?" makes sense.
3. **User message** — the numbered context passages (`[1] (source: file)…`) followed by
   the question and a reminder to cite.

There's also `build_standalone_query_messages` — a prompt to rewrite a follow-up into a
self-contained search query (resolving pronouns) to improve retrieval on multi-turn chats.

### 9.7 Streaming (SSE)

The chat route returns an `EventSourceResponse`
([app/api/routes/chat.py](../app/api/routes/chat.py)) that yields events:

```
event: metadata     data: {conversation_id, sources:[...]}
event: token        data: {content: "Remote"}
event: token        data: {content: " employees"}
...
event: done         data: {conversation_id, message_id}
```

- The Ollama provider ([app/llm/ollama.py](../app/llm/ollama.py)) streams NDJSON lines
  from Ollama's `/api/chat` and yields each token's text.
- The chat service wraps each token as a `token` SSE event; the route serialises it.
- **Gotcha (fixed):** SSE frames are separated by **CRLF** (`\r\n\r\n`). The browser
  parser in [frontend/index.html](../frontend/index.html) normalises `\r\n → \n` before
  splitting on blank lines — without that, the browser buffers forever and nothing renders.

Errors inside the stream are caught and emitted as an `error` event (not a broken
connection), so the UI can show a clean message.

### 9.8 Background jobs (Celery)

[app/workers/celery_app.py](../app/workers/celery_app.py):

- **Broker** = Redis (job queue); **result backend** = Redis (task outcomes).
- **Three queues** isolate workloads: `indexing` (orchestration), `embedding`
  (model inference, keeps a warm model), `ocr` (Tesseract, CPU-heavy). Tasks are routed
  to queues by name.
- **Reliability config:** `acks_late=True` (a job is only acknowledged after it
  finishes, so a crash re-runs it), `prefetch_multiplier=1` (fair distribution),
  `max_tasks_per_child=100` (recycle workers to avoid memory creep),
  `reject_on_worker_lost=True`.
- **Beat schedule:** retries stuck/failed documents every 5 minutes.

Run a worker with:
`celery -A app.workers.celery_app.celery_app worker -Q indexing,embedding,ocr`.

### 9.9 Authentication & security

- **Passwords** — hashed with **bcrypt** ([app/core/security.py](../app/core/security.py));
  never stored in plaintext. (bcrypt has a 72-byte input limit, handled explicitly.)
- **Access token (JWT)** — short-lived (30 min), signed with `SECRET_KEY`. Sent as
  `Authorization: Bearer <token>` on every request. Verified in
  [app/api/deps.py](../app/api/deps.py) → `get_current_user`, which decodes it, loads the
  user, and checks they're active.
- **Refresh token** — long-lived (7 days), stored **hashed** in the DB and **rotated** on
  each use, so a captured old refresh token becomes useless after the next refresh.
- **RBAC** — users have a role; `require_admin` / `AdminUser` guard admin-only routes.
- **Rate limiting** — `slowapi` caps requests (e.g. auth endpoints) to blunt brute force.
- **CORS** — allowed origins come from `CORS_ORIGINS` config.

### 9.10 Caching

[app/core/cache.py](../app/core/cache.py) + Redis:

- **Query embeddings** are cached (`qemb:<model>:<query>`) — asking the same/similar
  question again skips re-encoding.
- **Full search results** are cached per `(project, search_type, top_k, filter, query)`.
- Cache keys are hashed and TTL'd (`CACHE_TTL_SECONDS`, `EMBEDDING_CACHE_TTL_SECONDS`).
  This is a **write-through** cache: on a miss, compute then store.

### 9.11 Provider abstraction

Both the LLM and embeddings are behind interfaces so vendors are swappable:

- **LLM** — `LLMProvider` ABC ([app/llm/base.py](../app/llm/base.py)) declares
  `generate`, `stream`, `health_check`. Implementations: `ollama.py`, `gemini.py`,
  `bedrock.py`. A **factory** ([app/llm/factory.py](../app/llm/factory.py)) reads
  `LLM_PROVIDER` from config and returns the right one.
- **Embeddings** — `EmbeddingProvider` ABC + `sentence_transformer.py`, selected by
  `EMBEDDING_PROVIDER`.

Switching from local Ollama to a hosted model is a **one-line `.env` change** — no code
edits in routes, services, or repositories. This is the payoff of the layering.

### 9.12 Errors, logging & metrics

- **Uniform errors** — domain exceptions ([app/core/exceptions.py](../app/core/exceptions.py))
  are mapped in [app/main.py](../app/main.py) to a consistent JSON body:
  `{code, message, details, request_id}` with the right HTTP status. Validation → 422,
  rate limit → 429, unexpected → 500.
- **Structured logging** — `structlog` emits JSON with a `request_id` on every line, so
  one request is traceable across all layers.
- **Metrics** — `prometheus-client` exposes counters/latencies (LLM time, indexing
  outcomes, request durations) at `/metrics`.
- **Health** — `/api/v1/health` (alive) and `/api/v1/ready` (DB + cache + LLM reachable).

---

## 10. The request lifecycle

Every HTTP request passes through middleware in this order
([app/main.py](../app/main.py)):

```
Request
  → RequestContextMiddleware   (assigns a request_id, binds it to logs)
  → PrometheusMiddleware       (times the request, increments counters)
  → CORSMiddleware             (allows browser origins)
  → Route handler              (deps run: session, current user)
  → Service → Repository → DB
  ← JSON response (+ X-Request-ID header)
```

Exceptions raised anywhere are caught by the registered handlers and returned as the
uniform error JSON. The frontend SPA is mounted **last** at `/`, so API routes and
`/docs` take precedence.

Interactive API docs (Swagger) are available at **`/docs`**; the OpenAPI spec is at
`/api/v1/openapi.json`.

---

## 11. Configuration reference

All config is typed and loaded once from `.env`
([app/config/settings.py](../app/config/settings.py)). Key variables:

| Variable | Meaning |
|----------|---------|
| `LLM_PROVIDER` | `ollama` \| `gemini` \| `bedrock` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | e.g. `http://localhost:11434`, `llama3.2:3b` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `BAAI/bge-small-en-v1.5`, `384` |
| `POSTGRES_*` | DB host/port/user/password/db |
| `REDIS_HOST` / `REDIS_PORT` / `REDIS_DB` | cache + broker |
| `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND` | override to use Redis as broker |
| `CHUNK_STRATEGY` / `CHUNK_SIZE` / `CHUNK_OVERLAP` | `recursive`, `800`, `120` |
| `SEARCH_DEFAULT_TOP_K` / `RRF_K` | `5`, `60` |
| `SECRET_KEY` / `ACCESS_TOKEN_EXPIRE_MINUTES` / `REFRESH_TOKEN_EXPIRE_DAYS` | JWT |
| `CORS_ORIGINS` | comma-separated allowed origins |
| `UPLOAD_DIR` / `MAX_UPLOAD_SIZE_MB` | file storage |

---

## 12. How to run it locally

The stack runs **natively** (no Docker) in this environment:

```bash
# 0. Prereqs running: PostgreSQL 18 (+pgvector), Redis, and Ollama.
ollama serve                       # local model server on :11434
ollama pull llama3.2:3b            # one-time model download (~2 GB)

# 1. API (web server)
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Background worker (indexing)
.venv/bin/celery -A app.workers.celery_app.celery_app worker -Q indexing,embedding,ocr

# 3. Open the app
#    http://localhost:8000/         (frontend)
#    http://localhost:8000/docs     (API docs)
#    http://localhost:8000/api/v1/ready   → {"database":true,"cache":true,"llm":true}
```

End-to-end sanity check: register → create a project → upload a document → wait for
`ready` → ask a question → watch the cited answer stream in.

---

## 13. File-by-file map

| Path | Responsibility |
|------|----------------|
| [app/main.py](../app/main.py) | App factory, middleware, exception handlers, static mount |
| [app/config/settings.py](../app/config/settings.py) | Typed configuration & computed URLs |
| [app/api/deps.py](../app/api/deps.py) | DI: session, current user, role guards |
| [app/api/routes/auth.py](../app/api/routes/auth.py) | register / login / refresh / me |
| [app/api/routes/projects.py](../app/api/routes/projects.py) | project CRUD |
| [app/api/routes/documents.py](../app/api/routes/documents.py) | upload / list / get / delete |
| [app/api/routes/search.py](../app/api/routes/search.py) | search endpoint |
| [app/api/routes/chat.py](../app/api/routes/chat.py) | chat + SSE streaming |
| [app/api/routes/system.py](../app/api/routes/system.py) | health / ready / metrics |
| [app/services/indexing_service.py](../app/services/indexing_service.py) | the extract→embed→store pipeline |
| [app/services/search_service.py](../app/services/search_service.py) | semantic/keyword/hybrid + caching |
| [app/services/chat_service.py](../app/services/chat_service.py) | RAG orchestration (buffered + streaming) |
| [app/repositories/search.py](../app/repositories/search.py) | the raw pgvector + FTS SQL |
| [app/search/fusion.py](../app/search/fusion.py) | Reciprocal Rank Fusion |
| [app/utils/chunking.py](../app/utils/chunking.py) | chunking strategies |
| [app/utils/text_extraction.py](../app/utils/text_extraction.py) | PDF/DOCX/OCR extraction |
| [app/embeddings/sentence_transformer.py](../app/embeddings/sentence_transformer.py) | local embeddings |
| [app/llm/ollama.py](../app/llm/ollama.py) | Ollama chat provider (generate + stream) |
| [app/prompts/rag.py](../app/prompts/rag.py) | system prompt + prompt assembly |
| [app/workers/celery_app.py](../app/workers/celery_app.py) | Celery config, queues, beat |
| [app/workers/tasks/indexing.py](../app/workers/tasks/indexing.py) | the indexing task (retries, failure handling) |
| [app/core/security.py](../app/core/security.py) | bcrypt hashing + JWT encode/decode |
| [app/core/cache.py](../app/core/cache.py) | Redis cache helper |
| [frontend/index.html](../frontend/index.html) | the single-file client (auth, upload, chat) |

---

### One-paragraph summary

Documents are uploaded, then a background Celery worker extracts their text, splits it
into overlapping ~800-char chunks, turns each chunk into a 384-number meaning-vector with
a local sentence-transformers model, and stores chunks + vectors in PostgreSQL/pgvector
(**Flow A**). When you ask a question, the app embeds it, retrieves the most relevant
chunks via hybrid search (pgvector semantic + Postgres keyword, merged with Reciprocal
Rank Fusion), builds a strict "answer only from this context and cite it" prompt, and
streams a grounded answer from a local Ollama model token-by-token over SSE, saving the
turn to history (**Flow B**). Clean layering (routes → services → repositories → models),
swappable AI providers, JWT auth, Redis caching, and full logging/metrics make those two
flows safe, fast, and production-ready.
