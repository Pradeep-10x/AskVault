# =========================================================
# Multi-stage production image for the RAG backend.
# The same image runs the API, the Celery workers and the beat scheduler;
# the process is selected via the container command in docker-compose.
# =========================================================
FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

# System dependencies: Tesseract for OCR, poppler for PDF rendering, build tools.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        tesseract-ocr \
        libtesseract-dev \
        poppler-utils \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---------------------------------------------------------
# Dependency layer (cached independently of source changes).
# ---------------------------------------------------------
FROM base AS deps
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# ---------------------------------------------------------
# Runtime image.
# ---------------------------------------------------------
FROM deps AS runtime

# Create an unprivileged user.
RUN groupadd --system app && useradd --system --gid app --home-dir /app app

COPY --chown=app:app . /app

RUN mkdir -p /app/storage/uploads /app/.cache/huggingface \
    && chown -R app:app /app/storage /app/.cache

USER app

EXPOSE 8000

# Default command runs the API; workers override this in compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
