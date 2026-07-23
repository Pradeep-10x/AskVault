.PHONY: help install dev up down logs migrate revision test lint format worker beat pull-model

help:
	@echo "Common targets:"
	@echo "  install     Install runtime + dev dependencies"
	@echo "  up          Start the full stack (docker compose)"
	@echo "  down        Stop the stack"
	@echo "  logs        Tail API logs"
	@echo "  migrate     Apply database migrations"
	@echo "  revision    Autogenerate a new migration (m=\"message\")"
	@echo "  test        Run the test suite"
	@echo "  lint        Run ruff + mypy"
	@echo "  format      Auto-format with ruff"
	@echo "  worker      Run an indexing worker locally"
	@echo "  pull-model  Pull the configured Ollama model into the ollama container"

install:
	pip install -r requirements-dev.txt

dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

migrate:
	alembic upgrade head

revision:
	alembic revision --autogenerate -m "$(m)"

test:
	pytest

lint:
	ruff check app tests
	mypy app

format:
	ruff check --fix app tests
	ruff format app tests

worker:
	celery -A app.workers.celery_app.celery_app worker -Q indexing,embedding,ocr -l info

beat:
	celery -A app.workers.celery_app.celery_app beat -l info

pull-model:
	docker compose exec ollama ollama pull $${OLLAMA_MODEL:-llama3}
