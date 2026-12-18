"""Celery application factory and configuration.

Three dedicated queues isolate workloads with very different resource profiles:

* ``ocr``       — image OCR (Tesseract), CPU heavy, potentially slow.
* ``embedding`` — SentenceTransformers inference, holds a warm model in memory.
* ``indexing``  — orchestration of the end-to-end pipeline.

RabbitMQ is the broker; Redis is the result backend. Structured logging is
configured on worker startup via the ``worker_process_init`` signal.
"""

from __future__ import annotations

from celery import Celery
from celery.signals import setup_logging, worker_process_init
from kombu import Queue

from app.config import settings
from app.core.logging import configure_logging

celery_app = Celery("rag")

celery_app.conf.update(
    imports=("app.workers.tasks.indexing", "app.workers.tasks.maintenance"),
    broker_url=settings.celery_broker_url,
    result_backend=settings.celery_result_backend,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=100,
    broker_connection_retry_on_startup=True,
    result_expires=3600,
    task_default_queue="indexing",
    task_queues=(
        Queue("indexing"),
        Queue("embedding"),
        Queue("ocr"),
    ),
    # Route tasks to their queues by name.
    task_routes={
        "tasks.index_document": {"queue": "indexing"},
        "tasks.reindex_document": {"queue": "indexing"},
        "tasks.ocr_extract": {"queue": "ocr"},
        "tasks.generate_embeddings": {"queue": "embedding"},
        "tasks.retry_failed_documents": {"queue": "indexing"},
    },
    # Periodic maintenance: retry documents stuck in FAILED.
    beat_schedule={
        "retry-failed-documents": {
            "task": "tasks.retry_failed_documents",
            "schedule": 30.0,
        },
    },
)

# Ensure task modules are imported so they register with the app.
celery_app.autodiscover_tasks(["app.workers.tasks"])


@setup_logging.connect
def _configure_task_logging(**_kwargs: object) -> None:
    """Use structlog for Celery logs instead of Celery's default formatter."""
    configure_logging(log_level=settings.log_level, json_logs=settings.log_json)


@worker_process_init.connect
def _init_worker(**_kwargs: object) -> None:
    """Per-process worker initialisation hook."""
    configure_logging(log_level=settings.log_level, json_logs=settings.log_json)
