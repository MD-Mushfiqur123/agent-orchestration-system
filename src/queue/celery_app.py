"""Celery application for async agent task processing."""

from celery import Celery

from src.config import settings

celery_app = Celery(
    "agent_orchestrator",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["src.queue.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=300,
    task_soft_time_limit=270,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=100,
)