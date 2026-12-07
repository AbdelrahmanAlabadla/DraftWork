from __future__ import annotations

import os
import re

from celery import Celery
from celery.signals import setup_logging

from app import config
from app.logging_conf import configure_logging

config.validate_runtime_config()
SMOKE_ONLY = os.environ.get("DEPLOYMENT_SMOKE_ONLY") == "1"


@setup_logging.connect
def setup_worker_logging(**_kwargs) -> None:
    configure_logging(config.LOG_LEVEL)
    if not config.SENSITIVE_DIAGNOSTICS:
        # Some provider SDKs print errors directly to standard streams.
        celery_app.log.redirect_stdouts("WARNING")


celery_app = Celery(
    "genexam",
    broker=config.CELERY_BROKER_URL,
    # Durable job state and results live in PostgreSQL; disabling Celery's
    # result backend also avoids serializing the SystemExit raised by a hard
    # task revocation.
    backend=None,
    include=[] if SMOKE_ONLY else ["app.jobs.tasks"],
)

celery_app.conf.update(
    # Celery gives CELERY_BROKER_URL from the environment precedence over the
    # constructor value. Use the resolved URL for both directions.
    broker_read_url=config.CELERY_BROKER_URL,
    broker_write_url=config.CELERY_BROKER_URL,
    result_backend=None,
    task_always_eager=config.CELERY_TASK_ALWAYS_EAGER,
    task_eager_propagates=True,
    task_serializer="json",
    result_serializer="json",
    task_ignore_result=True,
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    # Keep broker sockets bounded and stop Redis from redelivering a message
    # while a legitimate ingestion/generation task is still running.
    broker_connection_timeout=config.REDIS_TIMEOUT_SECONDS,
    broker_transport_options={
        "global_keyprefix": config.CELERY_REDIS_KEY_PREFIX,
        "visibility_timeout": config.CELERY_VISIBILITY_TIMEOUT_SECONDS,
        "socket_timeout": config.REDIS_TIMEOUT_SECONDS,
        "socket_connect_timeout": config.REDIS_TIMEOUT_SECONDS,
    },
    beat_schedule={
        "recover-stale-jobs": {
            "task": "genexam.recover_stale_jobs",
            "schedule": 60.0,
        },
        "dispatch-undispatched-jobs": {
            "task": "genexam.dispatch_undispatched_jobs",
            "schedule": 30.0,
        },
        "cleanup-expired-data": {
            "task": "genexam.cleanup_expired_data",
            "schedule": 3600.0,
        },
        "process-data-erasures": {
            "task": "genexam.process_data_erasures",
            "schedule": 60.0,
        },
    },
)


@celery_app.task(name="genexam.deployment_smoke")
def deployment_smoke(nonce: str) -> None:
    from redis import Redis

    if re.fullmatch(r"[0-9a-f]{32}", nonce):
        Redis.from_url(config.CELERY_BROKER_URL).set(
            config.broker_key(f"deployment-smoke:{nonce}"), nonce, ex=120
        )
