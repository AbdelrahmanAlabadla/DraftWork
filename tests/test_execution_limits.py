"""Offline checks for the Phase-1 execution limits and timeout coordination."""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from app import config, db
from app.deadlines import DeadlineExceeded, clamp_timeout, deadline, remaining_seconds
from app.llm.client import request_structured
from app.llm.deepseek import DeepSeekClient

_sdk_request = DeepSeekClient._sdk_request


def test_execution_timeout_defaults():
    assert config.PARSING_TIMEOUT_SECONDS == 120
    assert config.INGESTION_TIMEOUT_SECONDS == 600
    assert config.GENERATION_TIMEOUT_SECONDS == 1300
    assert config.LLM_REQUEST_TIMEOUT_SECONDS == 350
    assert config.VALIDATOR_REQUEST_TIMEOUT_SECONDS == 350
    assert config.REPAIR_REQUEST_TIMEOUT_SECONDS == 350
    assert config.EMBEDDING_REQUEST_TIMEOUT_SECONDS == 60
    assert config.EMBEDDING_CONNECT_TIMEOUT_SECONDS == 5
    assert config.PDF_EXPORT_TIMEOUT_SECONDS == 60
    assert config.PDF_EXPORT_TOTAL_TIMEOUT_SECONDS == 120
    assert config.DOCX_EXPORT_TOTAL_TIMEOUT_SECONDS == 60
    assert config.POSTGRES_CONNECT_TIMEOUT_SECONDS == 3
    assert config.POSTGRES_STATEMENT_TIMEOUT_SECONDS == 30
    assert config.REDIS_TIMEOUT_SECONDS == 5
    assert config.CELERY_VISIBILITY_TIMEOUT_SECONDS == 3600


def test_llm_concurrency_ceilings_are_fifty():
    assert config.LLM_JOB_CONCURRENCY_LIMIT == 50
    assert config.DEEPSEEK_CONCURRENCY_LIMIT == 50
    assert config.MAX_PARALLEL_GENERATION_CALLS == 50
    assert config.MAX_PARALLEL_CATALOG_CALLS == 50
    assert config.MAX_PARALLEL_VALIDATOR_CALLS == 50
    assert config.MAX_PARALLEL_REPAIR_CALLS == 50
    assert config.MAX_PARALLEL_DUPLICATE_VALIDATOR_CALLS == 50
    assert config.MAX_PARALLEL_RECOVERY_DECISION_CALLS == 50
    assert config.MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS == 50


def test_existing_quotas_are_unchanged():
    assert config.PUBLIC_GENERATION_JOBS_PER_MINUTE == 2
    assert config.PUBLIC_GENERATION_JOBS_PER_DAY == 2
    assert config.PUBLIC_GENERATION_JOBS_PER_MONTH == 15
    assert config.GENERATION_REQUESTS_PER_MINUTE == 2
    assert config.MAX_ACTIVE_GENERATION_JOBS_PER_SESSION == config.MAX_ACTIVE_GENERATION_JOBS_PER_ACCOUNT == 1
    assert config.MAX_ACTIVE_INGESTION_JOBS_PER_ACCOUNT == 1
    assert config.PUBLIC_MAX_UPLOAD_BYTES == 100 * 1024 * 1024
    assert config.PUBLIC_MAX_PDF_PAGES == 300
    assert config.PUBLIC_MAX_QUESTIONS_PER_MODEL == 50
    assert config.PUBLIC_MAX_QUESTIONS_PER_JOB == 100
    assert config.IDEMPOTENCY_TTL_SECONDS == 86400


def test_deadline_clamps_request_timeout():
    assert clamp_timeout(350) == 350
    with deadline(30, "unit-test"):
        remaining = remaining_seconds()
        assert remaining is not None and 0 < remaining <= 30
        assert clamp_timeout(350) <= 30.1
    assert remaining_seconds() is None
    assert clamp_timeout(350) == 350


def test_deadline_propagates_to_workers_and_does_not_round_timeout_up(monkeypatch):
    from app import deadlines

    clock = [10.0]
    monkeypatch.setattr(deadlines.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(deadlines, "supports_deadlines", lambda: False)
    with deadline(1, "unit-test"), ThreadPoolExecutor(max_workers=1) as executor:
        clock[0] = 10.75
        assert executor.submit(copy_context().run, clamp_timeout, 350).result() == 0.25
        clock[0] = 11.0
        with pytest.raises(DeadlineExceeded):
            executor.submit(copy_context().run, clamp_timeout, 350).result()
    assert clamp_timeout(350) == 350


def test_provider_backoff_does_not_retry_outside_inherited_deadline(monkeypatch):
    import httpx
    from openai import APIConnectionError
    from app.llm import deepseek

    monkeypatch.setattr(deepseek, "DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setattr(deepseek, "DEEPSEEK_RETRY_BASE_SECONDS", 10)
    client = deepseek.DeepSeekClient()
    calls = []

    async def fail(*, timeout, **_kwargs):
        calls.append(timeout)
        raise APIConnectionError(request=httpx.Request("POST", "https://offline.invalid"))

    monkeypatch.setattr(client, "_sdk_request", fail)
    monkeypatch.setattr(client, "_record_request_event", lambda **_: None)

    async def run():
        with deadline(2, "provider test"), pytest.raises(DeadlineExceeded):
            deepseek._run_sync(client._request_with_backoff(timeout=350))

    asyncio.run(run())
    assert len(calls) == 1 and 0 < calls[0] <= 2


def test_provider_wall_timeout_cancels_sdk_and_returns_capacity(monkeypatch):
    from types import SimpleNamespace
    from app.llm import deepseek

    slot = threading.BoundedSemaphore(1)
    cancelled = []

    async def create(**_kwargs):
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.append(True)

    class OfflineSDK:
        def __init__(self, **_kwargs):
            self.responses = SimpleNamespace(create=create)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    monkeypatch.setattr(deepseek, "DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setattr(deepseek, "AsyncOpenAI", OfflineSDK)
    client = deepseek.DeepSeekClient()
    monkeypatch.setattr(client, "_concurrency", slot)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(_sdk_request(client, timeout=0.05, agent="assessment_compiler"))
    assert cancelled == [True]
    assert slot.acquire(blocking=False)
    slot.release()


class _CapturingClient:
    provider_name = "fake"

    def __init__(self):
        self.seen_timeouts: list[int] = []

    def chat_structured(self, prompt, **kwargs):
        self.seen_timeouts.append(int(kwargs["timeout"]))
        return {"ok": True}


def test_request_structured_uses_configured_default():
    client = _CapturingClient()
    request_structured(
        client, "prompt", json_schema={"type": "object"}, schema_name="unit",
    )
    assert client.seen_timeouts[-1] == config.LLM_REQUEST_TIMEOUT_SECONDS


def test_request_structured_respects_remaining_deadline():
    client = _CapturingClient()
    with deadline(12, "unit-test"):
        request_structured(
            client, "prompt", json_schema={"type": "object"}, schema_name="unit",
        )
    assert client.seen_timeouts[-1] <= 12


def test_celery_task_time_limits_align_with_generation_and_ingestion():
    from app.jobs import tasks

    assert int(tasks.generate_exam.time_limit) == config.GENERATION_TIMEOUT_SECONDS
    assert int(tasks.generate_exam.soft_time_limit) == config.GENERATION_TIMEOUT_SECONDS - 10
    assert int(tasks.ingest_document.time_limit) == config.INGESTION_TIMEOUT_SECONDS
    assert int(tasks.ingest_document.soft_time_limit) == config.INGESTION_TIMEOUT_SECONDS - 10


def test_catalog_and_generation_share_one_overall_gate(monkeypatch):
    from app.llm import scheduler

    scheduler.reset_scheduler_for_tests()
    monkeypatch.setattr(scheduler, "_job_key", lambda: "job-shared")
    with scheduler.llm_request_slot(agent="generator", operation="gen"):
        with scheduler.llm_request_slot(agent="assessment_compiler", operation="catalog"):
            snapshot = scheduler.scheduler_snapshot("job-shared")
            assert snapshot["limit"] == config.LLM_JOB_CONCURRENCY_LIMIT == 50
            assert snapshot["active"] == 2
    assert scheduler.scheduler_snapshot("job-shared")["peak"] == 2


def test_task_retry_policy_is_configurable():
    from app.jobs import tasks

    assert config.TASK_RETRY_DELAY_SECONDS == 15
    assert config.INGESTION_MAX_RETRIES == 2
    assert config.GENERATION_MAX_RETRIES == 1
    assert int(tasks.ingest_document.max_retries) == config.INGESTION_MAX_RETRIES
    assert int(tasks.generate_exam.max_retries) == config.GENERATION_MAX_RETRIES


def test_celery_visibility_and_broker_timeouts_are_configured():
    from app.jobs.celery_app import celery_app

    options = celery_app.conf.broker_transport_options
    assert int(options["visibility_timeout"]) == config.CELERY_VISIBILITY_TIMEOUT_SECONDS
    assert int(options["socket_timeout"]) == config.REDIS_TIMEOUT_SECONDS
    assert int(options["socket_connect_timeout"]) == config.REDIS_TIMEOUT_SECONDS


def test_postgres_statement_timeout_is_applied(monkeypatch):
    monkeypatch.setattr(config, "POSTGRES_STATEMENT_TIMEOUT_SECONDS", 30)
    monkeypatch.setattr(config, "POSTGRES_CONNECT_TIMEOUT_SECONDS", 3)
    kwargs = db._connect_kwargs()
    assert kwargs["connect_timeout"] == 3
    assert kwargs["options"] == "-c statement_timeout=30000"


def test_embedding_http_timeout_uses_configuration(monkeypatch):
    from app.offline import openrouter_embeddings

    monkeypatch.setattr(config, "EMBEDDING_REQUEST_TIMEOUT_SECONDS", 60)
    monkeypatch.setattr(config, "EMBEDDING_CONNECT_TIMEOUT_SECONDS", 5)
    timeout = openrouter_embeddings._http_timeout()
    assert timeout.connect == 5.0
    assert timeout.read == 60.0


def test_pdf_export_total_timeout_raises(monkeypatch):
    from app.exports.html_pdf import HtmlPdfError, HtmlPdfRenderer

    monkeypatch.setattr(config, "PDF_EXPORT_TOTAL_TIMEOUT_SECONDS", 1)

    async def _slow(_document_ir):
        await asyncio.sleep(5)
        return b"%PDF"

    renderer = HtmlPdfRenderer()
    monkeypatch.setattr(renderer, "_render_document_inner", _slow)

    with pytest.raises(HtmlPdfError):
        asyncio.run(renderer.render_document({}))


def test_docx_timeout_keeps_slot_until_export_thread_exits(monkeypatch):
    from fastapi import HTTPException
    from app.api import job_routes

    slots = threading.BoundedSemaphore(1)
    started = threading.Event()
    finish = threading.Event()
    monkeypatch.setattr(job_routes, "_docx_slots", slots)
    monkeypatch.setattr(config, "DOCX_EXPORT_TOTAL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(job_routes, "_owned_exam", lambda *args: {})
    monkeypatch.setattr(job_routes, "_selected_models", lambda *args: [])

    def render(*args):
        started.set()
        assert finish.wait(5)
        return b"archive"

    monkeypatch.setattr(job_routes, "_document_archive", render)

    async def run():
        try:
            for _ in range(2):
                with pytest.raises(HTTPException) as error:
                    await job_routes.export_docx("fixture", session_id="fixture", user_id=None)
                assert error.value.status_code == 503
                assert started.is_set()
                assert not slots.acquire(blocking=False)
        finally:
            finish.set()

    asyncio.run(run())
    assert slots.acquire(blocking=False)
    slots.release()
