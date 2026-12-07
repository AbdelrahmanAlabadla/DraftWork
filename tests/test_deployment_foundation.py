from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import config
from app.api import repositories
from app.api.job_routes import _generation_payload
from app.api.main import app
from app.api.routes import GenerateRequest
from app.file_storage.local import LocalFileStorage
from app.jobs.tasks import generate_exam, ingest_document
from tests.auth_fakes import stub_signed_in


def test_production_requires_both_routed_providers_and_redis_auth(monkeypatch):
    monkeypatch.setattr(config, "IS_PRODUCTION", True)
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "replace_at_deployment")
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(config, "CELERY_BROKER_URL", "redis://redis:6379/0")
    with pytest.raises(RuntimeError) as error:
        config.validate_runtime_config()
    assert "DEEPSEEK_API_KEY" in str(error.value)
    assert "OPENAI_API_KEY" in str(error.value)
    assert "OPENROUTER_API_KEY" in str(error.value)
    assert "requires Redis authentication" in str(error.value)
    assert "replace_at_deployment" not in str(error.value)


def test_redis_broker_password_encoding_and_external_url_precedence():
    local = "redis://redis:6379/0"
    assert config._redis_broker_url(local, None) == local
    assert config._redis_broker_url(local, "a:b@c #") == "redis://:a%3Ab%40c%20%23@redis:6379/0"
    external = "rediss://service:credential@redis:6380/0"
    assert config._redis_broker_url(external, "other") == external


def test_shared_redis_defaults_to_the_broker_db_and_requires_distinct_tls_namespaces(monkeypatch):
    from ssl import CERT_REQUIRED
    from kombu.utils.url import parse_url
    from redis.connection import parse_url as parse_redis_url

    url = "rediss://:fixture@redis.invalid:10000/0?ssl_cert_reqs=required&ssl_check_hostname=true"
    monkeypatch.setattr(config, "REDIS_SHARED_DB0", True)
    monkeypatch.setattr(config, "CELERY_BROKER_URL", url)
    monkeypatch.setattr(config, "RATE_LIMIT_REDIS_URL", url)
    monkeypatch.setattr(config, "CELERY_REDIS_KEY_PREFIX", "draftwork:celery:")
    monkeypatch.setattr(config, "RATE_LIMIT_PREFIX", "draftwork:limits")
    monkeypatch.delenv("RATE_LIMIT_REDIS_URL", raising=False)
    assert config._rate_limit_redis_url() == url
    assert config._validate_managed_redis() == []
    assert parse_url(url)["ssl"]["ssl_cert_reqs"] == CERT_REQUIRED
    assert parse_url(url)["ssl"]["ssl_check_hostname"] is True
    assert parse_redis_url(url)["ssl_check_hostname"] is True

    monkeypatch.setattr(config, "RATE_LIMIT_REDIS_URL", url.replace("/0?", "/3?"))
    assert any("database 0" in reason for reason in config._validate_managed_redis())
    monkeypatch.setattr(config, "RATE_LIMIT_REDIS_URL", url + "&ssl_cert_reqs=none&db=3")
    monkeypatch.setattr(config, "RATE_LIMIT_PREFIX", "draftwork:celery:limits")
    problems = config._validate_managed_redis()
    assert any("hostname" in reason for reason in problems)
    assert any("non-overlapping" in reason for reason in problems)
    assert all("fixture" not in reason for reason in problems)


def test_celery_uses_authenticated_read_and_write_connections():
    result = subprocess.run(
        [
            sys.executable, "-c",
            "from app.jobs.celery_app import celery_app; "
            "assert celery_app.connection_for_read().password == 'test-only'; "
            "assert celery_app.connection_for_write().password == 'test-only'",
        ],
        env={
            **os.environ,
            "APP_ENV": "test",
            "CELERY_BROKER_URL": "redis://redis:6379/0",
            "CELERY_BROKER_READ_URL": "",
            "CELERY_BROKER_WRITE_URL": "",
            "REDIS_PASSWORD": "test-only",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def _session_fakes(monkeypatch):
    stub_signed_in(monkeypatch)
    session = {"id": "11111111-1111-4111-8111-111111111111"}
    monkeypatch.setattr(
        "app.api.session_middleware.repositories.resolve_session",
        lambda token_hash: session,
    )
    monkeypatch.setattr(
        "app.api.session_middleware.repositories.create_session",
        lambda token_hash: session,
    )
    return session


def _valid_pdf_bytes() -> bytes:
    output = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(output)
    return output.getvalue()


def test_versioned_upload_is_session_owned_and_queued(monkeypatch, tmp_path):
    session = _session_fakes(monkeypatch)
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path / "storage"))
    captured = {}

    def create_document_with_job(**kwargs):
        captured.update(kwargs)
        return ({"id": kwargs["document_id"]}, {"id": "22222222-2222-4222-8222-222222222222"})

    monkeypatch.setattr(repositories, "create_document_with_job", create_document_with_job)
    monkeypatch.setattr("app.api.job_routes.job_service.enqueue_ingestion", lambda job_id: None)
    dispatched = []
    monkeypatch.setattr(repositories, "mark_job_dispatched", dispatched.append)

    client = TestClient(app)
    pdf = _valid_pdf_bytes()
    response = client.post(
        "/api/v1/documents",
        files={"file": ("notes.pdf", io.BytesIO(pdf), "application/pdf")},
    )

    assert response.status_code == 202
    assert dispatched == ["22222222-2222-4222-8222-222222222222"]
    assert captured["session_id"] == session["id"]
    assert captured["size_bytes"] == len(pdf)
    assert response.json()["status"] == "queued"
    assert "HttpOnly" in response.headers["set-cookie"]


def test_upload_limit_is_enforced_while_streaming(monkeypatch, tmp_path):
    _session_fakes(monkeypatch)
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 8)
    client = TestClient(app)
    response = client.post(
        "/api/v1/documents",
        files={"file": ("large.pdf", io.BytesIO(b"%PDF-1234"), "application/pdf")},
    )
    assert response.status_code == 413


def test_generation_limits_match_agreed_configuration():
    with pytest.raises(HTTPException) as exc:
        _generation_payload(
            GenerateRequest(
                document_id="doc",
                mcq_count=100,
                tf_count=51,
                child_ids=["child"],
            )
        )
    assert exc.value.status_code == 400
    assert "50" in str(exc.value.detail)
    assert config.MAX_MODELS_PER_GENERATION == 4
    assert config.MAX_ACTIVE_GENERATION_JOBS_PER_SESSION == config.MAX_ACTIVE_GENERATION_JOBS_PER_ACCOUNT == 1
    assert config.GENERATION_REQUESTS_PER_MINUTE == 2


def test_generation_task_has_1300_second_hard_timeout():
    assert generate_exam.time_limit == 1300
    assert generate_exam.soft_time_limit == 1290


def test_online_generation_parallelism_has_fifty_call_ceiling():
    assert config.MAX_PARALLEL_GENERATION_CALLS == 50
    assert config.LLM_JOB_CONCURRENCY_LIMIT == 50
    assert config.MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS == 50
    assert config.MAX_PARALLEL_VALIDATOR_CALLS == 50
    assert config.MAX_PARALLEL_CATALOG_CALLS == 50
    assert config.MAX_PARALLEL_DUPLICATE_VALIDATOR_CALLS == 50
    assert config.DEEPSEEK_CONCURRENCY_LIMIT == 50


def test_ingestion_task_has_agreed_wall_clock_limits():
    assert ingest_document.time_limit == 600
    assert ingest_document.soft_time_limit == 590


def test_worker_uses_terminable_process_pool_and_process_liveness_healthcheck():
    compose = (Path(__file__).parents[1] / "compose.yaml").read_text(encoding="utf-8")
    assert '"--pool=prefork", "--concurrency=1"' in compose
    assert "psutil.process_iter" in compose
    assert "inspect\", \"ping" not in compose


def test_cancel_job_is_owned_persisted_and_terminated(monkeypatch):
    _session_fakes(monkeypatch)
    job_id = "22222222-2222-4222-8222-222222222222"
    terminated = []
    monkeypatch.setattr(
        repositories,
        "get_job_for_session",
        lambda requested, session_id, user_id=None: {"id": requested},
    )
    monkeypatch.setattr(
        repositories,
        "cancel_job",
        lambda requested: {
            "id": requested,
            "document_id": "33333333-3333-4333-8333-333333333333",
            "session_id": "11111111-1111-4111-8111-111111111111",
            "type": "document_ingestion",
            "status": "cancelled",
            "stage": "cancelled",
        },
    )
    monkeypatch.setattr(
        "app.api.job_routes.job_service.terminate_job",
        lambda requested, **kwargs: terminated.append((requested, kwargs)),
    )

    response = TestClient(app).delete(f"/api/v1/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert terminated == [(job_id, {
        "document_id": "33333333-3333-4333-8333-333333333333",
        "session_id": "11111111-1111-4111-8111-111111111111",
        "cleanup_document": True,
    })]


def test_owned_exam_usage_endpoint_returns_persisted_agent_totals(monkeypatch):
    _session_fakes(monkeypatch)
    summary = {
        "exam_id": "exam_usage", "provider_calls": 2,
        "totals": {"calls": 2, "input_tokens": 30, "output_tokens": 7,
                   "reasoning_tokens": 2, "estimated_cost_usd": 0.03,
                   "latency_ms": 80},
        "agents": [{"agent": "task_alignment_validator", "calls": 2,
                    "input_tokens": 30, "output_tokens": 7,
                    "reasoning_tokens": 2, "estimated_cost_usd": 0.03,
                    "latency_ms": 80}],
        "stages": [], "stage_wall_time_ms": 120,
    }
    monkeypatch.setattr(
        repositories, "get_exam_usage_summary",
        lambda exam_id, session_id, user_id=None: summary,
    )
    response = TestClient(app).get("/api/v1/exams/exam_usage/usage")
    assert response.status_code == 200
    assert response.json()["provider_calls"] == 2
    assert response.json()["agents"][0]["estimated_cost_usd"] == 0.03


def test_local_storage_rejects_keys_outside_root(tmp_path):
    storage = LocalFileStorage(tmp_path / "root")
    source = tmp_path / "source.pdf"
    source.write_bytes(b"pdf")
    with pytest.raises(ValueError):
        storage.put_file("../escape.pdf", source)


def test_postgres_chunk_migration_has_document_isolation_and_lookup_indexes():
    migration = (
        Path(__file__).parents[1]
        / "migrations" / "versions" / "0005_postgres_document_chunks.py"
    ).read_text(encoding="utf-8")
    assert "document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE" in migration
    assert "document_chunks_document_order_idx" in migration
    assert "document_chunks_section_idx" in migration
    assert "document_chunks_subsection_idx" in migration
