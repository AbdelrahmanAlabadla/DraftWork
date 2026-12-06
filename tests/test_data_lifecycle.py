from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect

from app import config, db, privacy_cleanup
from app.api import repositories, session_middleware
from app.api.data_lifecycle import ErasureConflict, request_erasure
from app.api.main import application
from app.auth.clerk import ClerkIdentity
from app.llm.deepseek import DeepSeekClient
from app.llm.openai_client import OpenAIClient
from app.logging_conf import JsonFormatter
from app.offline import processed_cache
from tests.test_postgres_account_retention import account, mark_ready
from tests.test_legal_browser import AccountAPI, browser, site


isolated_postgres = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_RETENTION_TESTS") != "1",
    reason="requires an isolated migrated PostgreSQL database",
)


@pytest.fixture(autouse=True)
def block_live_clerk_erasure(monkeypatch):
    def blocked(_subject):
        pytest.fail("Lifecycle tests must mock Clerk deletion")

    monkeypatch.setattr(privacy_cleanup, "delete_identity", blocked)


@isolated_postgres
def test_cross_account_cache_ownership_and_last_reference_erasure(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setattr(config, "PROCESSED_DOCUMENT_CACHE_DIR", str(tmp_path / "processed"))
    monkeypatch.setattr(config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path / "catalog"))
    monkeypatch.setattr(config, "STRUCTURES_DIR", str(tmp_path / "structures"))
    monkeypatch.setattr(config, "PARSED_OUTPUT_DIR", str(tmp_path / "diagnostics"))
    first, second = account(), account()
    sha = uuid.uuid4().hex * 2

    def upload(owner):
        _, user, (session, *_) = owner
        doc_id = str(uuid.uuid4())
        source = f"sessions/{session}/documents/{doc_id}/source.pdf"
        privacy_cleanup.get_file_storage().put_bytes(source, b"test PDF")
        return repositories.create_document_with_job(
            session_id=session, user_id=user, filename="isolated.pdf",
            media_type="application/pdf", size_bytes=8, sha256=sha,
            source_storage_key=source, document_id=doc_id,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        (doc1, job1), (doc2, job2) = list(pool.map(upload, (first, second)))
    first_id, second_id = str(doc1["id"]), str(doc2["id"])
    cache = processed_cache.save_processed_document(
        sha, structure={"children": [], "parents": []}, metadata={},
    )
    catalog = Path(config.ASSESSMENT_CATALOG_CACHE_DIR) / "aa" / "test.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_text(json.dumps({"source_document_hash": sha}), encoding="utf-8")
    for path in (cache, catalog):
        os.utime(path, (1000000000, 1000000000))
    assert privacy_cleanup.expire_privacy_artifacts()["unreferenced_caches"] == 0
    with pytest.raises(ErasureConflict, match="deletion_wait_for_jobs"):
        request_erasure(first[1], "document", first_id)
    mark_ready(doc1, job1)
    mark_ready(doc2, job2)

    async def authenticate_first(_request, **_kwargs):
        return ClerkIdentity(first[0])

    monkeypatch.setattr(session_middleware, "authenticate", authenticate_first)
    client = TestClient(application)
    assert client.delete(f"/api/v1/documents/{second_id}").status_code == 404
    assert client.delete(f"/api/v1/documents/{first_id}").status_code == 202
    assert repositories.get_document(first_id) is None
    assert privacy_cleanup.process_erasures() >= 1
    assert cache.exists() and catalog.exists()
    assert processed_cache.load_processed_document(sha) is not None
    assert repositories.get_document(second_id) is not None

    request_erasure(second[1], "document", second_id)
    assert privacy_cleanup.process_erasures() >= 1
    assert not cache.exists()
    assert not catalog.exists()
    for document in (doc1, doc2):
        with pytest.raises(FileNotFoundError):
            with privacy_cleanup.get_file_storage().materialize(document["source_storage_key"]):
                pytest.fail("Deleted source was still available")


@isolated_postgres
def test_saved_exam_dependency_and_account_clerk_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path))
    clerk_id, user, (session, *_) = account()
    other_clerk, other_user, _ = account()
    doc_id = str(uuid.uuid4())
    document, ingestion = repositories.create_document_with_job(
        session_id=session, user_id=user, filename="archive.pdf",
        media_type="application/pdf", size_bytes=1, sha256=uuid.uuid4().hex * 2,
        source_storage_key=f"sessions/{session}/documents/{doc_id}/source.pdf", document_id=doc_id,
    )
    mark_ready(document, ingestion)
    job = repositories.create_generation_job(
        session_id=session, user_id=user, document_id=doc_id, request_data={}, public=True,
    )
    exam_id = job["exam_id"]
    with db.connection() as conn:
        conn.execute("UPDATE jobs SET status='completed', finished_at=now() WHERE id=%s", (job["id"],))
        conn.execute("UPDATE exams SET status='complete' WHERE id=%s", (exam_id,))
    with pytest.raises(ErasureConflict, match="document_has_saved_exams"):
        request_erasure(user, "document", doc_id)
    with pytest.raises(repositories.ResourceNotFound):
        request_erasure(other_user, "exam", exam_id)
    request_erasure(user, "exam", exam_id)
    with db.connection() as conn:
        assert not conn.execute("SELECT 1 FROM exam_audit_events WHERE exam_id=%s", (exam_id,)).fetchone()
    async def authenticate_owner(_request, **_kwargs):
        return ClerkIdentity(clerk_id)

    monkeypatch.setattr(session_middleware, "authenticate", authenticate_owner)
    monkeypatch.setattr(config, "SESSION_COOKIE_NAME", "__Host-erasure_test")
    monkeypatch.setattr(config, "SESSION_COOKIE_SECURE", True)
    response = TestClient(application, base_url="https://testserver").delete("/api/v1/me")
    assert response.status_code == 202
    assert "Max-Age=0" in response.headers["Set-Cookie"]
    assert "Secure" in response.headers["Set-Cookie"]
    with pytest.raises(repositories.AccountErased):
        repositories.upsert_user(clerk_id)
    assert repositories.get_user_by_clerk_id(other_clerk)
    calls = []

    def retry_once(subject):
        calls.append(subject)
        if len(calls) == 1:
            raise TimeoutError("simulated Clerk timeout")

    monkeypatch.setattr(privacy_cleanup, "delete_identity", retry_once)
    privacy_cleanup.process_erasures()
    with db.connection() as conn:
        assert conn.execute(
            "SELECT completed_at FROM data_erasures WHERE clerk_user_id=%s", (clerk_id,)
        ).fetchone() == (None,)
        conn.execute("UPDATE data_erasures SET next_attempt_at=now() WHERE clerk_user_id=%s", (clerk_id,))
    privacy_cleanup.process_erasures()
    assert calls == [clerk_id, clerk_id]
    assert repositories.get_user_by_clerk_id(clerk_id) is None
    with db.connection() as conn:
        assert conn.execute(
            """SELECT clerk_user_id, artifacts, completed_at IS NOT NULL FROM data_erasures
               WHERE account_digest=%s""",
            (repositories.account_digest(clerk_id),),
        ).fetchone() == (None, {}, True)


def test_production_logging_and_provider_diagnostics_omit_free_text(monkeypatch):
    secret = "example-private-question-and-token"
    record = logging.LogRecord("VALIDATION", logging.ERROR, __file__, 17, "Question: %s", (secret,), None)
    record.event = "validation_failed"
    record.duration_ms = 42
    record.provider_request_id = secret
    entry = json.loads(JsonFormatter(sensitive_diagnostics=False).format(record))
    assert secret not in json.dumps(entry)
    assert entry["event"] == "validation_failed"
    assert entry["duration_ms"] == 42
    monkeypatch.setattr(config, "SENSITIVE_DIAGNOSTICS", False)
    assert DeepSeekClient._bounded_response_diagnostic(secret) == {"raw_response_length": len(secret)}


def test_worker_redirects_sdk_stdout_to_protected_logging(monkeypatch):
    from app.jobs import celery_app as worker

    calls = []
    monkeypatch.setattr(config, "SENSITIVE_DIAGNOSTICS", False)
    monkeypatch.setattr(worker, "configure_logging", lambda level: calls.append(("configure", level)))
    monkeypatch.setattr(worker.celery_app.log, "redirect_stdouts", lambda level: calls.append(("stdout", level)))
    worker.setup_worker_logging()
    assert calls == [("configure", config.LOG_LEVEL), ("stdout", "WARNING")]


def test_openai_response_storage_opt_out(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "offline")

    async def capture(_client, **kwargs):
        return kwargs

    monkeypatch.setattr(DeepSeekClient, "_sdk_request", capture)
    result = asyncio.run(OpenAIClient()._sdk_request(timeout=10, input="sample"))
    assert result["store"] is False
    assert result["input"] == "sample"


@pytest.mark.parametrize(("language", "button", "confirmation"), [
    ("en", "Delete document", "Permanently delete this PDF"),
    ("ar", "حذف المستند", "هل تريد حذف ملف PDF"),
])
def test_document_deletion_requires_localized_confirmation(site, browser, language, button, confirmation):
    page = browser.new_page()
    page.add_init_script(f"localStorage.setItem('ui_lang', '{language}')")
    AccountAPI(page, site, signed_in=True)
    document_id = str(uuid.uuid4())
    requested = []
    page.route("**/api/v1/documents", lambda route: route.fulfill(
        json={"documents": [{"document_id": document_id, "filename": "sample.pdf"}]},
    ))

    def handle_delete(route):
        requested.append((route.request.method, urlsplit(route.request.url).path))
        route.fulfill(status=202, json={"status": "deletion_accepted"})

    page.route(f"**/api/v1/documents/{document_id}", handle_delete)
    page.goto(site + "/index.html")
    page.wait_for_function("Boolean(window.accountMenu)")
    page.evaluate("""() => {
        const host = document.createElement("div");
        document.body.prepend(host);
        accountMenu.userProfileProps.customPages.find(item => item.url === "draftwork-documents").mount(host);
    }""")
    remove = page.get_by_role("button", name=button)

    def dismiss(dialog):
        assert confirmation in dialog.message
        dialog.dismiss()

    page.once("dialog", dismiss)
    remove.click()
    assert requested == []
    page.once("dialog", lambda dialog: dialog.accept())
    remove.click()
    expect(remove).to_have_count(0)
    assert requested == [("DELETE", f"/api/v1/documents/{document_id}")]
    page.close()
