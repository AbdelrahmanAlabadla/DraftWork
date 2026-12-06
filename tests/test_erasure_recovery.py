from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app import config, db, privacy_cleanup
from app.api import repositories as repo
from app.api.data_lifecycle import ErasureConflict, process_clerk_erasure_intents, request_erasure
from app.api.main import application
from scripts.replay_erasure_journal import read_journal, replay_journal
from tests.test_postgres_account_retention import account, mark_ready

requires_postgres = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_RETENTION_TESTS") != "1",
    reason="requires an isolated migrated PostgreSQL database",
)


def signed_event(subject, *, timestamp=None):
    key = b"offline-clerk-signing-secret-for-tests"
    stamp = str(int(time.time()) if timestamp is None else timestamp)
    message = "msg_offline_erasure"
    payload = json.dumps({"type": "user.deleted", "data": {"id": subject}}).encode()
    signature = hmac.digest(key, f"{message}.{stamp}.".encode() + payload, hashlib.sha256)
    return payload, {
        "svix-id": message, "svix-timestamp": stamp,
        "svix-signature": "v1," + base64.b64encode(signature).decode(),
    }, "whsec_" + base64.b64encode(key).decode()


def create_document(user, session):
    document_id = str(uuid.uuid4())
    key = f"sessions/{session}/documents/{document_id}/source.pdf"
    privacy_cleanup.get_file_storage().put_bytes(key, b"isolated data")
    return repo.create_document_with_job(
        session_id=session, user_id=user, filename="test.pdf", media_type="application/pdf",
        size_bytes=13, sha256=uuid.uuid4().hex * 2, source_storage_key=key,
        document_id=document_id,
    )


def test_clerk_webhook_rejects_forged_stale_and_oversized_requests(monkeypatch):
    payload, headers, secret = signed_event("user_fake")
    monkeypatch.setattr(config, "CLERK_WEBHOOK_SIGNING_SECRET", secret)
    client = TestClient(application)
    assert client.post("/webhooks/clerk", content=payload + b" ", headers=headers).status_code == 400
    stale, stale_headers, _ = signed_event("user_fake", timestamp=int(time.time()) - 600)
    assert client.post("/webhooks/clerk", content=stale, headers=stale_headers).status_code == 400
    assert client.post("/webhooks/clerk", content=b"x" * 65537, headers=headers).status_code == 413
    monkeypatch.setattr(config, "CLERK_WEBHOOK_SIGNING_SECRET", None)
    assert client.post("/webhooks/clerk", content=payload, headers=headers).status_code == 404


@requires_postgres
def test_clerk_erasure_is_deduplicated_and_fences_account_before_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path))
    subject = f"user_{uuid.uuid4().hex}"
    user = str(repo.upsert_user(subject)["id"])
    session = str(repo.create_session(uuid.uuid4().hex)["id"])
    repo.claim_session(session, user)
    doc, ingestion = create_document(user, session)
    payload, headers, secret = signed_event(subject)
    monkeypatch.setattr(config, "CLERK_WEBHOOK_SIGNING_SECRET", secret)
    client = TestClient(application)
    with ThreadPoolExecutor(max_workers=3) as pool:
        statuses = list(pool.map(
            lambda _: client.post("/webhooks/clerk", content=payload, headers=headers).status_code,
            range(3),
        ))
    assert statuses == [204, 204, 204]
    assert process_clerk_erasure_intents() == 0
    with pytest.raises(repo.AccountErased):
        repo.claim_session(session, user)
    with pytest.raises(repo.AccountErased):
        repo.upsert_user(subject)
    assert repo.get_document(str(doc["id"]))
    with db.connection() as conn:
        digest = repo.account_digest(subject)
        assert conn.execute(
            "SELECT count(*) FROM clerk_erasure_intents WHERE account_digest=%s", (digest,)
        ).fetchone() == (1,)
        conn.execute("UPDATE clerk_erasure_intents SET next_attempt_at=now() WHERE account_digest=%s", (digest,))
    mark_ready(doc, ingestion)
    db.close_pool()
    assert process_clerk_erasure_intents() == 1
    assert repo.get_user_by_clerk_id(subject) is None
    monkeypatch.setattr(privacy_cleanup, "delete_identity", lambda _subject: pytest.fail("Unexpected Clerk call"))
    assert privacy_cleanup.process_erasures() == 1
    assert client.post("/webhooks/clerk", content=payload, headers=headers).status_code == 204
    assert process_clerk_erasure_intents() == privacy_cleanup.process_erasures() == 0


@requires_postgres
def test_concurrent_account_erasure_upload_and_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path))
    _, user, (session, *_) = account()
    source, ingestion = create_document(user, session)
    mark_ready(source, ingestion)
    start = Barrier(3)

    def attempt(action):
        start.wait(timeout=5)
        try:
            action()
            return True
        except (repo.ResourceNotFound, ErasureConflict):
            return False

    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(attempt, (
            lambda: request_erasure(user, "account"),
            lambda: repo.create_document_with_job(
                session_id=session, user_id=user, filename="new.pdf", media_type="application/pdf",
                size_bytes=1, sha256=uuid.uuid4().hex * 2, source_storage_key="unmaterialized",
            ),
            lambda: repo.create_generation_job(
                session_id=session, user_id=user, public=True, document_id=str(source["id"]),
                request_data={},
            ),
        )))
    assert outcomes[0] != any(outcomes[1:])
    assert bool(repo.get_document(str(source["id"]))) != outcomes[0]
    monkeypatch.setattr(privacy_cleanup, "delete_identity", lambda _: None)
    if outcomes[0]:
        assert privacy_cleanup.process_erasures() == 1


@requires_postgres
def test_worker_crash_leaves_erasure_retryable_and_receipt_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", str(tmp_path))
    _, user, (session, *_) = account()
    source, ingestion = create_document(user, session)
    mark_ready(source, ingestion)
    request_erasure(user, "document", str(source["id"]))
    child = """
import os
from app import privacy_cleanup as cleanup
original = cleanup._purge_artifacts
def crash(cursor, artifacts):
    original(cursor, artifacts)
    os._exit(17)
cleanup._purge_artifacts = crash
cleanup.process_erasures()
"""
    result = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, timeout=30,
        env={**os.environ, "DATABASE_URL": config.DATABASE_URL, "LOCAL_STORAGE_ROOT": str(tmp_path)},
    )
    assert result.returncode == 17, result.stderr.decode(errors="replace")
    with db.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute("SELECT id, completed_at FROM data_erasures WHERE target_id=%s", (str(source["id"]),))
        receipt = cursor.fetchone()
        assert receipt["completed_at"] is None
    db.close_pool()
    assert privacy_cleanup.process_erasures() == 1
    assert privacy_cleanup.process_erasures() == 0
    # Recreate the pre-erasure row and file as an older snapshot would.
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
                 (id, session_id, user_id, status, original_filename, size_bytes, sha256, source_storage_key)
               VALUES (%s, %s, %s, 'ready', 'snapshot.pdf', 13, %s, %s)""",
            (source["id"], session, user, source["sha256"], source["source_storage_key"]),
        )
    privacy_cleanup.get_file_storage().put_bytes(source["source_storage_key"], b"restored data")
    import psycopg
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as connection:
        _, all_receipts = read_journal(connection)
        saved = [row for row in all_receipts if row["id"] == receipt["id"]]
        assert replay_journal(connection, set(), saved)["asset_receipts"] == 1
        assert repo.get_document(str(source["id"]))
        assert replay_journal(connection, set(), saved, apply=True)["asset_receipts"] == 1
    assert repo.get_document(str(source["id"])) is None
    assert privacy_cleanup.process_erasures() == 2
    with pytest.raises(FileNotFoundError):
        with privacy_cleanup.get_file_storage().materialize(source["source_storage_key"]):
            pytest.fail("Restored erased source remained accessible")
