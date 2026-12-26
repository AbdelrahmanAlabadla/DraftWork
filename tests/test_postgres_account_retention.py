import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app import db
from app.api import repositories as repo
from app.offline.chunk_store import ChunkStore
from app.offline.processed_cache import processed_document_key

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_RETENTION_TESTS") != "1",
    reason="requires an isolated migrated PostgreSQL database",
)


def account():
    clerk = f"test_{uuid.uuid4().hex}"
    user = str(repo.upsert_user(clerk_user_id=clerk)["id"])
    ids = [str(repo.create_session(uuid.uuid4().hex)["id"]) for _ in range(3)]
    for session in ids:
        repo.claim_session(session, user)
    return clerk, user, ids


def upload(session, user, sha="1" * 64):
    return repo.create_document_with_job(
        session_id=session, user_id=user, filename="test.pdf",
        media_type="application/pdf", size_bytes=5, sha256=sha,
        source_storage_key=f"sessions/{session}/documents/test/source.pdf",
    )


def mark_ready(document, job):
    with db.connection() as conn:
        conn.execute("UPDATE jobs SET status='completed', finished_at=NOW()-interval '40 days' WHERE id=%s", (job["id"],))
        conn.execute("UPDATE documents SET status='ready', active_index_job_id=%s WHERE id=%s", (job["id"], document["id"]))
        conn.commit()


def test_sources_indexes_and_running_jobs_survive_session_cleanup():
    _, user, (old, new, _) = account()
    _, other, (other_session, *_) = account()
    doc, ingest = upload(old, user)
    mark_ready(doc, ingest)
    did, jid = str(doc["id"]), str(ingest["id"])
    child_id = f"c-{did}"
    ChunkStore().replace_document({"children": [{"child_id": child_id, "content": "preserved"}]},
                                  document_id=did, session_id=old, job_id=jid)
    with db.connection() as conn:
        conn.execute("UPDATE sessions SET expires_at=now()-interval '1 minute' WHERE id=%s", (old,))
        conn.commit()
    assert did not in {str(item["id"]) for item in repo.cleanup_document_candidates(
        abandoned_after_seconds=0, limit=100)}
    repo.cleanup_database_records(terminal_job_days=30)
    retained = repo.get_document_for_session(did, new, user)
    assert retained["session_id"] is None
    assert str(retained["active_index_job_id"]) == jid
    assert ChunkStore().get_by_child_ids(did, [child_id], job_id=jid)[0]["content"] == "preserved"
    with pytest.raises(repo.ResourceNotFound):
        repo.get_document_for_session(did, other_session, other)
    assert repo.create_generation_job(
        session_id=new, user_id=user, public=True, document_id=did, request_data={}
    )["status"] == "queued"
    with db.connection() as conn:
        conn.execute("UPDATE sessions SET expires_at=now()-interval '1 minute' WHERE id=%s", (new,))
        conn.commit()
    repo.cleanup_database_records(terminal_job_days=30)
    with db.connection() as conn:
        assert conn.execute("SELECT 1 FROM sessions WHERE id=%s", (new,)).fetchone()


def test_concurrent_ingestion_is_account_scoped():
    _, user, (first, second, _) = account()
    def attempt(index, session):
        try:
            return upload(session, user, f"{index:064x}")
        except repo.JobLimitExceeded:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [1, 2], [first, second]))
    assert sum(value is not None for value in results) == 1


def submit_with_key(session, user, sha, key):
    return repo.create_document_with_job_idempotent(
        session_id=session, user_id=user, filename="test.pdf",
        media_type="application/pdf", size_bytes=5, sha256=sha,
        source_storage_key=f"fixture/{uuid.uuid4()}", document_id=str(uuid.uuid4()),
        idempotency_key=key, request_hash=sha,
    )


@pytest.mark.parametrize("idempotent", [True, False])
def test_upload_reuses_only_matching_offline_fingerprint(monkeypatch, idempotent):
    _, user, (first, second, _) = account()
    sha = "e" * 64

    def submit(session):
        if idempotent:
            return submit_with_key(session, user, sha, "same-key")
        document, job = upload(session, user, sha)
        return document, job, bool(job.get("_document_reused"))

    monkeypatch.setattr(repo.config, "V3_OFFLINE_ENABLED", False)
    legacy, old_job, reused = submit(first)
    assert not reused
    mark_ready(legacy, old_job)
    old_child = f"legacy-{legacy['id']}"
    ChunkStore().replace_document({"children": [{"child_id": old_child, "content": "legacy"}]},
                                  document_id=str(legacy["id"]), session_id=first, job_id=str(old_job["id"]))
    assert submit(second)[0]["id"] == legacy["id"]

    monkeypatch.setattr(repo.config, "V3_OFFLINE_ENABLED", True)
    current, current_job, reused = submit(second)
    assert not reused and current["id"] != legacy["id"] and current_job["id"] != old_job["id"]
    assert current["stats"]["processed_document_key"] == processed_document_key(sha)
    assert current_job["status"] == "queued"
    assert repo.get_document_for_session(str(legacy["id"]), second, user)["status"] == "ready"
    assert ChunkStore().get_by_child_ids(str(legacy["id"]), [old_child], job_id=str(old_job["id"]))[0]["content"] == "legacy"
    mark_ready(current, current_job)
    assert submit(first)[0]["id"] == current["id"]


def test_stale_cross_session_upload_keys_are_replaced(monkeypatch):
    _, user, (first, second, remaining) = account()
    _, other, (other_session, *_) = account()
    sha = "e" * 64
    monkeypatch.setattr(repo.config, "V3_OFFLINE_ENABLED", False)
    old, job, _ = submit_with_key(first, user, sha, "same")
    mark_ready(old, job)
    other_doc, _, _ = submit_with_key(other_session, other, sha, "same")
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO idempotency_records
                   (session_id, endpoint, idempotency_key, request_hash, job_id, document_id, expires_at)
               SELECT %s, endpoint, idempotency_key, request_hash, job_id, document_id,
                      expires_at + interval '1 minute'
                 FROM idempotency_records WHERE session_id = %s AND idempotency_key = 'same'""",
            (second, first),
        )
        conn.commit()
    monkeypatch.setattr(repo.config, "V3_OFFLINE_ENABLED", True)
    with pytest.raises(repo.IdempotencyConflict):
        submit_with_key(first, user, "d" * 64, "same")
    current, current_job, reused = submit_with_key(first, user, sha, "same")
    assert not reused and current["id"] != old["id"]
    assert submit_with_key(second, user, sha, "same")[1]["id"] == current_job["id"]
    assert submit_with_key(remaining, user, sha, "other-key")[1]["id"] == current_job["id"]
    with db.connection() as conn:
        assert conn.execute(
            "SELECT document_id FROM idempotency_records WHERE session_id=%s AND idempotency_key='same'",
            (other_session,),
        ).fetchone()[0] == other_doc["id"]


@pytest.mark.parametrize("idempotent", [True, False])
def test_concurrent_identical_uploads_share_one_ingestion(idempotent):
    clerk, user, (first, second, _) = account()
    barrier = Barrier(2)
    sha = "f" * 64

    def submit(session):
        barrier.wait(timeout=10)
        if idempotent:
            return submit_with_key(session, user, sha, session)
        document, job = upload(session, user, sha)
        return document, job, bool(job.get("_document_reused"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, [first, second]))
    assert len({doc["id"] for doc, _, _ in results}) == 1
    assert len({job["id"] for _, job, _ in results}) == 1
    assert sorted(reused for _, _, reused in results) == [False, True]
    with db.connection() as conn:
        assert conn.execute(
            "SELECT count(*) FROM ingestion_admissions WHERE clerk_user_id=%s", (clerk,)
        ).fetchone()[0] == 1


def test_verified_admin_admission_keeps_accounting_and_skips_job_limits():
    clerk, user, (session, _, _) = account()
    for index in range(4):
        document, ingest = repo.create_document_with_job(
            session_id=session, user_id=user, filename="admin.pdf",
            media_type="application/pdf", size_bytes=5, sha256=f"{index:064x}",
            source_storage_key=f"fixture/{uuid.uuid4()}", unlimited_admission=True,
        )
    mark_ready(document, ingest)
    for _ in range(4):
        job = repo.create_generation_job(
            session_id=session, user_id=user, document_id=str(document["id"]),
            request_data={}, public=True, unlimited_admission=True,
        )
        assert job["status"] == "queued"
    with db.connection() as conn:
        for table in ("ingestion_admissions", "generation_admissions"):
            count = conn.execute(
                f"SELECT count(*) FROM {table} WHERE clerk_user_id = %s", (clerk,)
            ).fetchone()[0]
            assert count == 4


def test_ingestion_daily_admission_survives_deletion_and_reuses_owned_ready_source():
    clerk, user, (first, second, _) = account()

    def submit(session, sha, key):
        return repo.create_document_with_job_idempotent(
            session_id=session, user_id=user, filename="fixture.pdf", media_type="application/pdf",
            size_bytes=5, sha256=sha * 64, source_storage_key=f"fixture/{uuid.uuid4()}",
            document_id=str(uuid.uuid4()), idempotency_key=key, request_hash=sha,
        )

    docs = []
    for sha in "abc":
        document, job, reused = submit(first, sha, sha)
        assert not reused
        mark_ready(document, job)
        docs.append(document)
    assert submit(second, "a", "a")[2]
    existing, _, reused = submit(second, "a", "another-key")
    assert reused and existing["id"] == docs[0]["id"]
    with db.connection() as conn:
        conn.execute("UPDATE documents SET status='deleted' WHERE id=%s", (docs[0]["id"],))
        conn.commit()
    with pytest.raises(repo.IngestionQuotaExceeded):
        submit(second, "d", "d")
    with db.connection() as conn:
        conn.execute(
            """UPDATE ingestion_admissions SET admitted_at =
                   (date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') - INTERVAL '1 second'
               WHERE clerk_user_id=%s""",
            (clerk,),
        )
        conn.commit()
    assert not submit(second, "d", "d")[2]


def test_generation_paid_retry_allowance_excludes_pre_provider_failure():
    clerk, user, (session, _, _) = account()
    document, ingest = upload(session, user)
    mark_ready(document, ingest)

    def attempt(*, paid):
        job = repo.create_generation_job(
            session_id=session, user_id=user, public=True,
            document_id=str(document["id"]), request_data={},
        )
        job_id = str(job["id"])
        if paid:
            repo.record_llm_usage(
                job_id=job_id, provider="offline", model="fixture", operation="generator",
                input_tokens=3, output_tokens=1, cached_tokens=0, reasoning_tokens=0,
                estimated_cost_usd=0.01,
            )
        repo.fail_job(job_id, "PROVIDER_UNAVAILABLE", "offline fixture")
        repo.fail_job(job_id, "PROVIDER_UNAVAILABLE", "duplicate offline completion")
        with db.connection() as conn:
            values = conn.execute(
                "SELECT refunded, paid_refund, paid_retry FROM generation_admissions WHERE job_id=%s",
                (job_id,),
            ).fetchone()
            conn.execute(
                """UPDATE generation_admissions SET admitted_at=GREATEST(
                       (date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'),
                       now()-interval '2 minutes') WHERE clerk_user_id=%s""",
                (clerk,),
            )
            conn.commit()
        return values

    assert attempt(paid=False) == (True, False, False)
    assert attempt(paid=True) == (True, True, False)
    assert attempt(paid=False) == (True, False, True)
    assert attempt(paid=True) == (True, True, True)
    assert attempt(paid=True) == (True, True, True)
    with pytest.raises(repo.GenerationRetryAllowanceExceeded):
        attempt(paid=False)


def test_replay_and_audit_require_the_actual_owner_and_job():
    _, owner, (session, _, _) = account()
    _, other, (other_session, _, _) = account()
    document, ingestion = upload(session, owner)
    mark_ready(document, ingestion)
    source = repo.create_generation_job(
        session_id=session, user_id=owner, public=True, document_id=str(document["id"]),
        request_data={"tasks": [["mcq", 1]], "child_ids": ["fixture"]},
    )
    assert not other_session == session
    repo.fail_job(str(source["id"]), "QUEUE_UNAVAILABLE", "offline fixture")
    with pytest.raises(repo.ResourceNotFound):
        repo.create_generation_replay_job(source_job_id=str(source["id"]), user_id=other)
    replay = repo.create_generation_replay_job(source_job_id=str(source["id"]), user_id=owner)
    claim = repo.claim_job(str(replay["id"]), "isolated-test")
    assert claim
    with pytest.raises(repo.StaleCheckpoint):
        repo.append_exam_audit_event(
            source["exam_id"], job_id=str(replay["id"]), claim_generation=claim["claim_generation"],
            checkpoint_revision=1, request_fingerprint="fixture", stage="generation",
            event_type="questions_generated", payload={},
        )
    repo.append_exam_audit_event(
        replay["exam_id"], job_id=str(replay["id"]), claim_generation=claim["claim_generation"],
        checkpoint_revision=1, request_fingerprint="fixture", stage="generation",
        event_type="questions_generated", payload={},
    )
    with pytest.raises(repo.ResourceNotFound):
        repo.list_exam_audit_events(replay["exam_id"], other_session, other)


def test_generation_limits_refunds_and_replays_persist_across_sessions():
    clerk, user, (first, second, third) = account()
    doc, ingest = upload(first, user)
    mark_ready(doc, ingest)

    def request(session, key=None, benchmark=False):
        return repo.create_generation_job(
            session_id=session, user_id=user, public=not benchmark,
            benchmark=benchmark, document_id=str(doc["id"]), request_data={},
            idempotency_key=key, request_hash="same-request" if key else None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = list(pool.map(lambda session: request(session, "replay"), [first, second]))
    assert jobs[0]["id"] == jobs[1]["id"]
    assert sum(job["_idempotency_reused"] for job in jobs) == 1
    with pytest.raises(repo.JobLimitExceeded):
        request(third)
    with pytest.raises(repo.JobLimitExceeded):
        request(third, benchmark=True)
    repo.fail_job(str(jobs[0]["id"]), "QUEUE_UNAVAILABLE", "system failure")
    db.close_pool()
    retry = request(third)
    with db.connection() as conn:
        assert conn.execute("SELECT refunded FROM generation_admissions WHERE job_id=%s",
                            (jobs[0]["id"],)).fetchone() == (True,)
        conn.execute("UPDATE jobs SET status='completed' WHERE id=%s", (retry["id"],))
        conn.commit()
    with pytest.raises(repo.GenerationRateLimitExceeded):
        request(first)
    with db.connection() as conn:
        conn.execute("UPDATE generation_admissions SET admitted_at=now()-interval '2 minutes' WHERE clerk_user_id=%s", (clerk,))
        conn.commit()
    third_job = request(first)
    with db.connection() as conn:
        conn.execute("UPDATE jobs SET status='completed' WHERE id=%s", (third_job["id"],))
        # Use a fixed UTC boundary inside transactions, including on the first day of a month.
        conn.execute("UPDATE generation_admissions SET admitted_at=date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' WHERE clerk_user_id=%s", (clerk,))
        conn.commit()
    with pytest.raises((repo.GenerationRateLimitExceeded, repo.GenerationQuotaExceeded)):
        request(second)
    with db.connection() as conn:
        conn.execute("UPDATE generation_admissions SET admitted_at=(date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') - interval '1 day' WHERE clerk_user_id=%s", (clerk,))
        conn.commit()
    assert request(second, benchmark=True)["status"] == "queued"
    with db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM generation_admissions WHERE clerk_user_id=%s",
                            (clerk,)).fetchone() == (3,)
        conn.execute("UPDATE jobs SET status='completed' WHERE document_id=%s", (doc["id"],))
        conn.commit()
    assert request(second)["status"] == "queued"



def test_monthly_quota_counts_admissions_independently_of_jobs():
    clerk, user, (session, *_) = account()
    doc, ingest = upload(session, user)
    mark_ready(doc, ingest)
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO generation_admissions (job_id, clerk_user_id, admitted_at)
               SELECT gen_random_uuid(), %s,
                   date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
               FROM generate_series(1, 15)""", (clerk,)
        )
        conn.commit()
    with db.connection() as conn, conn.cursor(row_factory=repo.dict_row) as cursor:
        # On the first day of the month daily and monthly quotas overlap.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(repo.config, "PUBLIC_GENERATION_JOBS_PER_DAY", 100)
            patch.setattr(repo.config, "PUBLIC_GENERATION_JOBS_PER_MINUTE", 100)
            with pytest.raises(repo.GenerationQuotaExceeded, match="Monthly"):
                repo._check_generation_quota(cursor, clerk)
    with db.connection() as conn:
        conn.execute("UPDATE generation_admissions SET admitted_at=admitted_at-interval '1 second' WHERE clerk_user_id=%s", (clerk,))
        conn.commit()
    assert repo.create_generation_job(
        session_id=session, user_id=user, public=True, document_id=str(doc["id"]), request_data={}
    )["status"] == "queued"
