import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import db
from app.api import repositories as repo
from app.offline.chunk_store import ChunkStore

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


def upload(session, user):
    return repo.create_document_with_job(
        session_id=session, user_id=user, filename="test.pdf",
        media_type="application/pdf", size_bytes=5, sha256="1" * 64,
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
    def attempt(session):
        try:
            return upload(session, user)
        except repo.JobLimitExceeded:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [first, second]))
    assert sum(value is not None for value in results) == 1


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
