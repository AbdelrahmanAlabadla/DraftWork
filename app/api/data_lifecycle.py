"""Transactional erasure of account-owned records and durable cleanup requests."""
from __future__ import annotations

import uuid
from typing import Literal

from psycopg.rows import dict_row

from app import config, db
from app.api import repositories as repo


class ErasureConflict(ValueError):
    pass


def record_clerk_erasure(clerk_user_id: str) -> None:
    digest = repo.account_digest(clerk_user_id)
    with db.connection() as conn, conn.cursor() as cursor:
        repo.lock_clerk_account_digest(cursor, digest)
        cursor.execute(
            "INSERT INTO clerk_erasure_intents (account_digest) VALUES (%s) ON CONFLICT DO NOTHING",
            (digest,),
        )


def process_clerk_erasure_intents() -> int:
    with db.connection() as conn, conn.cursor() as cursor:
        cursor.execute(
            """SELECT account_digest FROM clerk_erasure_intents
               WHERE completed_at IS NULL AND next_attempt_at <= now()
               ORDER BY next_attempt_at, account_digest LIMIT %s""",
            (config.CLEANUP_BATCH_SIZE,),
        )
        pending = [row[0] for row in cursor.fetchall()]
    completed = 0
    for digest in pending:
        with db.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            repo.lock_clerk_account_digest(cursor, digest)
            cursor.execute(
                """SELECT 1 FROM clerk_erasure_intents WHERE account_digest = %s
                   AND completed_at IS NULL AND next_attempt_at <= now()""",
                (digest,),
            )
            if not cursor.fetchone():
                continue
            try:
                with conn.transaction():
                    cursor.execute(
                        """SELECT id FROM users WHERE
                           encode(sha256(convert_to(clerk_user_id, 'UTF8')), 'hex') = %s""",
                        (digest,),
                    )
                    account = cursor.fetchone()
                    if account:
                        _request_erasure(cursor, str(account["id"]), "account", upstream_deleted=True)
            except ErasureConflict:
                cursor.execute(
                    """UPDATE clerk_erasure_intents SET next_attempt_at = now() + interval '5 minutes'
                       WHERE account_digest = %s""",
                    (digest,),
                )
                continue
            cursor.execute(
                "UPDATE clerk_erasure_intents SET completed_at = now() WHERE account_digest = %s",
                (digest,),
            )
            completed += 1
    return completed


def request_erasure(user_id: str, kind: Literal["document", "exam", "account"], item_id: str = "") -> None:
    with db.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        _request_erasure(cursor, user_id, kind, item_id)


def _request_erasure(cursor, user_id: str, kind: str, item_id: str = "", *, upstream_deleted: bool = False) -> None:
    clerk_id = repo._lock_account(cursor, user_id, upstream_deleted=upstream_deleted)
    documents = []
    if kind != "exam":
        cursor.execute(
            """SELECT id, source_storage_key, sha256
               FROM documents WHERE user_id = %s AND (%s = '' OR id::text = %s)
               ORDER BY id FOR UPDATE""",
            (user_id, item_id, item_id),
        )
        documents = cursor.fetchall()
        if kind == "document" and not documents:
            raise repo.ResourceNotFound("Document not found")
    document_ids = [document["id"] for document in documents]
    cursor.execute(
        """SELECT id, job_id, user_id, document_id, status FROM exams
           WHERE (user_id = %s AND (%s = 'account' OR (%s = 'exam' AND id = %s)))
              OR document_id = ANY(%s::uuid[])
           ORDER BY id""",
        (user_id, kind, kind, item_id, document_ids),
    )
    exams = cursor.fetchall()
    if kind == "exam" and not exams:
        raise repo.ResourceNotFound("Exam not found")
    for exam in exams:
        if kind == "document" and (
            str(exam["user_id"]) != user_id or exam["status"] in {"complete", "partial"}
        ):
            raise ErasureConflict("document_has_saved_exams")
    foreign_job_ids = [exam["job_id"] for exam in exams
                       if str(exam["user_id"]) != user_id and exam["job_id"]]
    exams = [exam for exam in exams if str(exam["user_id"]) == user_id]
    exam_ids = [exam["id"] for exam in exams]
    job_ids = [exam["job_id"] for exam in exams if exam["job_id"]]
    cursor.execute(
        """SELECT j.id, j.status IN ('queued', 'running', 'retrying') OR
                  (j.status = 'cancelled' AND j.finished_at >
                   now() - (%s * interval '1 second')) AS busy
           FROM jobs j
           WHERE j.id = ANY(%s::uuid[]) OR j.document_id = ANY(%s::uuid[])
              OR (%s = 'account' AND j.session_id IN
                  (SELECT id FROM sessions WHERE user_id = %s))
           ORDER BY j.id FOR UPDATE OF j""",
        (config.JOB_STALE_AFTER_SECONDS, job_ids, document_ids, kind, user_id),
    )
    jobs = cursor.fetchall()
    job_ids = [job["id"] for job in jobs]
    cursor.execute(
        """SELECT 1 FROM jobs WHERE status IN ('queued', 'running', 'retrying')
           AND request_data->>'replay_source_job_id' = ANY(%s::text[]) LIMIT 1""",
        ([str(job_id) for job_id in job_ids],),
    )
    if cursor.fetchone() or any(job["busy"] for job in jobs):
        raise ErasureConflict("deletion_wait_for_jobs")
    if kind == "account":
        cursor.execute(
            """SELECT id, status FROM evaluation_benchmarks
               WHERE owner_user_id = %s OR owner_session_id IN
                   (SELECT id FROM sessions WHERE user_id = %s) FOR UPDATE""",
            (user_id, user_id),
        )
        benchmarks = cursor.fetchall()
        if any(row["status"] in {"queued", "running"} for row in benchmarks):
            raise ErasureConflict("deletion_wait_for_jobs")
        cursor.execute(
            "DELETE FROM evaluation_benchmarks WHERE id = ANY(%s::uuid[])",
            ([row["id"] for row in benchmarks],),
        )

    if foreign_job_ids:
        cursor.execute("UPDATE jobs SET document_id = NULL WHERE id = ANY(%s::uuid[])", (foreign_job_ids,))
        job_ids = [job_id for job_id in job_ids if job_id not in foreign_job_ids]

    cursor.execute(
        "DELETE FROM evaluation_benchmark_runs WHERE job_id = ANY(%s::uuid[]) OR exam_id = ANY(%s::text[])",
        (job_ids, exam_ids),
    )
    cursor.execute(
        "DELETE FROM evaluation_runs WHERE job_id = ANY(%s::uuid[]) OR exam_id = ANY(%s::text[])",
        (job_ids, exam_ids),
    )
    cursor.execute(
        """DELETE FROM llm_request_events WHERE job_id = ANY(%s::uuid[])
           OR metadata->>'exam_id' = ANY(%s::text[])""",
        (job_ids, exam_ids),
    )
    cursor.execute("DELETE FROM llm_usage WHERE job_id = ANY(%s::uuid[])", (job_ids,))
    cursor.execute("DELETE FROM exams WHERE id = ANY(%s::text[])", (exam_ids,))
    cursor.execute("DELETE FROM jobs WHERE id = ANY(%s::uuid[])", (job_ids,))
    cursor.execute("DELETE FROM documents WHERE id = ANY(%s::uuid[])", (document_ids,))
    if kind == "account":
        cursor.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
        cursor.execute("DELETE FROM users WHERE id = %s", (user_id,))

    artifacts = {
        "documents": [
            {
                "id": str(document["id"]),
                "source_key": document["source_storage_key"],
                "sha256": document["sha256"],
            }
            for document in documents
        ],
        "exams": exam_ids,
    }
    cursor.execute(
        """INSERT INTO data_erasures
               (id, account_digest, clerk_user_id, artifacts, owner_user_id, target_kind, target_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (
            uuid.uuid4(), repo.account_digest(clerk_id) if kind == "account" else None,
            clerk_id if kind == "account" and not upstream_deleted else None,
            repo._jsonb(artifacts), user_id, kind, item_id or None,
        ),
    )
