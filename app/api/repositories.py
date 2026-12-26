from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app import config, db
from app.offline.processed_cache import processed_document_key
from app.privacy import redact_paths


class ResourceNotFound(KeyError):
    pass


class AccountErased(ResourceNotFound):
    pass


class InvalidState(RuntimeError):
    pass


class StaleJobExecution(InvalidState):
    """Raised when a worker attempts to write after losing its job claim."""


class StaleCheckpoint(InvalidState):
    """Raised when a checkpoint revision is replayed or arrives out of order."""


class JobLimitExceeded(RuntimeError):
    pass


class GenerationQuotaExceeded(RuntimeError):
    pass


class GenerationRetryAllowanceExceeded(GenerationQuotaExceeded):
    pass


class IngestionQuotaExceeded(RuntimeError):
    pass


class GenerationRateLimitExceeded(RuntimeError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("Generation rate limit exceeded")
        self.retry_after_seconds = max(1, retry_after_seconds)


class IdempotencyConflict(RuntimeError):
    pass


class SessionOwnershipConflict(RuntimeError):
    pass


def sanitize_jsonb(value: Any) -> Any:
    """Return a PostgreSQL-JSON-safe copy without changing valid Unicode.

    PostgreSQL text/JSONB cannot represent U+0000. Provider output can contain
    that control character inside an otherwise valid Python/Pydantic string, so
    replace only U+0000 with the Unicode replacement marker before persistence.
    This keeps the surrounding formula visible and makes corruption explicit.
    """
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd")
    if isinstance(value, dict):
        return {sanitize_jsonb(key): sanitize_jsonb(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_jsonb(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_jsonb(item) for item in value]
    return value


def _jsonb(value: Any) -> Jsonb:
    return Jsonb(sanitize_jsonb(value))


def hash_session_token(token: str) -> str:
    value = f"{config.SESSION_HASH_PEPPER}:{token}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def create_session(token_hash: str) -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=config.SESSION_TTL_SECONDS)
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """INSERT INTO sessions (id, token_hash, expires_at)
                   VALUES (%s, %s, %s)
                   RETURNING *""",
                (session_id, token_hash, expires_at),
            )
            row = cursor.fetchone()
        conn.commit()
    assert row is not None
    return dict(row)


def resolve_session(token_hash: str) -> dict[str, Any] | None:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """UPDATE sessions
                   SET last_seen_at = CURRENT_TIMESTAMP
                   WHERE token_hash = %s
                     AND revoked_at IS NULL
                     AND expires_at > CURRENT_TIMESTAMP
                   RETURNING *""",
                (token_hash,),
            )
            row = cursor.fetchone()
        conn.commit()
    return dict(row) if row else None


def revoke_session(session_id: str) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE sessions SET revoked_at = CURRENT_TIMESTAMP,
                          expires_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND revoked_at IS NULL""",
                (session_id,),
            )
        conn.commit()


def revoke_session_by_token_hash(token_hash: str) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE sessions SET revoked_at = CURRENT_TIMESTAMP,
                          expires_at = CURRENT_TIMESTAMP
                   WHERE token_hash = %s AND revoked_at IS NULL""",
                (token_hash,),
            )
        conn.commit()


def get_user_by_clerk_id(clerk_user_id: str) -> dict[str, Any] | None:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                "SELECT * FROM users WHERE clerk_user_id = %s",
                (clerk_user_id,),
            )
            row = cursor.fetchone()
    return dict(row) if row else None


def _lock_clerk_subject(cursor, clerk_user_id: str) -> None:
    lock_clerk_account_digest(cursor, account_digest(clerk_user_id))


def account_digest(clerk_user_id: str) -> str:
    return hashlib.sha256(clerk_user_id.encode("utf-8")).hexdigest()


def lock_clerk_account_digest(cursor, digest: str) -> None:
    cursor.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"account:{digest}",))


def _reject_erased_account(cursor, clerk_user_id: str) -> None:
    digest = account_digest(clerk_user_id)
    cursor.execute(
        """SELECT 1 FROM data_erasures WHERE account_digest = %s
           UNION ALL SELECT 1 FROM clerk_erasure_intents WHERE account_digest = %s""",
        (digest, digest),
    )
    if cursor.fetchone():
        raise AccountErased("Account deleted")


def upsert_user(
    clerk_user_id: str, *, primary_email: str | None = None,
    display_name: str | None = None, image_url: str | None = None,
) -> dict[str, Any]:
    user_id = str(uuid.uuid4())
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            _lock_clerk_subject(cursor, clerk_user_id)
            _reject_erased_account(cursor, clerk_user_id)
            cursor.execute(
                """INSERT INTO users (
                       id, clerk_user_id, primary_email, display_name, image_url,
                       last_login_at
                   ) VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                   ON CONFLICT (clerk_user_id) DO UPDATE SET
                       primary_email = COALESCE(EXCLUDED.primary_email, users.primary_email),
                       display_name = COALESCE(EXCLUDED.display_name, users.display_name),
                       image_url = COALESCE(EXCLUDED.image_url, users.image_url),
                       last_login_at = CURRENT_TIMESTAMP,
                       updated_at = CURRENT_TIMESTAMP
                   RETURNING *""",
                (user_id, clerk_user_id, primary_email, display_name, image_url),
            )
            row = cursor.fetchone()
        conn.commit()
    assert row is not None
    return dict(row)


def claim_session(session_id: str, user_id: str) -> dict[str, Any]:
    """Attach one anonymous session and its exams, without moving stored data."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            _lock_account(cursor, user_id)
            cursor.execute("SELECT * FROM sessions WHERE id = %s FOR UPDATE", (session_id,))
            session = cursor.fetchone()
            if session is None:
                raise ResourceNotFound("Session not found")
            owner = str(session["user_id"]) if session.get("user_id") else None
            if owner is not None and owner != user_id:
                raise SessionOwnershipConflict("Session already belongs to another user")
            cursor.execute(
                """UPDATE sessions SET user_id = %s,
                          claimed_at = COALESCE(claimed_at, CURRENT_TIMESTAMP),
                          last_seen_at = CURRENT_TIMESTAMP
                   WHERE id = %s RETURNING *""",
                (user_id, session_id),
            )
            claimed = cursor.fetchone()
            cursor.execute(
                """UPDATE documents SET user_id = %s
                   WHERE session_id = %s AND user_id IS NULL AND status <> 'deleted'""",
                (user_id, session_id),
            )
            cursor.execute(
                """UPDATE exams SET user_id = %s
                   WHERE session_id = %s AND user_id IS NULL""",
                (user_id, session_id),
            )
            cursor.execute(
                """UPDATE users SET last_login_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s""",
                (user_id,),
            )
        conn.commit()
    assert claimed is not None
    return dict(claimed)


def get_user(user_id: str) -> dict[str, Any] | None:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
            row = cursor.fetchone()
    return dict(row) if row else None


def _lock_account(cursor, user_id: str, *, upstream_deleted: bool = False) -> str:
    cursor.execute("SELECT clerk_user_id FROM users WHERE id = %s", (user_id,))
    account = cursor.fetchone()
    if not account:
        raise AccountErased("Account not found")
    clerk_id = account["clerk_user_id"]
    _lock_clerk_subject(cursor, clerk_id)
    cursor.execute("SELECT 1 FROM users WHERE id = %s", (user_id,))
    if not cursor.fetchone():
        raise AccountErased("Account deleted")
    if not upstream_deleted:
        _reject_erased_account(cursor, clerk_id)
    return clerk_id


def lock_document_hash(cursor, sha256: str) -> None:
    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"document-content:{sha256}",))


def _check_active_account_job(
    cursor, user_id: str, job_type: str, label: str, *, limit: int = 1
) -> None:
    cursor.execute(
        """SELECT COUNT(*) AS active
               FROM jobs j JOIN sessions s ON s.id = j.session_id
               WHERE s.user_id = %s AND j.type = %s
                 AND j.status IN ('queued', 'running', 'retrying')""",
        (user_id, job_type),
    )
    if int(cursor.fetchone()["active"]) >= max(1, int(limit)):
        raise JobLimitExceeded(
            f"At most {max(1, int(limit))} active {label} job(s) are allowed per account"
        )


def _check_generation_quota(cursor, clerk_id: str) -> bool:
    # Serialize the decision with worker refunds as well as with API admissions.
    cursor.execute(
        """SELECT job_id FROM generation_admissions WHERE clerk_user_id = %s
           AND admitted_at >= date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
           ORDER BY job_id FOR UPDATE""",
        (clerk_id,),
    )
    cursor.execute(
        """SELECT
               COUNT(*) FILTER (WHERE admitted_at > NOW() - INTERVAL '1 minute') AS minute,
               COUNT(*) FILTER (WHERE NOT refunded AND admitted_at >=
                   date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') AS day,
               COUNT(*) FILTER (WHERE NOT refunded AND admitted_at >=
                   date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') AS month,
               COUNT(*) FILTER (WHERE paid_refund AND admitted_at >=
                   date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') AS paid_refunds,
               COUNT(*) FILTER (WHERE paid_retry AND (NOT refunded OR paid_refund) AND admitted_at >=
                   date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') AS paid_retries
           FROM generation_admissions WHERE clerk_user_id = %s
             AND admitted_at >= date_trunc('month', NOW() AT TIME ZONE 'UTC')
                                AT TIME ZONE 'UTC' - INTERVAL '1 minute'""",
        (clerk_id,),
    )
    counts = cursor.fetchone()
    if counts["minute"] >= config.PUBLIC_GENERATION_JOBS_PER_MINUTE:
        raise GenerationRateLimitExceeded(60)
    if ((counts["paid_refunds"] or counts["paid_retries"])
            and counts["paid_retries"] >= config.DAILY_PAID_GENERATION_RETRY_LIMIT):
        raise GenerationRetryAllowanceExceeded("Daily allowance for generation retries is exhausted. Resets at midnight UTC.")
    if counts["day"] >= config.PUBLIC_GENERATION_JOBS_PER_DAY:
        raise GenerationQuotaExceeded("Daily generation limit reached (2 jobs). Resets at midnight UTC.")
    if counts["month"] >= config.PUBLIC_GENERATION_JOBS_PER_MONTH:
        raise GenerationQuotaExceeded("Monthly generation limit reached (15 jobs). Resets on the first day at midnight UTC.")
    return counts["paid_refunds"] > counts["paid_retries"]


def _refund_generation(cursor, job_id: str) -> None:
    cursor.execute(
        """UPDATE generation_admissions a
           SET refunded = TRUE, paid_refund = (
               EXISTS (SELECT 1 FROM llm_usage u WHERE u.job_id = a.job_id
                       AND (u.input_tokens > 0 OR u.output_tokens > 0 OR u.estimated_cost_usd > 0))
               OR EXISTS (SELECT 1 FROM llm_request_events e WHERE e.job_id = a.job_id
                          AND e.usage_available AND (e.input_tokens > 0 OR e.output_tokens > 0
                                                     OR e.estimated_cost_usd > 0))
           )
           WHERE a.job_id = %s AND NOT a.refunded""",
        (job_id,),
    )


def _record_ingestion_admission(cursor, clerk_id: str, job_id: str, *, unlimited: bool) -> None:
    if not unlimited:
        cursor.execute(
            """SELECT count(*) AS count FROM ingestion_admissions
               WHERE clerk_user_id = %s
                 AND admitted_at >= date_trunc('day', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'""",
            (clerk_id,),
        )
        if cursor.fetchone()["count"] >= config.DAILY_DOCUMENT_INGESTION_LIMIT:
            raise IngestionQuotaExceeded("Daily document upload allowance is exhausted. Resets at midnight UTC.")
    cursor.execute(
        "INSERT INTO ingestion_admissions (job_id, clerk_user_id) VALUES (%s, %s)",
        (job_id, clerk_id),
    )


def _compatible_document_for_hash(cursor, user_id: str, sha256: str, fingerprint: str):
    cursor.execute(
        """SELECT d.*, j.id AS matching_job_id FROM documents d
           JOIN jobs j ON j.document_id = d.id AND j.type = 'document_ingestion'
           WHERE d.user_id = %s AND d.sha256 = %s
             AND COALESCE(d.stats->>'offline_compatibility_key',
                          d.stats->>'processed_document_key') = %s
             AND ((d.status = 'ready' AND j.id = d.active_index_job_id AND j.status = 'completed')
                  OR (d.status IN ('queued', 'processing')
                      AND j.status IN ('queued', 'running', 'retrying')))
           ORDER BY (d.status = 'ready') DESC, d.created_at DESC, j.created_at DESC LIMIT 1""",
        (user_id, sha256, fingerprint),
    )
    document = cursor.fetchone()
    if document is None:
        return None
    cursor.execute("SELECT * FROM jobs WHERE id = %s", (document.pop("matching_job_id"),))
    return dict(document), dict(cursor.fetchone())


def create_document_with_job(
    *, session_id: str, user_id: str | None = None, filename: str, media_type: str, size_bytes: int,
    sha256: str, source_storage_key: str, document_id: str | None = None,
    unlimited_admission: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    document_id = document_id or str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    fingerprint = processed_document_key(sha256)
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            clerk_id = _lock_account(cursor, user_id) if user_id is not None else None
            lock_document_hash(cursor, sha256)
            if user_id is not None:
                existing = _compatible_document_for_hash(cursor, user_id, sha256, fingerprint)
                if existing is not None:
                    document, job = existing
                    return document, {**job, "_document_reused": True}
                if not unlimited_admission:
                    _check_active_account_job(cursor, user_id, "document_ingestion", "ingestion", limit=config.MAX_ACTIVE_INGESTION_JOBS_PER_ACCOUNT)
                _record_ingestion_admission(cursor, clerk_id, job_id, unlimited=unlimited_admission)
            cursor.execute(
                """INSERT INTO documents (
                       id, session_id, user_id, status, original_filename, media_type,
                       size_bytes, sha256, source_storage_key, stats
                   ) VALUES (%s, %s, %s, 'queued', %s, %s, %s, %s, %s, %s)
                   RETURNING *""",
                (
                    document_id, session_id, user_id, filename, media_type, size_bytes,
                    sha256, source_storage_key, Jsonb({"processed_document_key": fingerprint}),
                ),
            )
            document = cursor.fetchone()
            cursor.execute(
                """INSERT INTO jobs (
                       id, session_id, document_id, type, status, stage,
                       progress, max_attempts
                   ) VALUES (%s, %s, %s, 'document_ingestion', 'queued',
                             'queued', 0, 3)
                   RETURNING *""",
                (job_id, session_id, document_id),
            )
            job = cursor.fetchone()
        conn.commit()
    assert document is not None and job is not None
    return dict(document), dict(job)


def create_document_with_job_idempotent(
    *, session_id: str, user_id: str | None = None, filename: str, media_type: str, size_bytes: int,
    sha256: str, source_storage_key: str, document_id: str,
    idempotency_key: str, request_hash: str,
    unlimited_admission: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    endpoint = "create_document"
    job_id = str(uuid.uuid4())
    fingerprint = processed_document_key(sha256)
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=config.IDEMPOTENCY_TTL_SECONDS
    )
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            clerk_id = _lock_account(cursor, user_id) if user_id is not None else None
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))",
                (f"{session_id}:{endpoint}:{idempotency_key}",),
            )
            cursor.execute(
                """DELETE FROM idempotency_records
                   WHERE session_id = %s AND endpoint = %s
                     AND idempotency_key = %s
                     AND expires_at <= CURRENT_TIMESTAMP""",
                (session_id, endpoint, idempotency_key),
            )
            cursor.execute(
                """SELECT i.request_hash, i.session_id AS idempotency_session_id,
                          d.*, j.id AS existing_job_id
                   FROM idempotency_records i
                   JOIN documents d ON d.id = i.document_id
                   JOIN jobs j ON j.id = i.job_id
                   JOIN sessions s ON s.id = i.session_id
                   WHERE ((%s::uuid IS NULL AND i.session_id = %s)
                          OR (s.user_id = %s AND d.user_id = %s))
                     AND i.endpoint = %s
                     AND i.idempotency_key = %s
                     AND i.expires_at > CURRENT_TIMESTAMP
                   ORDER BY i.expires_at DESC""",
                (user_id, session_id, user_id, user_id, endpoint, idempotency_key),
            )
            records = cursor.fetchall()
            for existing in records:
                if existing["status"] == "deleted":
                    raise IdempotencyConflict("The original upload is no longer available")
                if existing["request_hash"] != request_hash:
                    raise IdempotencyConflict(
                        "The idempotency key was already used with different upload data"
                    )
            for existing in records:
                stats = existing["stats"]
                previous_fingerprint = stats.get("offline_compatibility_key") or stats.get("processed_document_key")
                if user_id is None or previous_fingerprint == fingerprint:
                    cursor.execute("SELECT * FROM jobs WHERE id = %s", (existing["existing_job_id"],))
                    job = cursor.fetchone()
                    assert job is not None
                    return dict(existing), dict(job), True
            if records:
                cursor.execute(
                    """DELETE FROM idempotency_records
                       WHERE session_id = ANY(%s) AND endpoint = %s AND idempotency_key = %s""",
                    ([record["idempotency_session_id"] for record in records], endpoint, idempotency_key),
                )

            lock_document_hash(cursor, sha256)
            if user_id is not None:
                compatible = _compatible_document_for_hash(cursor, user_id, sha256, fingerprint)
                if compatible is not None:
                    document, job = compatible
                    cursor.execute(
                        """INSERT INTO idempotency_records (
                               session_id, endpoint, idempotency_key, request_hash,
                               job_id, document_id, expires_at
                           ) VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                        (session_id, endpoint, idempotency_key, request_hash, job["id"],
                         document["id"], expires_at),
                    )
                    conn.commit()
                    return document, job, True
                if not unlimited_admission:
                    _check_active_account_job(cursor, user_id, "document_ingestion", "ingestion", limit=config.MAX_ACTIVE_INGESTION_JOBS_PER_ACCOUNT)
                _record_ingestion_admission(cursor, clerk_id, job_id, unlimited=unlimited_admission)
            cursor.execute(
                """INSERT INTO documents (
                       id, session_id, user_id, status, original_filename, media_type,
                       size_bytes, sha256, source_storage_key, stats
                   ) VALUES (%s, %s, %s, 'queued', %s, %s, %s, %s, %s, %s)
                   RETURNING *""",
                (
                    document_id, session_id, user_id, filename, media_type, size_bytes,
                    sha256, source_storage_key, Jsonb({"processed_document_key": fingerprint}),
                ),
            )
            document = cursor.fetchone()
            cursor.execute(
                """INSERT INTO jobs (
                       id, session_id, document_id, type, status, stage,
                       progress, max_attempts
                   ) VALUES (%s, %s, %s, 'document_ingestion', 'queued',
                             'queued', 0, 3)
                   RETURNING *""",
                (job_id, session_id, document_id),
            )
            job = cursor.fetchone()
            cursor.execute(
                """INSERT INTO idempotency_records (
                       session_id, endpoint, idempotency_key, request_hash,
                       job_id, document_id, expires_at
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    session_id, endpoint, idempotency_key, request_hash,
                    job_id, document_id, expires_at,
                ),
            )
        conn.commit()
    assert document is not None and job is not None
    return dict(document), dict(job), False


def list_documents_for_session(
    session_id: str, user_id: str | None = None
) -> list[dict[str, Any]]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            if user_id is None:
                cursor.execute(
                    """SELECT id AS document_id, status,
                              original_filename AS filename, size_bytes, stats,
                              error_code, error_message, created_at, updated_at
                       FROM documents
                       WHERE session_id = %s AND user_id IS NULL AND status <> 'deleted'
                       ORDER BY created_at DESC""",
                    (session_id,),
                )
                return [dict(row) for row in cursor.fetchall()]
            cursor.execute(
                """SELECT id AS document_id, status, original_filename AS filename,
                          size_bytes, stats, error_code, error_message, created_at,
                          updated_at
                   FROM documents d
                   WHERE d.status <> 'deleted' AND (
                       (d.user_id IS NULL AND d.session_id = %s) OR d.user_id = %s
                   ) ORDER BY d.created_at DESC""",
                (session_id, user_id),
            )
            return [dict(row) for row in cursor.fetchall()]


def get_document_for_session(
    document_id: str, session_id: str, user_id: str | None = None
) -> dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            if user_id is None:
                cursor.execute(
                    """SELECT * FROM documents
                       WHERE id = %s AND session_id = %s AND user_id IS NULL AND status <> 'deleted'""",
                    (document_id, session_id),
                )
                row = cursor.fetchone()
                if row is None:
                    raise ResourceNotFound("Document not found")
                return dict(row)
            cursor.execute(
                """SELECT d.* FROM documents d
                   WHERE d.id = %s AND d.status <> 'deleted' AND (
                       (d.user_id IS NULL AND d.session_id = %s) OR d.user_id = %s
                   )""",
                (document_id, session_id, user_id),
            )
            row = cursor.fetchone()
    if row is None:
        raise ResourceNotFound("Document not found")
    return dict(row)


def get_document(document_id: str) -> dict[str, Any] | None:
    """Worker-only lookup by id; API routes must use get_document_for_session."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SELECT * FROM documents WHERE id = %s", (document_id,))
            row = cursor.fetchone()
    return dict(row) if row else None


def create_generation_job(
    *, session_id: str, document_id: str, request_data: dict[str, Any],
    user_id: str | None = None,
    idempotency_key: str | None = None, request_hash: str | None = None,
    benchmark: bool = False,
    public: bool = False,
    unlimited_admission: bool = False,
) -> dict[str, Any]:
    job_id = str(uuid.uuid4())
    exam_id = f"exam_{uuid.uuid4().hex[:12]}"
    durable_request = {**request_data, "exam_id": exam_id}
    now = datetime.now(timezone.utc)
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            clerk_id = None
            account_user_id = user_id
            if public:
                if not user_id or benchmark:
                    raise InvalidState("Public generation requires an authenticated account")
                clerk_id = _lock_account(cursor, user_id)
                if idempotency_key:
                    cursor.execute(
                        """SELECT a.request_hash, a.job_id, j.status, e.id AS exam_id
                           FROM generation_admissions a
                           LEFT JOIN jobs j ON j.id = a.job_id
                           LEFT JOIN exams e ON e.job_id = j.id
                           WHERE a.clerk_user_id = %s AND a.idempotency_key = %s""",
                        (clerk_id, idempotency_key),
                    )
                    existing = cursor.fetchone()
                    if existing is not None:
                        if existing["request_hash"] != request_hash:
                            raise IdempotencyConflict(
                                "The idempotency key was already used with different generation data"
                            )
                        if existing["status"] is None:
                            raise IdempotencyConflict("Original generation job is no longer available")
                        return {**existing, "id": existing["job_id"], "_idempotency_reused": True}
            else:
                cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (session_id,))
                if account_user_id is None:
                    cursor.execute("SELECT user_id FROM sessions WHERE id = %s", (session_id,))
                    session = cursor.fetchone()
                    if session and session["user_id"]:
                        account_user_id = str(session["user_id"])
                if account_user_id:
                    _lock_account(cursor, account_user_id)
            if idempotency_key and not public:
                cursor.execute(
                    """DELETE FROM idempotency_records
                       WHERE session_id = %s AND endpoint = 'create_exam_job'
                         AND idempotency_key = %s
                         AND expires_at <= CURRENT_TIMESTAMP""",
                    (session_id, idempotency_key),
                )
                cursor.execute(
                    """SELECT i.request_hash, j.*, e.id AS exam_id
                       FROM idempotency_records i
                       JOIN jobs j ON j.id = i.job_id
                       JOIN exams e ON e.job_id = j.id
                       WHERE i.session_id = %s AND i.endpoint = 'create_exam_job'
                         AND i.idempotency_key = %s
                         AND i.expires_at > CURRENT_TIMESTAMP""",
                    (session_id, idempotency_key),
                )
                existing = cursor.fetchone()
                if existing is not None:
                    if existing["request_hash"] != request_hash:
                        raise IdempotencyConflict(
                            "The idempotency key was already used with different generation data"
                        )
                    result = dict(existing)
                    result["_idempotency_reused"] = True
                    return result
            cursor.execute(
                """SELECT status FROM documents
                   WHERE id = %s AND status <> 'deleted'
                     AND (user_id = %s OR (user_id IS NULL AND session_id = %s))
                   FOR UPDATE""",
                (document_id, user_id, session_id),
            )
            document = cursor.fetchone()
            if document is None:
                raise ResourceNotFound("Document not found")
            if document["status"] != "ready":
                raise InvalidState("Document is not ready for exam generation")

            if account_user_id and not unlimited_admission:
                _check_active_account_job(
                    cursor, account_user_id, "exam_generation", "generation",
                    limit=config.MAX_ACTIVE_GENERATION_JOBS_PER_ACCOUNT,
                )
            if public:
                paid_retry = False if unlimited_admission else _check_generation_quota(cursor, clerk_id)
            else:
                cursor.execute(
                    """SELECT COUNT(*) AS count FROM jobs
                       WHERE session_id = %s AND type = 'exam_generation'
                         AND status IN ('queued', 'running', 'retrying')""",
                    (session_id,),
                )
                if int(cursor.fetchone()["count"]) >= config.MAX_ACTIVE_GENERATION_JOBS_PER_SESSION:
                    raise JobLimitExceeded("Too many active generation jobs")

                cursor.execute(
                    """SELECT created_at FROM jobs
                       WHERE session_id = %s AND type = 'exam_generation'
                         AND created_at > CURRENT_TIMESTAMP - INTERVAL '1 minute'
                       ORDER BY created_at ASC""",
                    (session_id,),
                )
                recent = cursor.fetchall()
                if not benchmark and len(recent) >= config.GENERATION_REQUESTS_PER_MINUTE:
                    oldest = recent[0]["created_at"]
                    retry_after = int(max(1, 60 - (now - oldest).total_seconds()))
                    raise GenerationRateLimitExceeded(retry_after)

            cursor.execute(
                """INSERT INTO jobs (
                       id, session_id, document_id, type, status, stage,
                       progress, request_data, max_attempts
                   ) VALUES (%s, %s, %s, 'exam_generation', 'queued',
                             'queued', 0, %s, 2)
                   RETURNING *""",
                (job_id, session_id, document_id, _jsonb(durable_request)),
            )
            job = cursor.fetchone()
            cursor.execute(
                """INSERT INTO exams (
                       id, session_id, user_id, document_id, job_id, status,
                       stage, metadata, exams, warnings, evaluation
                   ) SELECT %s, %s, s.user_id, %s, %s, 'queued', 'queued',
                            %s, '[]'::jsonb, '[]'::jsonb, '{}'::jsonb
                     FROM sessions s WHERE s.id = %s""",
                (
                    exam_id, session_id, document_id, job_id,
                    _jsonb(dict(request_data.get("metadata") or {})), session_id,
                ),
            )
            cursor.execute(
                """INSERT INTO exam_audit_events (exam_id, stage, event_type, payload)
                   VALUES (%s, 'queued', 'exam_created', %s)""",
                (
                    exam_id,
                    _jsonb({
                        "job_id": job_id,
                        "document_id": document_id,
                        "request": request_data,
                    }),
                ),
            )
            if public:
                cursor.execute(
                    """INSERT INTO generation_admissions
                           (job_id, clerk_user_id, idempotency_key, request_hash, paid_retry)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (job_id, clerk_id, idempotency_key, request_hash, paid_retry),
                )
            elif idempotency_key:
                expires_at = datetime.now(timezone.utc) + timedelta(
                    seconds=config.IDEMPOTENCY_TTL_SECONDS
                )
                cursor.execute(
                    """INSERT INTO idempotency_records (
                           session_id, endpoint, idempotency_key, request_hash,
                           job_id, document_id, expires_at
                       ) VALUES (%s, 'create_exam_job', %s, %s, %s, %s, %s)""",
                    (
                        session_id, idempotency_key, request_hash, job_id,
                        document_id, expires_at,
                    ),
                )
        conn.commit()
    assert job is not None
    result = dict(job)
    result["exam_id"] = exam_id
    result["_idempotency_reused"] = False
    return result


def create_generation_replay_job(*, source_job_id: str, user_id: str) -> dict[str, Any]:
    """Create one new job that may restore a failed job through generation only.

    The source job is never claimed, updated, or copied into the new job's audit
    stream until the new worker has its own claim fence.  The worker validates
    and writes the actual replay checkpoint after claiming the target job.
    """
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT j.id, j.session_id, j.document_id, j.status, j.type, j.request_data
                     FROM jobs j JOIN exams e ON e.job_id = j.id
                     JOIN sessions s ON s.id = j.session_id
                    WHERE j.id = %s AND e.user_id = %s AND s.user_id = %s
                    FOR SHARE OF j""",
                (source_job_id, user_id, user_id),
            )
            source = cursor.fetchone()
    if source is None:
        raise ResourceNotFound("Replay source job not found")
    if source["type"] != "exam_generation" or source["status"] != "failed":
        raise InvalidState("Replay source must be a failed exam-generation job")
    request_data = dict(source.get("request_data") or {})
    if not request_data.get("tasks") or not request_data.get("child_ids"):
        raise InvalidState("Replay source does not contain a complete generation request")
    metadata = dict(request_data.get("metadata") or {})
    metadata["checkpoint_replay_source_job_id"] = str(source_job_id)
    request_data.update({
        "metadata": metadata,
        "replay_source_job_id": str(source_job_id),
        "replay_mode": "validation_continuation",
    })
    return create_generation_job(
        session_id=str(source["session_id"]),
        document_id=str(source["document_id"]),
        user_id=user_id,
        request_data=request_data,
    )


def load_generation_replay_checkpoint(
    *, source_job_id: str, target_job_id: str,
    target_immutable_request: dict[str, Any],
    target_request_fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load only the source state available immediately after generation.

    Source validation, repair, duplicate, and assembly events are deliberately
    excluded.  The returned state carries the target job identity, so it can be
    persisted under the target claim fence and resumed after a worker restart.
    """
    state: dict[str, Any] = {}
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT j.id, j.status, j.request_fingerprint, j.checkpoint_revision
                     FROM jobs j
                     JOIN exams source_exam ON source_exam.job_id = j.id
                     JOIN exams target_exam ON target_exam.job_id = %s
                    WHERE j.id = %s AND j.type = 'exam_generation'
                      AND source_exam.user_id = target_exam.user_id
                    FOR SHARE OF j""",
                (target_job_id, source_job_id),
            )
            source = cursor.fetchone()
            if source is None or source["status"] != "failed":
                raise InvalidState("Replay source is not a failed exam-generation job")
            cursor.execute(
                """SELECT e.payload, e.checkpoint_revision, e.event_type
                     FROM exam_audit_events e
                     JOIN exams x ON x.id = e.exam_id
                    WHERE x.job_id = %s AND e.job_id = %s
                      AND e.checkpoint_revision IS NOT NULL
                      AND e.checkpoint_revision <= 5
                      AND e.event_type IN (
                          'retrieval_completed', 'assessment_catalog_compiled',
                          'plan_completed', 'plan_repaired',
                          'difficulty_adjustment_completed', 'generation_checkpoint',
                          'questions_generated'
                      )
                    ORDER BY e.checkpoint_revision, e.id""",
                (source_job_id, source_job_id),
            )
            events = cursor.fetchall()
    last_revision = 0
    for event in events:
        revision = int(event.get("checkpoint_revision") or 0)
        if revision <= last_revision:
            continue
        payload = dict(event.get("payload") or {})
        output = payload.get("node_output") or payload.get("checkpoint_state")
        if isinstance(output, dict):
            state.update(output)
            last_revision = revision
    if not state.get("generated_exams") or not state.get("plans"):
        raise InvalidState("Replay source has no complete generated-question checkpoint")
    source_request = dict(state.get("immutable_request") or {})
    comparable = dict(source_request)
    comparable["job_id"] = str(target_job_id)
    if comparable != target_immutable_request:
        raise InvalidState("Replay source immutable request is incompatible with target job")
    state.update({
        "job_id": str(target_job_id),
        "immutable_request": target_immutable_request,
        "request_fingerprint": target_request_fingerprint,
        "checkpoint_revision": 0,
        "validation_reports": [],
        "validated_models": [],
        "validation_ledger": {},
        "validation_call_logs": [],
        "repair_call_logs": [],
        "repair_manifest": [],
        "repair_candidates": [],
        "repair_retry_seeds": {},
        "repair_replacement_memory": {},
        "pending_revalidation_ids": {},
        "duplicate_reports": [],
        "duplicate_fact_cache": {},
        "duplicate_repair_history": [],
        "duplicate_replacement_failures": {},
        "unresolved_duplicate_conflicts": [],
        "error": None,
    })
    provenance = {
        "source_job_id": str(source_job_id),
        "source_checkpoint_revision": last_revision,
        "source_job_checkpoint_revision": int(source["checkpoint_revision"] or 0),
        "replay_mode": "validation_continuation",
    }
    return state, provenance


def get_job_for_session(
    job_id: str, session_id: str, user_id: str | None = None
) -> dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            if user_id is None:
                cursor.execute(
                    "SELECT * FROM jobs WHERE id = %s AND session_id = %s",
                    (job_id, session_id),
                )
                row = cursor.fetchone()
                if row is None:
                    raise ResourceNotFound("Job not found")
                return dict(row)
            cursor.execute(
                """SELECT j.* FROM jobs j
                   WHERE j.id = %s AND (
                       j.session_id = %s OR EXISTS (
                           SELECT 1 FROM sessions s
                           WHERE s.id = j.session_id AND s.user_id = %s
                       )
                   )""",
                (job_id, session_id, user_id),
            )
            row = cursor.fetchone()
    if row is None:
        raise ResourceNotFound("Job not found")
    return dict(row)


def get_job(job_id: str) -> dict[str, Any] | None:
    """Worker-only lookup by id; API routes must use get_job_for_session."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SELECT * FROM jobs WHERE id = %s", (job_id,))
            row = cursor.fetchone()
    return dict(row) if row else None


def cancel_job(job_id: str) -> dict[str, Any]:
    """Atomically cancel an active job and return its final database state."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SELECT * FROM jobs WHERE id = %s FOR UPDATE", (job_id,))
            job = cursor.fetchone()
            if job is None:
                raise ResourceNotFound("Job not found")
            if job["status"] in {"queued", "running", "retrying"}:
                cursor.execute(
                    """UPDATE jobs
                       SET status = 'cancelled', stage = 'cancelled',
                           error_code = 'USER_CANCELLED',
                           error_message = 'Cancelled by user',
                           worker_id = NULL, heartbeat_at = NULL,
                           finished_at = CURRENT_TIMESTAMP,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE id = %s
                       RETURNING *""",
                    (job_id,),
                )
                job = cursor.fetchone()
                if job and job["type"] == "exam_generation":
                    cursor.execute(
                        """UPDATE exams SET status = 'cancelled', stage = 'cancelled',
                                  updated_at = CURRENT_TIMESTAMP
                           WHERE job_id = %s""",
                        (job_id,),
                    )
                    cursor.execute(
                        """INSERT INTO exam_audit_events (
                               exam_id, stage, event_type, payload
                           ) SELECT id, 'cancelled', 'job_cancelled', %s
                               FROM exams WHERE job_id = %s""",
                            (_jsonb({"reason": "Cancelled by user"}), job_id),
                    )
                if job and job["type"] == "document_ingestion":
                    cursor.execute(
                        """UPDATE documents
                           SET status = 'cancelled', active_index_job_id = NULL,
                               error_code = 'USER_CANCELLED',
                               error_message = 'Processing cancelled by user',
                               updated_at = CURRENT_TIMESTAMP
                           WHERE id = %s
                             AND status IN ('uploading', 'queued', 'processing')""",
                        (job["document_id"],),
                    )
        conn.commit()
    return dict(job)


def job_is_cancelled(job_id: str, *, claim_generation: int | None = None) -> bool:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT status, claim_generation FROM jobs WHERE id = %s", (job_id,)
            )
            row = cursor.fetchone()
    return (
        row is None
        or row[0] == "cancelled"
        or (claim_generation is not None and (
            row[0] != "running" or int(row[1]) != int(claim_generation)
        ))
    )


def mark_job_dispatched(job_id: str) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs
                   SET stage = CASE WHEN status = 'queued' THEN 'dispatched' ELSE stage END,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status IN ('queued', 'retrying')""",
                (job_id,),
            )
        conn.commit()


def undispatched_jobs() -> list[dict[str, Any]]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT id, type FROM jobs
                   WHERE (status = 'queued' AND stage = 'queued'
                          AND created_at < CURRENT_TIMESTAMP - INTERVAL '15 seconds')
                      OR (status IN ('queued', 'retrying')
                          AND updated_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 second'))
                   ORDER BY created_at
                   LIMIT 100""",
                (config.CELERY_VISIBILITY_TIMEOUT_SECONDS,),
            )
            return [dict(row) for row in cursor.fetchall()]


def claim_job(job_id: str, worker_id: str) -> dict[str, Any] | None:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """UPDATE jobs
                   SET status = 'running', stage = 'starting', progress = 1,
                       worker_id = %s, attempt_count = attempt_count + 1,
                       claim_generation = claim_generation + 1,
                       started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                       heartbeat_at = CURRENT_TIMESTAMP,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status IN ('queued', 'retrying')
                   RETURNING *""",
                (worker_id, job_id),
            )
            row = cursor.fetchone()
            if row:
                if row["type"] == "exam_generation":
                    cursor.execute(
                        """UPDATE exams SET status = 'running', stage = 'starting',
                                  updated_at = CURRENT_TIMESTAMP
                           WHERE job_id = %s""",
                        (job_id,),
                    )
                elif row["type"] == "document_ingestion":
                    cursor.execute(
                        """UPDATE documents SET status = 'processing',
                                  active_index_job_id = %s,
                                  updated_at = CURRENT_TIMESTAMP
                           WHERE id = %s""",
                        (job_id, row["document_id"]),
                    )
        conn.commit()
    return dict(row) if row else None


def update_job_progress(
    job_id: str, stage: str, progress: int, *, claim_generation: int
) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """SELECT stage, (request_data->>'exam_id') AS exam_id, progress
                     FROM jobs WHERE id = %s AND status = 'running'
                      AND claim_generation = %s FOR UPDATE""",
                (job_id, claim_generation),
            )
            current = cursor.fetchone()
            if current is None:
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
            persisted_progress = max(
                int(current[2] or 0) if current else 0,
                max(0, min(100, progress)),
            )
            cursor.execute(
                """UPDATE jobs SET stage = %s, progress = %s,
                          heartbeat_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status = 'running' AND claim_generation = %s""",
                (stage, persisted_progress, job_id, claim_generation),
            )
            cursor.execute(
                """UPDATE exams SET status = 'running', stage = %s,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE job_id = %s AND status IN ('queued', 'running', 'retrying')""",
                (stage, job_id),
            )
            previous_stage = current[0] if current else None
            exam_id = current[1] if current else None
            if exam_id and previous_stage != stage:
                cursor.execute(
                    """INSERT INTO exam_audit_events (exam_id, stage, event_type, payload)
                       VALUES (%s, %s, 'pipeline_stage', %s)""",
                    (exam_id, stage, _jsonb({"progress": persisted_progress})),
                )
        conn.commit()


def list_job_pipeline_events(job_id: str) -> list[dict[str, Any]]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT e.stage, e.event_type, e.payload, e.created_at
                     FROM exam_audit_events e
                     JOIN exams x ON x.id = e.exam_id
                    WHERE x.job_id = %s
                      AND (e.job_id = x.job_id OR e.job_id IS NULL)
                      AND e.event_type IN ('pipeline_stage', 'model_recovery_progress')
                    ORDER BY e.created_at, e.id""",
                (job_id,),
            )
            return [dict(row) for row in cursor.fetchall()]


def load_generation_checkpoint(
    job_id: str, *, claim_generation: int, request_fingerprint: str
) -> dict[str, Any]:
    """Rebuild one job's latest durable graph state from its own audit events."""
    state: dict[str, Any] = {}
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT checkpoint_revision, request_fingerprint
                     FROM jobs WHERE id = %s AND status = 'running'
                      AND claim_generation = %s FOR SHARE""",
                (job_id, claim_generation),
            )
            owner = cursor.fetchone()
            if owner is None:
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
            if owner.get("request_fingerprint") not in {None, request_fingerprint}:
                raise InvalidState(
                    f"Checkpoint request fingerprint does not match job {job_id}"
                )
            cursor.execute(
                """SELECT e.payload, e.checkpoint_revision
                     FROM exam_audit_events e
                     JOIN exams x ON x.id = e.exam_id
                    WHERE x.job_id = %s
                      AND e.job_id = %s
                      AND e.request_fingerprint = %s
                      AND e.checkpoint_revision IS NOT NULL
                      AND e.event_type IN (
                          'retrieval_completed', 'assessment_catalog_compiled',
                          'plan_completed', 'plan_repaired',
                          'difficulty_adjustment_completed', 'generation_checkpoint',
                          'questions_generated', 'validation_completed', 'repair_completed',
                          'duplicate_scan_completed', 'duplicate_replacement_completed'
                      )
                    ORDER BY e.checkpoint_revision, e.id""",
                (job_id, job_id, request_fingerprint),
            )
            last_revision = 0
            for row in cursor.fetchall():
                revision = int(row.get("checkpoint_revision") or 0)
                if revision <= last_revision:
                    continue
                last_revision = revision
                payload = dict(row.get("payload") or {})
                output = payload.get("node_output") or payload.get("checkpoint_state")
                if isinstance(output, dict):
                    state.update(output)
    if state:
        state["checkpoint_revision"] = last_revision
    return state


def heartbeat_job(job_id: str, *, claim_generation: int) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs SET heartbeat_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status = 'running' AND claim_generation = %s""",
                (job_id, claim_generation),
            )
            if cursor.rowcount != 1:
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
        conn.commit()


def recover_stale_jobs(stale_after_seconds: int) -> list[dict[str, Any]]:
    """Move abandoned jobs to retrying/failed and return jobs to requeue."""
    requeue: list[dict[str, Any]] = []
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT id, type, attempt_count, max_attempts FROM jobs
                   WHERE status = 'running'
                     AND heartbeat_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 second')
                   FOR UPDATE SKIP LOCKED""",
                (stale_after_seconds,),
            )
            stale = cursor.fetchall()
            for row in stale:
                if int(row["attempt_count"]) < int(row["max_attempts"]):
                    cursor.execute(
                        """UPDATE jobs SET status = 'retrying', stage = 'retrying',
                                  worker_id = NULL, error_code = 'WORKER_LOST',
                                  error_message = 'Worker heartbeat expired',
                                  updated_at = CURRENT_TIMESTAMP
                           WHERE id = %s""",
                        (row["id"],),
                    )
                    if row["type"] == "exam_generation":
                        cursor.execute(
                            """UPDATE exams SET status = 'retrying', stage = 'retrying',
                                      updated_at = CURRENT_TIMESTAMP WHERE job_id = %s""",
                            (row["id"],),
                        )
                        cursor.execute(
                            """INSERT INTO exam_audit_events (
                                   exam_id, stage, event_type, payload
                               ) SELECT id, 'retrying', 'worker_lost', %s
                                   FROM exams WHERE job_id = %s""",
                            (_jsonb({"reason": "Worker heartbeat expired"}), row["id"]),
                        )
                    requeue.append(dict(row))
                else:
                    cursor.execute(
                        """UPDATE jobs SET status = 'failed', stage = 'failed',
                                  error_code = 'WORKER_LOST',
                                  error_message = 'Worker heartbeat expired',
                                  finished_at = CURRENT_TIMESTAMP,
                                  updated_at = CURRENT_TIMESTAMP
                           WHERE id = %s""",
                        (row["id"],),
                    )
                    _refund_generation(cursor, row["id"])
                    if row["type"] == "document_ingestion":
                        cursor.execute(
                            """UPDATE documents d SET status = 'failed',
                                      error_code = 'WORKER_LOST',
                                      error_message = 'Worker heartbeat expired',
                                      updated_at = CURRENT_TIMESTAMP
                               FROM jobs j
                               WHERE j.id = %s AND d.id = j.document_id""",
                            (row["id"],),
                        )
                    elif row["type"] == "exam_generation":
                        cursor.execute(
                            """UPDATE exams SET status = 'failed', stage = 'failed',
                                      updated_at = CURRENT_TIMESTAMP WHERE job_id = %s""",
                            (row["id"],),
                        )
                        cursor.execute(
                            """INSERT INTO exam_audit_events (
                                   exam_id, stage, event_type, payload
                               ) SELECT id, 'failed', 'worker_lost', %s
                                   FROM exams WHERE job_id = %s""",
                            (_jsonb({"reason": "Worker heartbeat expired"}), row["id"]),
                        )
        conn.commit()
    return requeue


def retry_job(
    job_id: str, error_code: str, error_message: str, *, claim_generation: int
) -> None:
    safe_message = redact_paths(str(error_message))[:1000]
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs SET status = 'retrying', stage = 'retrying',
                          error_code = %s, error_message = %s,
                          heartbeat_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status = 'running' AND claim_generation = %s
                   RETURNING id""",
                (error_code, safe_message, job_id, claim_generation),
            )
            if cursor.fetchone() is None:
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
            cursor.execute(
                """UPDATE exams SET status = 'retrying', stage = 'retrying',
                          updated_at = CURRENT_TIMESTAMP WHERE job_id = %s""",
                (job_id,),
            )
            cursor.execute(
                """INSERT INTO exam_audit_events (exam_id, stage, event_type, payload)
                   SELECT id, 'retrying', 'job_retrying', %s
                     FROM exams WHERE job_id = %s""",
                (
                    _jsonb({
                        "error_code": error_code,
                        "error_message": safe_message,
                    }),
                    job_id,
                ),
            )
        conn.commit()


def complete_ingestion_job(
    job_id: str, *, claim_generation: int,
    structure_storage_key: str, stats: dict[str, Any]
) -> bool:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs SET status = 'completed', stage = 'completed',
                          progress = 100, result_data = %s,
                          error_code = NULL, error_message = NULL,
                          finished_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status = 'running' AND claim_generation = %s
                   RETURNING document_id""",
                (_jsonb({"document_id": stats.get("document_id")}), job_id, claim_generation),
            )
            if cursor.fetchone() is None:
                conn.commit()
                return False
            cursor.execute(
                """UPDATE documents d
                   SET status = 'ready', structure_storage_key = %s,
                       active_index_job_id = %s, stats = %s,
                       error_code = NULL, error_message = NULL,
                       updated_at = CURRENT_TIMESTAMP
                   FROM jobs j
                   WHERE j.id = %s AND j.claim_generation = %s
                     AND d.id = j.document_id
                     AND d.active_index_job_id = j.id""",
                (structure_storage_key, job_id, _jsonb(stats), job_id, claim_generation),
            )
            if cursor.rowcount != 1:
                raise StaleJobExecution(
                    f"Ingestion job {job_id} is no longer authorized to publish this document"
                )
        conn.commit()
    return True


def complete_generation_job(
    job_id: str, *, exam_id: str, document_id: str, session_id: str,
    claim_generation: int,
    status: str, exams: list[dict[str, Any]], warnings: list[Any],
    metadata: dict[str, Any], evaluation: dict[str, Any],
) -> bool:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs SET status = 'completed', stage = 'completed',
                          progress = 100, result_data = %s,
                          error_code = NULL, error_message = NULL,
                          finished_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND status = 'running' AND claim_generation = %s
                   RETURNING id""",
                (_jsonb({"exam_id": exam_id, "status": status, "warnings": warnings}), job_id, claim_generation),
            )
            if cursor.fetchone() is None:
                conn.commit()
                return False
            cursor.execute(
                """UPDATE exams SET status = %s, stage = 'completed',
                          metadata = %s, exams = %s, warnings = %s, evaluation = %s,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND job_id = %s""",
                (
                    status, _jsonb(metadata), _jsonb(exams), _jsonb(warnings),
                    _jsonb(evaluation), exam_id, job_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ResourceNotFound("Pre-created exam record is missing")
            cursor.execute(
                """INSERT INTO exam_audit_events (exam_id, stage, event_type, payload)
                   VALUES (%s, 'finalization', 'exam_saved', %s)""",
                (
                    exam_id,
                    _jsonb({
                        "status": status,
                        "metadata": metadata,
                        "warnings": warnings,
                        "exams": exams,
                        "evaluation": evaluation,
                    }),
                ),
            )
        conn.commit()
    return True


def fail_job(
    job_id: str, error_code: str, error_message: str,
    *, claim_generation: int | None = None,
) -> None:
    safe_message = redact_paths(str(error_message))[:1000]
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs SET status = 'failed', stage = 'failed',
                          error_code = %s, error_message = %s,
                          finished_at = CURRENT_TIMESTAMP,
                          updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s
                     AND (
                       (%s::bigint IS NULL AND status = 'queued')
                       OR (%s::bigint IS NOT NULL AND status = 'running' AND claim_generation = %s)
                     )
                   RETURNING type, document_id""",
                (
                    error_code, safe_message, job_id, claim_generation,
                    claim_generation, claim_generation,
                ),
            )
            failed = cursor.fetchone()
            if failed is None and claim_generation is not None:
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
            if failed and error_code in {
                "QUEUE_UNAVAILABLE", "CHECKPOINT_INCOMPATIBLE", "EXAM_NOT_FOUND",
                "DOCUMENT_NOT_FOUND", "PROVIDER_UNAVAILABLE", "TIMEOUT",
            }:
                _refund_generation(cursor, job_id)
            if failed and failed[0] == "document_ingestion":
                cursor.execute(
                    """UPDATE documents SET status = 'failed', error_code = %s,
                              error_message = %s, updated_at = CURRENT_TIMESTAMP
                       WHERE id = %s""",
                    (error_code, safe_message, failed[1]),
                )
            elif failed and failed[0] == "exam_generation":
                cursor.execute(
                    """UPDATE exams SET status = 'failed', stage = 'failed',
                              updated_at = CURRENT_TIMESTAMP WHERE job_id = %s""",
                    (job_id,),
                )
                cursor.execute(
                    """INSERT INTO exam_audit_events (exam_id, stage, event_type, payload)
                       SELECT id, 'failed', 'job_failed', %s
                         FROM exams WHERE job_id = %s""",
                    (
                        _jsonb({"error_code": error_code, "error_message": safe_message}),
                        job_id,
                    ),
                )
        conn.commit()


def get_exam_id_for_job(job_id: str) -> str | None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM exams WHERE job_id = %s", (job_id,))
            row = cursor.fetchone()
    return str(row[0]) if row else None


def record_exam_diagnostic_event(
    exam_id: str, *, job_id: str | None, stage: str, component: str,
    error_type: str, message: str, continued: bool = True,
    traceback_text: str = "",
) -> None:
    """Persist a nonfatal internal diagnostic without consuming checkpoint state."""
    import re

    def clean(value: Any, limit: int) -> str:
        text = str(value or "")
        text = re.sub(
            r"(?i)(authorization|api[_-]?key|password|secret|token|cookie)"
            r"(\s*[=:]\s*)(?:bearer\s+)?([^\s,;]+)",
            r"\1\2[REDACTED]", text,
        )
        return text[:limit]

    payload = {
        "component": clean(component, 120),
        "error_type": clean(error_type, 120),
        "message": clean(message, 2000),
        "traceback": clean(traceback_text, 4000),
        "continued": bool(continued),
    }
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO exam_audit_events (
                       exam_id, job_id, stage, event_type, payload
                   ) VALUES (%s, %s, %s, 'internal_diagnostic', %s)""",
                (exam_id, job_id, stage, _jsonb(payload)),
            )
        conn.commit()


def append_exam_audit_event(
    exam_id: str, *, job_id: str, claim_generation: int,
    checkpoint_revision: int, request_fingerprint: str,
    stage: str, event_type: str, payload: dict[str, Any]
) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE jobs
                      SET checkpoint_revision = %s,
                          request_fingerprint = COALESCE(request_fingerprint, %s),
                          updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s AND status = 'running'
                      AND claim_generation = %s
                      AND checkpoint_revision = %s - 1
                      AND (request_fingerprint IS NULL OR request_fingerprint = %s)
                      AND EXISTS (SELECT 1 FROM exams WHERE id = %s AND job_id = jobs.id)
                    RETURNING id""",
                (
                    checkpoint_revision, request_fingerprint, job_id,
                    claim_generation, checkpoint_revision, request_fingerprint, exam_id,
                ),
            )
            if cursor.fetchone() is None:
                cursor.execute(
                    "SELECT claim_generation, checkpoint_revision, request_fingerprint FROM jobs WHERE id = %s",
                    (job_id,),
                )
                current = cursor.fetchone()
                if current and int(current[0]) == int(claim_generation):
                    if current[2] not in {None, request_fingerprint}:
                        raise InvalidState(
                            f"Checkpoint request fingerprint does not match job {job_id}"
                        )
                    raise StaleCheckpoint(
                        f"Checkpoint revision {checkpoint_revision} is stale for job {job_id}"
                    )
                raise StaleJobExecution(f"Job {job_id} is no longer owned by this execution")
            cursor.execute(
                """INSERT INTO exam_audit_events (
                       exam_id, job_id, claim_generation, checkpoint_revision,
                       request_fingerprint, stage, event_type, payload
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    exam_id, job_id, claim_generation, checkpoint_revision,
                    request_fingerprint, stage, event_type, _jsonb(payload),
                ),
            )
        conn.commit()


def get_exam_for_session(
    exam_id: str, session_id: str, user_id: str | None = None
) -> dict[str, Any]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            if user_id is None:
                cursor.execute(
                    """SELECT id AS exam_id, document_id, created_at, updated_at,
                               exams, warnings, metadata, evaluation, status, stage
                       FROM exams WHERE id = %s AND session_id = %s AND user_id IS NULL""",
                    (exam_id, session_id),
                )
                row = cursor.fetchone()
                if row is None:
                    raise ResourceNotFound("Exam not found")
                return dict(row)
            cursor.execute(
                """SELECT id AS exam_id, document_id, created_at, updated_at,
                           exams, warnings, metadata, evaluation, status, stage
                   FROM exams WHERE id = %s AND (
                       (user_id IS NULL AND session_id = %s) OR user_id = %s
                   )""",
                (exam_id, session_id, user_id),
            )
            row = cursor.fetchone()
    if row is None:
        raise ResourceNotFound("Exam not found")
    return dict(row)


def list_exam_audit_events(
    exam_id: str, session_id: str, user_id: str | None = None
) -> list[dict[str, Any]]:
    get_exam_for_session(exam_id, session_id, user_id)
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT a.id, a.exam_id, a.stage, a.event_type, a.payload, a.created_at
                   FROM exam_audit_events a JOIN exams e ON e.id = a.exam_id
                   WHERE a.exam_id = %s AND (a.job_id = e.job_id OR a.job_id IS NULL)
                     AND (e.user_id = %s OR (e.user_id IS NULL AND e.session_id = %s))
                   ORDER BY a.created_at, a.id""",
                (exam_id, user_id, session_id),
            )
            return [dict(event) for event in cursor.fetchall()]


def list_exams_for_user(user_id: str, limit: int = 100) -> list[dict[str, Any]]:
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT id AS exam_id, document_id, created_at, status,
                          metadata, warnings,
                          jsonb_array_length(exams) AS model_count
                    FROM exams
                    WHERE user_id = %s AND status IN ('complete', 'partial')
                   ORDER BY created_at DESC
                   LIMIT %s""",
                (user_id, max(1, min(limit, 200))),
            )
            return [dict(row) for row in cursor.fetchall()]


def cleanup_document_candidates(
    *, abandoned_after_seconds: int, limit: int
) -> list[dict[str, Any]]:
    """Fence abandoned assets before deleting their document-local data."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """WITH candidates AS (
                       SELECT d.id FROM documents d
                       LEFT JOIN sessions s ON s.id = d.session_id
                       WHERE d.user_id IS NULL
                         AND (d.status <> 'deleted' OR d.stats ? '_cleanup_pending')
                         AND NOT EXISTS (
                             SELECT 1 FROM jobs j WHERE j.document_id = d.id
                             AND (j.status IN ('queued', 'running', 'retrying')
                                  OR (j.status = 'cancelled' AND j.finished_at >
                                      now() - (%s * interval '1 second')))
                         )
                         AND (
                             d.stats ? '_cleanup_pending'
                             OR s.id IS NULL OR s.expires_at <= CURRENT_TIMESTAMP
                             OR (d.status IN ('uploading', 'queued', 'processing', 'failed', 'cancelled')
                                  AND d.updated_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 second'))
                         )
                       ORDER BY d.updated_at
                       FOR UPDATE OF d SKIP LOCKED
                       LIMIT %s
                   )
                   UPDATE documents d SET status = 'deleted', updated_at = CURRENT_TIMESTAMP,
                      stats = d.stats || '{"_cleanup_pending": true}'::jsonb
                   FROM candidates c WHERE d.id = c.id
                   RETURNING d.id, d.session_id, d.source_storage_key""",
                (config.JOB_STALE_AFTER_SECONDS, abandoned_after_seconds, limit),
            )
            rows = [dict(row) for row in cursor.fetchall()]
        conn.commit()
    return rows


def mark_document_assets_deleted(document_id: str) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE documents
                   SET stats = stats - '_cleanup_pending', updated_at = CURRENT_TIMESTAMP
                   WHERE id = %s AND user_id IS NULL AND status = 'deleted'""",
                (document_id,),
            )
        conn.commit()


def cleanup_database_records(*, terminal_job_days: int) -> dict[str, int]:
    """Remove regenerable metadata while explicitly preserving every exam row."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                "DELETE FROM idempotency_records WHERE expires_at <= CURRENT_TIMESTAMP"
            )
            idempotency = cursor.rowcount
            cursor.execute(
                """DELETE FROM jobs j
                   WHERE j.status IN ('completed', 'failed', 'cancelled')
                     AND j.finished_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 day')
                     AND NOT EXISTS (
                         SELECT 1 FROM documents d WHERE d.active_index_job_id = j.id
                         AND d.status = 'ready'
                     )
                     AND NOT EXISTS (
                         SELECT 1 FROM jobs replay
                         WHERE replay.status IN ('queued', 'running', 'retrying')
                           AND replay.request_data->>'replay_source_job_id' = j.id::text
                     )""",
                (terminal_job_days,),
            )
            jobs = cursor.rowcount
            cursor.execute(
                """DELETE FROM sessions s
                   WHERE s.expires_at <= CURRENT_TIMESTAMP
                     AND NOT EXISTS (
                         SELECT 1 FROM jobs j WHERE j.session_id = s.id
                         AND j.status IN ('queued', 'running', 'retrying')
                     )"""
            )
            sessions = cursor.rowcount
        conn.commit()
    return {
        "idempotency_records": max(0, idempotency),
        "jobs": max(0, jobs),
        "sessions": max(0, sessions),
    }


def expired_session_ids(*, limit: int) -> list[str]:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """SELECT s.id FROM sessions s
                   WHERE s.expires_at <= CURRENT_TIMESTAMP
                   ORDER BY s.expires_at
                   LIMIT %s""",
                (limit,),
            )
            return [str(row[0]) for row in cursor.fetchall()]


def active_document_scopes() -> set[tuple[str, str]]:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """SELECT session_id, id FROM documents
                   WHERE status <> 'deleted'"""
            )
            return {(str(session_id), str(document_id)) for session_id, document_id in cursor.fetchall()}


def start_cleanup_run() -> int:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE cleanup_runs
                   SET status = 'failed', finished_at = CURRENT_TIMESTAMP,
                       error_message = 'Cleanup worker stopped before completion'
                   WHERE status = 'running'
                     AND started_at < CURRENT_TIMESTAMP - INTERVAL '2 hours'"""
            )
            cursor.execute(
                "INSERT INTO cleanup_runs (status) VALUES ('running') RETURNING id"
            )
            row = cursor.fetchone()
        conn.commit()
    assert row is not None
    return int(row[0])


def finish_cleanup_run(
    cleanup_id: int, *, stats: dict[str, Any] | None = None, error: str | None = None
) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """UPDATE cleanup_runs
                   SET status = %s, stats = %s, error_message = %s,
                       finished_at = CURRENT_TIMESTAMP
                   WHERE id = %s""",
                (
                    "failed" if error else "completed",
                    _jsonb(stats or {}),
                    str(error)[:1000] if error else None,
                    cleanup_id,
                ),
            )
        conn.commit()


def record_llm_usage(
    *, job_id: str | None, provider: str, model: str, operation: str,
    input_tokens: int, output_tokens: int, cached_tokens: int,
    reasoning_tokens: int, estimated_cost_usd: float,
    duration_ms: int | None = None,
) -> None:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO llm_usage (
                       job_id, provider, model, operation, input_tokens,
                       output_tokens, cached_tokens, reasoning_tokens,
                       estimated_cost_usd, duration_ms
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    job_id, provider, model, operation, input_tokens,
                    output_tokens, cached_tokens, reasoning_tokens,
                    estimated_cost_usd, duration_ms,
                ),
            )
        conn.commit()


def record_llm_request_event(
    *, job_id: str | None, provider: str, model: str, operation: str,
    status: str, agent_role: str | None = None, request_id: str | None = None,
    provider_request_id: str | None = None, error_category: str | None = None,
    provider_error_code: str | None = None,
    sanitized_error_message: str | None = None, retry_count: int = 0,
    retry_after_seconds: float | None = None, usage_available: bool = False,
    input_tokens: int | None = None, output_tokens: int | None = None,
    reasoning_tokens: int | None = None, estimated_cost_usd: float | None = None,
    duration_ms: int | None = None, metadata: dict[str, Any] | None = None,
) -> None:
    """Persist one compact request outcome without prompt or credential data."""
    from app.logging_conf import current_llm_attribution
    attribution = current_llm_attribution()
    event_metadata = {**attribution, **(metadata or {})}
    if not config.SENSITIVE_DIAGNOSTICS:
        event_metadata.pop("raw_response_excerpt", None)
        event_metadata.pop("raw_response_sha256", None)
        sanitized_error_message = None
    if not event_metadata.get("stage"):
        label = str(agent_role or operation or "").lower()
        event_metadata["stage"] = (
            "catalog" if "catalog" in label or "compiler" in label else
            "planning" if "planner" in label or "plan_review" in label else
            "difficulty_adjustment" if "adjust" in label else
            "revalidation" if "revalid" in label else
            "repair" if "repair" in label or "replacement" in label else
            "validation" if "validator" in label or "duplicate" in label else
            "generation" if "generator" in label else "unknown"
        )
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO llm_request_events (
                       job_id, provider, model, operation, agent_role, request_id,
                       provider_request_id, status, error_category,
                       provider_error_code, sanitized_error_message, retry_count,
                       retry_after_seconds, usage_available, input_tokens,
                       output_tokens, reasoning_tokens, estimated_cost_usd,
                       duration_ms, metadata
                   ) VALUES (
                       %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                       %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                   ) ON CONFLICT DO NOTHING""",
                (
                    job_id, provider, model, operation, agent_role, request_id,
                    provider_request_id, status, error_category,
                    provider_error_code,
                    str(sanitized_error_message or "")[:1000] or None,
                    max(0, int(retry_count)), retry_after_seconds,
                    bool(usage_available), input_tokens, output_tokens,
                    reasoning_tokens, estimated_cost_usd, duration_ms,
                    _jsonb(event_metadata),
                ),
            )
        conn.commit()


def get_exam_usage_summary(
    exam_id: str, session_id: str, user_id: str | None = None,
) -> dict[str, Any]:
    """Aggregate actual persisted provider attempts for one owned exam."""
    get_exam_for_session(exam_id, session_id, user_id)
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT e.job_id, j.started_at, j.finished_at
                     FROM exams e LEFT JOIN jobs j ON j.id = e.job_id
                     WHERE e.id = %s""",
                (exam_id,),
            )
            header = dict(cursor.fetchone() or {})
            job_id = header.get("job_id")
            if not job_id:
                return {
                    "exam_id": exam_id, "provider_calls": None,
                    "totals": None, "agents": [], "stages": [],
                    "stage_wall_time_ms": None,
                }
            cursor.execute(
                """SELECT COALESCE(agent_role, operation, 'unknown') AS agent,
                          COALESCE(metadata->>'stage', 'unknown') AS stage,
                          COUNT(*) AS calls,
                          COUNT(input_tokens) AS input_known,
                          SUM(input_tokens) AS input_tokens,
                          COUNT(output_tokens) AS output_known,
                          SUM(output_tokens) AS output_tokens,
                          COUNT(reasoning_tokens) AS reasoning_known,
                          SUM(reasoning_tokens) AS reasoning_tokens,
                          COUNT(estimated_cost_usd) AS cost_known,
                          SUM(estimated_cost_usd) AS estimated_cost_usd,
                          COUNT(duration_ms) AS latency_known,
                          SUM(duration_ms) AS latency_ms,
                          COUNT(*) FILTER (WHERE status = 'success') AS successful,
                          COUNT(*) FILTER (WHERE status <> 'success') AS failed
                     FROM llm_request_events
                     WHERE job_id = %s
                     GROUP BY COALESCE(agent_role, operation, 'unknown'),
                              COALESCE(metadata->>'stage', 'unknown')
                     ORDER BY agent, stage""",
                (job_id,),
            )
            raw = [dict(row) for row in cursor.fetchall()]

    def complete_sum(rows: list[dict[str, Any]], field: str, known: str) -> Any:
        calls = sum(int(row.get("calls") or 0) for row in rows)
        if calls == 0 or sum(int(row.get(known) or 0) for row in rows) != calls:
            return None
        return sum((row.get(field) or 0) for row in rows)

    by_agent: dict[str, list[dict[str, Any]]] = {}
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for row in raw:
        by_agent.setdefault(str(row["agent"]), []).append(row)
        by_stage.setdefault(str(row["stage"]), []).append(row)

    def summary(name: str, rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        calls = sum(int(row.get("calls") or 0) for row in rows)
        return {
            key: name, "calls": calls,
            "successful": sum(int(row.get("successful") or 0) for row in rows),
            "failed": sum(int(row.get("failed") or 0) for row in rows),
            "input_tokens": complete_sum(rows, "input_tokens", "input_known"),
            "output_tokens": complete_sum(rows, "output_tokens", "output_known"),
            "reasoning_tokens": complete_sum(rows, "reasoning_tokens", "reasoning_known"),
            "estimated_cost_usd": complete_sum(rows, "estimated_cost_usd", "cost_known"),
            "latency_ms": complete_sum(rows, "latency_ms", "latency_known"),
        }

    totals = summary("total", raw, "scope") if raw else None
    wall_ms = None
    if header.get("started_at") and header.get("finished_at"):
        wall_ms = int((header["finished_at"] - header["started_at"]).total_seconds() * 1000)
    return {
        "exam_id": exam_id,
        "provider_calls": totals["calls"] if totals else 0,
        "totals": totals,
        "agents": [summary(name, rows, "agent") for name, rows in sorted(by_agent.items())],
        "stages": [summary(name, rows, "stage") for name, rows in sorted(by_stage.items())],
        "stage_wall_time_ms": wall_ms,
    }


def job_status_counts() -> dict[str, int]:
    with db.connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")
            return {str(status): int(count) for status, count in cursor.fetchall()}


def monitoring_snapshot() -> dict[str, list[dict[str, Any]]]:
    """Return durable worker metrics for the API process to expose."""
    with db.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT type, status, COUNT(*) AS count,
                          COALESCE(SUM(EXTRACT(EPOCH FROM (finished_at - started_at)))
                              FILTER (WHERE finished_at IS NOT NULL
                                      AND started_at IS NOT NULL), 0) AS duration_sum,
                          COUNT(*) FILTER (WHERE finished_at IS NOT NULL
                                           AND started_at IS NOT NULL) AS duration_count
                   FROM jobs
                   GROUP BY type, status"""
            )
            jobs = [dict(row) for row in cursor.fetchall()]
            cursor.execute(
                """SELECT status, COUNT(*) AS count,
                          COALESCE(SUM(EXTRACT(EPOCH FROM (finished_at - started_at)))
                              FILTER (WHERE finished_at IS NOT NULL), 0) AS duration_sum,
                          COUNT(*) FILTER (WHERE finished_at IS NOT NULL) AS duration_count
                   FROM cleanup_runs
                   GROUP BY status"""
            )
            cleanup_runs = [dict(row) for row in cursor.fetchall()]
            cursor.execute(
                """SELECT provider, model, operation, COUNT(*) AS calls,
                          COALESCE(SUM(input_tokens), 0) AS input_tokens,
                          COALESCE(SUM(output_tokens), 0) AS output_tokens,
                          COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                          COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                          COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost_usd,
                          COALESCE(SUM(duration_ms), 0) / 1000.0 AS duration_sum,
                          COUNT(duration_ms) AS duration_count
                   FROM llm_usage
                   GROUP BY provider, model, operation"""
            )
            llm_usage = [dict(row) for row in cursor.fetchall()]
    return {"jobs": jobs, "cleanup_runs": cleanup_runs, "llm_usage": llm_usage}
