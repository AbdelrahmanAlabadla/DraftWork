"""Retry explicit erasures and expire regenerable diagnostic data."""
from __future__ import annotations

import gzip
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from uuid import UUID

from psycopg.rows import dict_row

from app import config, db
from app.api.repositories import lock_document_hash
from app.auth.clerk import delete_identity
from app.cleanup import _delete_pipeline_artifacts
from app.file_storage import get_file_storage
from app.logging_conf import get_logger

logger = get_logger("PRIVACY_CLEANUP")
_HASH = re.compile(r"[0-9a-f]{64}")
_DOCUMENT_ID = re.compile(r"[0-9a-f-]{36}")


def _cache_files():
    processed_root = Path(config.PROCESSED_DOCUMENT_CACHE_DIR)
    catalog_root = Path(config.ASSESSMENT_CATALOG_CACHE_DIR)
    raw_hashes = {}
    for root, pattern, opener, hash_field in (
        (processed_root, "*/*.json.gz", gzip.open, "file_sha256"),
        (catalog_root, "*/*.json", open, "source_document_hash"),
        (catalog_root, "compiler/*/*.json", open, "source_document_hash"),
    ):
        for path in root.glob(pattern):
            if path.is_symlink() or root.resolve() not in path.resolve().parents:
                continue
            try:
                observed = path.stat()
                with opener(path, "rt", encoding="utf-8") as stream:
                    data = json.load(stream)
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                source_hash = data.get(hash_field) or ""
                if _HASH.fullmatch(str(source_hash)):
                    processed_key = data.get("processed_document_key")
                    if hash_field == "file_sha256" and isinstance(processed_key, str):
                        raw_hashes[processed_key] = source_hash
                    if hash_field != "file_sha256" and source_hash == processed_key:
                        # Older catalogs sometimes used the processed key in
                        # place of the source SHA. Resolve it before erasing.
                        source_hash = raw_hashes.get(source_hash)
                        if source_hash is None:
                            continue
                    yield path, observed, source_hash


def _purge_caches(cursor, *, target_hashes: set[str] | None = None) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=config.UNREFERENCED_CACHE_RETENTION_DAYS)
    deleted = 0
    groups: dict[str, list] = {}
    for path, observed, source_hash in _cache_files():
        if target_hashes is not None:
            if source_hash not in target_hashes:
                continue
        elif observed.st_mtime >= cutoff.timestamp():
            continue
        groups.setdefault(source_hash, []).append((path, observed))

    for source_hash, files in sorted(groups.items()):
        lock_document_hash(cursor, source_hash)
        cursor.execute(
            """SELECT 1 FROM documents d WHERE d.sha256 = %s
                   AND (d.user_id IS NOT NULL OR d.status <> 'deleted' OR EXISTS (
                       SELECT 1 FROM jobs j WHERE j.document_id = d.id
                       AND j.status IN ('queued', 'running', 'retrying')
                   )) LIMIT 1""",
            (source_hash,),
        )
        if cursor.fetchone():
            continue
        for path, observed in files:
            try:
                current = path.stat()
                if (current.st_ino, current.st_size, current.st_mtime_ns) == (
                    observed.st_ino, observed.st_size, observed.st_mtime_ns
                ):
                    path.unlink()
                    deleted += 1
            except FileNotFoundError:
                pass
    return deleted


def _purge_artifacts(cursor, artifacts: dict) -> None:
    storage = get_file_storage()
    hashes = set()
    for document in artifacts["documents"]:
        document_id = str(UUID(document["id"]))
        key = PurePosixPath(document["source_key"])
        parts = key.parts
        if len(parts) != 5 or parts[0] != "sessions" or parts[2:] != (
            "documents", document_id, "source.pdf"
        ):
            raise ValueError("Unexpected source storage key")
        UUID(parts[1])
        storage.delete_tree(key.parent.as_posix())
        _delete_pipeline_artifacts(document_id)
        hashes.add(document["sha256"])
    if hashes:
        _purge_caches(cursor, target_hashes=hashes)
    # Current exports are streamed from memory. Remove historical exam-scoped
    # export directories where they exist.
    if artifacts["exams"]:
        for session in storage.list_prefixes("sessions", levels=1):
            for exam_id in artifacts["exams"]:
                if re.fullmatch(r"[a-zA-Z0-9_-]+", exam_id):
                    storage.delete_tree(f"{session}/exports/{exam_id}")


def process_erasures() -> int:
    completed = 0
    for _ in range(config.CLEANUP_BATCH_SIZE):
        with db.connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT * FROM data_erasures
                   WHERE completed_at IS NULL AND next_attempt_at <= now()
                   ORDER BY next_attempt_at, id LIMIT 1 FOR UPDATE SKIP LOCKED"""
            )
            item = cursor.fetchone()
            if item is None:
                break
            try:
                with conn.transaction():
                    _purge_artifacts(cursor, item["artifacts"])
                    if item["clerk_user_id"]:
                        delete_identity(item["clerk_user_id"])
            except Exception as exc:
                logger.warning(
                    "Data erasure will retry | error=%s", type(exc).__name__,
                    extra={"event": "data_erasure_retry", "error_category": type(exc).__name__},
                )
                cursor.execute(
                    "UPDATE data_erasures SET next_attempt_at = now() + interval '5 minutes' WHERE id = %s",
                    (item["id"],),
                )
                continue
            cursor.execute(
                """UPDATE data_erasures SET completed_at = now(), clerk_user_id = NULL,
                      restore_manifest = artifacts, artifacts = '{}'::jsonb WHERE id = %s""",
                (item["id"],),
            )
            completed += 1
    return completed


def expire_privacy_artifacts() -> dict[str, int]:
    stats = {}
    with db.connection() as conn, conn.cursor() as cursor:
        cursor.execute(
            "DELETE FROM security_events WHERE occurred_at < now() - (%s * interval '1 day')",
            (config.SECURITY_EVENT_RETENTION_DAYS,),
        )
        stats["security_events"] = cursor.rowcount
        cursor.execute(
            """UPDATE llm_request_events SET
                   metadata = metadata - 'raw_response_excerpt' - 'raw_response_sha256',
                   sanitized_error_message = NULL
               WHERE created_at < now() - (%s * interval '1 day')
                 AND (metadata ?| ARRAY['raw_response_excerpt', 'raw_response_sha256']
                      OR sanitized_error_message IS NOT NULL)""",
            (config.LLM_EXCERPT_RETENTION_DAYS,),
        )
        stats["provider_diagnostics"] = cursor.rowcount
        cursor.execute(
            """UPDATE evaluation_runs SET failure_message = NULL
               WHERE created_at < now() - (%s * interval '1 day')
                 AND failure_message IS NOT NULL""",
            (config.LLM_EXCERPT_RETENTION_DAYS,),
        )
        stats["evaluation_diagnostics"] = cursor.rowcount
        cursor.execute(
            """DELETE FROM exam_audit_events e USING exams x
               WHERE e.exam_id = x.id AND e.checkpoint_revision IS NOT NULL
                 AND x.status IN ('complete', 'partial', 'failed', 'cancelled')
                 AND x.updated_at < now() - (%s * interval '1 day')
                 AND e.created_at < now() - (%s * interval '1 day')
                 AND NOT EXISTS (SELECT 1 FROM jobs j
                     WHERE j.status IN ('queued', 'running', 'retrying') AND
                     (j.id = x.job_id OR j.request_data->>'replay_source_job_id' = e.job_id::text))""",
            (config.EXAM_CHECKPOINT_RETENTION_DAYS, config.EXAM_CHECKPOINT_RETENTION_DAYS),
        )
        stats["checkpoints"] = cursor.rowcount
        cursor.execute(
            "DELETE FROM data_erasures WHERE completed_at < now() - (%s * interval '1 day')",
            (config.ERASURE_RECEIPT_RETENTION_DAYS,),
        )
        stats["receipts"] = cursor.rowcount
        cursor.execute(
            "DELETE FROM clerk_erasure_intents WHERE completed_at < now() - (%s * interval '1 day')",
            (config.ERASURE_RECEIPT_RETENTION_DAYS,),
        )
        stats["unreferenced_caches"] = _purge_caches(cursor)
        stats["diagnostic_files"] = _expire_debug_files(cursor)
    return stats


def _expire_debug_files(cursor) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=config.DIAGNOSTIC_FILE_RETENTION_DAYS)).timestamp()
    deleted = 0
    for directory, suffixes in (
        (config.PARSED_OUTPUT_DIR, (".parse.json", ".chunks.txt")),
        (config.STRUCTURES_DIR, (".chunks.txt",)),
    ):
        for suffix in suffixes:
            for path in Path(directory).glob(f"*{suffix}"):
                document_id = path.name.removesuffix(suffix)
                if not _DOCUMENT_ID.fullmatch(document_id) or path.is_symlink():
                    continue
                try:
                    document_id = UUID(document_id)
                    if path.stat().st_mtime >= cutoff:
                        continue
                    cursor.execute("SELECT 1 FROM documents WHERE id = %s FOR UPDATE", (document_id,))
                    cursor.execute(
                        """SELECT 1 FROM jobs WHERE document_id = %s
                           AND status IN ('queued', 'running', 'retrying') LIMIT 1""",
                        (document_id,),
                    )
                    if not cursor.fetchone() and path.stat().st_mtime < cutoff:
                        path.unlink()
                        deleted += 1
                except (FileNotFoundError, ValueError):
                    continue
    return deleted
