"""Replay an authoritative erasure journal into a quarantined restored database."""
from __future__ import annotations

import argparse
import os
import re

import psycopg
from psycopg.rows import dict_row

from app.api import repositories as repo
from app.api.data_lifecycle import _request_erasure


def read_journal(source):
    with source.transaction(), source.cursor(row_factory=dict_row) as cursor:
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        cursor.execute("SELECT account_digest FROM clerk_erasure_intents")
        subjects = {row["account_digest"] for row in cursor.fetchall()}
        cursor.execute(
            """SELECT id, account_digest, clerk_user_id, owner_user_id, target_kind, target_id,
                      CASE WHEN completed_at IS NULL THEN artifacts ELSE restore_manifest END AS manifest
               FROM data_erasures
               ORDER BY CASE target_kind WHEN 'exam' THEN 0 WHEN 'document' THEN 1 ELSE 2 END, id"""
        )
        receipts = cursor.fetchall()
    return subjects, receipts


def replay_journal(target, subjects, receipts, *, apply: bool = False) -> dict[str, int]:
    subjects = subjects | {row["account_digest"] for row in receipts if row["account_digest"]}
    stats = {"account_intents": len(subjects), "asset_receipts": 0, "artifact_manifests": 0}
    with target.transaction(force_rollback=not apply), target.cursor(row_factory=dict_row) as cursor:
        for digest in sorted(subjects):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid account receipt")
            repo.lock_clerk_account_digest(cursor, digest)
            cursor.execute(
                """INSERT INTO clerk_erasure_intents (account_digest) VALUES (%s)
                   ON CONFLICT (account_digest) DO UPDATE
                   SET completed_at = NULL, next_attempt_at = now()""",
                (digest,),
            )
        for receipt in receipts:
            kind, target_id = receipt["target_kind"], receipt["target_id"]
            if kind in {"document", "exam"}:
                if not receipt["owner_user_id"] or not target_id:
                    raise ValueError("Asset receipt is missing ownership provenance")
                query = (
                    "SELECT user_id FROM documents WHERE id = %s"
                    if kind == "document" else "SELECT user_id FROM exams WHERE id = %s"
                )
                cursor.execute(query, (target_id,))
                record = cursor.fetchone()
                if record:
                    if record["user_id"] != receipt["owner_user_id"]:
                        raise ValueError("Restored asset ownership differs from the receipt")
                    _request_erasure(cursor, str(record["user_id"]), kind, target_id, upstream_deleted=True)
                    stats["asset_receipts"] += 1
            elif kind != "restore_artifacts" and not receipt["account_digest"]:
                raise ValueError("Legacy erasure receipt lacks restore provenance")

            manifest = receipt["manifest"]
            if manifest.get("documents") or manifest.get("exams") or receipt["clerk_user_id"]:
                cursor.execute(
                    """INSERT INTO data_erasures
                         (id, clerk_user_id, artifacts, owner_user_id, target_kind, target_id)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET
                         clerk_user_id = EXCLUDED.clerk_user_id, artifacts = EXCLUDED.artifacts,
                         completed_at = NULL, next_attempt_at = now()""",
                    (
                        receipt["id"], receipt["clerk_user_id"], repo._jsonb(manifest),
                        receipt["owner_user_id"],
                        "restore_artifacts" if receipt["account_digest"] else kind, target_id,
                    ),
                )
                stats["artifact_manifests"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Commit replay into the offline restore target")
    args = parser.parse_args()
    try:
        with (
            psycopg.connect(os.environ["ERASURE_JOURNAL_SOURCE_DSN"], autocommit=True) as source,
            psycopg.connect(os.environ["ERASURE_RESTORE_TARGET_DSN"], autocommit=True) as target,
        ):
            if source.info.dbname == target.info.dbname:
                raise ValueError("Use a distinct database name for the quarantined restore")
            stats = replay_journal(target, *read_journal(source), apply=args.apply)
    except (KeyError, ValueError, psycopg.Error) as exc:
        raise SystemExit(f"Erasure replay stopped ({type(exc).__name__})") from None
    print("Committed" if args.apply else "Dry run rolled back", stats)


if __name__ == "__main__":
    main()
