"""Bounded, privacy-preserving aggregation of backend security decisions."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

from app import config, db
from app.logging_conf import get_logger
from app.metrics import increment

REASONS = {
    "invalid_session": "auth_failed",
    "authentication_required": "auth_failed",
    "webhook_signature_invalid": "auth_failed",
    "admin_required": "authorization_denied",
    "origin_rejected": "authorization_denied",
    "api_rate_limited": "rate_limited",
}
CATEGORIES = ("auth_failed", "authorization_denied", "rate_limited")
MAX_BUCKETS = 2048
FLUSH_SECONDS = 15
logger = get_logger("SECURITY")
_lock = Lock()
_pending = Counter()
_retry = None
_failed = False
_dropped = 0


def record(request, reason: str) -> None:
    if getattr(request.state, "security_event_recorded", False):
        return
    category = REASONS[reason]
    request.state.security_event_recorded = True
    bucket = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    key = (bucket, category, reason)
    global _dropped
    with _lock:
        if key in _pending or len(_pending) < MAX_BUCKETS:
            _pending[key] += 1
            return
        _dropped += 1
    increment("genexam_security_events_dropped")


def flush() -> None:
    global _retry, _failed
    with _lock:
        if _retry is None and _pending:
            _retry = (uuid4(), tuple(_pending.items()))
            _pending.clear()
        batch = _retry
    if batch is None:
        return
    batch_id, items = batch
    try:
        with db.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO security_events
                   (batch_id, occurred_at, category, reason_code, event_count)
                   VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                [(batch_id, *key, count) for key, count in items],
            )
    except Exception as exc:
        # Only the single lifespan task writes batches. The same batch ID is
        # retried after an ambiguous commit, without adding the counts twice.
        with _lock:
            _failed = True
        increment("genexam_security_events_flush_failed")
        logger.warning("Security event batch unavailable", extra={
            "event": "security_event_flush_failed", "error_category": type(exc).__name__,
        })
        return
    with _lock:
        _retry = None
        _failed = False


async def flush_periodically(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), FLUSH_SECONDS)
        except asyncio.TimeoutError:
            await asyncio.to_thread(flush)
    await asyncio.to_thread(flush)


def summary(window: str) -> dict:
    now = datetime.now(timezone.utc)
    hourly = window == "24h"
    step = timedelta(hours=1) if hourly else timedelta(days=1)
    start = (now - {"24h": timedelta(hours=24), "7d": timedelta(days=7),
                    "30d": timedelta(days=30)}[window]).replace(second=0, microsecond=0)
    bucket_start = start.replace(minute=0) if hourly else start.replace(hour=0, minute=0)
    buckets = {}
    while bucket_start <= now:
        buckets[bucket_start] = dict.fromkeys(CATEGORIES, 0)
        bucket_start += step
    with _lock:
        pending = sum(_pending.values()) + (sum(n for _, n in _retry[1]) if _retry else 0)
        degraded, dropped = _failed, _dropped
    with db.connection() as conn:
        rows = conn.execute(
            """SELECT date_trunc(%s, occurred_at, 'UTC'), category, sum(event_count)
               FROM security_events
               WHERE occurred_at >= %s AND occurred_at <= %s
               GROUP BY 1, 2""",
            ("hour" if hourly else "day", start, now),
        ).fetchall()
    for bucket, category, count in rows:
        buckets[bucket][category] = int(count)
    totals = {category: sum(row[category] for row in buckets.values()) for category in CATEGORIES}
    return {
        "window": window, "generated_at": now.isoformat(),
        "totals": {**totals, "total": sum(totals.values())},
        "activity": [{"at": bucket.isoformat(), **counts} for bucket, counts in buckets.items()],
        "coverage": {"pending": pending, "degraded": degraded, "dropped": dropped,
                     "retention_days": config.SECURITY_EVENT_RETENTION_DAYS},
    }
