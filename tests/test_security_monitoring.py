from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.api import security_events as monitoring


def test_buffer_counts_rejections_once_and_is_bounded(monkeypatch):
    monkeypatch.setattr(monitoring, "_pending", Counter())
    monkeypatch.setattr(monitoring, "_dropped", 0)
    monkeypatch.setattr(monitoring, "MAX_BUCKETS", 1)
    for _ in range(10_000):
        request = SimpleNamespace(state=SimpleNamespace())
        monitoring.record(request, "api_rate_limited")
        monitoring.record(request, "admin_required")
    monitoring.record(SimpleNamespace(state=SimpleNamespace()), "origin_rejected")
    assert list(monitoring._pending.values()) == [10_000]
    assert monitoring._dropped == 1
    assert next(iter(monitoring._pending))[1:] == ("rate_limited", "api_rate_limited")


def test_batch_reuses_id_after_database_failure(monkeypatch):
    monkeypatch.setattr(monitoring, "_pending", Counter())
    monkeypatch.setattr(monitoring, "_retry", None)
    monkeypatch.setattr(monitoring, "_failed", False)
    writes = []

    @contextmanager
    def session():
        def insert(query, rows):
            assert "ON CONFLICT DO NOTHING" in query
            writes.append(rows)
            if len(writes) == 1:
                raise monitoring.db.DatabaseUnavailable("private database details")
        @contextmanager
        def cursor():
            yield SimpleNamespace(executemany=insert)
        yield SimpleNamespace(cursor=cursor)

    monkeypatch.setattr(monitoring.db, "connection", session)
    monitoring.record(SimpleNamespace(state=SimpleNamespace()), "invalid_session")
    monitoring.flush()
    assert monitoring._failed
    monitoring.flush()
    assert writes[0] == writes[1]
    assert monitoring._retry is None and not monitoring._failed


def test_summary_fills_empty_intervals_and_reconciles_categories(monkeypatch):
    now = datetime.now(timezone.utc)
    bucket = (now - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)

    @contextmanager
    def session():
        def read(query, params):
            assert "WHERE occurred_at >=" in query and params[0] == "hour"
            return SimpleNamespace(fetchall=lambda: [
                (bucket, "auth_failed", 2), (bucket, "rate_limited", 7),
            ])
        yield SimpleNamespace(execute=read)

    monkeypatch.setattr(monitoring.db, "connection", session)
    report = monitoring.summary("24h")
    assert report["totals"] == {"auth_failed": 2, "authorization_denied": 0, "rate_limited": 7, "total": 9}
    assert len(report["activity"]) >= 24
    assert all(set(row) == {"at", *monitoring.CATEGORIES} for row in report["activity"])
