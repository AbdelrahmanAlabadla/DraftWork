"""Offline tests for the Phase-2 distributed rate limiter."""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import config
from app.api import rate_limit
from app.logging_conf import JsonFormatter


def test_explicit_rate_limiter_url_inherits_only_same_redis_credentials(monkeypatch):
    monkeypatch.setattr(config, "CELERY_BROKER_URL", "redis://acl:fixture%40secret@redis:6379/0")
    for configured, expected in (
        ("redis://redis/3", "redis://acl:fixture%40secret@redis/3"),
        ("redis://other/3", "redis://other/3"),
        ("redis://explicit:other@redis/3", "redis://explicit:other@redis/3"),
    ):
        monkeypatch.setenv("RATE_LIMIT_REDIS_URL", configured)
        assert config._rate_limit_redis_url() == expected


def test_redis_failure_hides_transport_credentials(monkeypatch):
    async def fail():
        raise RuntimeError("redis://:fixture-secret@redis/3")

    monkeypatch.setattr(rate_limit, "_client", fail)
    with pytest.raises(rate_limit.RateLimiterUnavailable) as failure:
        asyncio.run(rate_limit._redis_hit("offline-test", 60))
    assert "fixture-secret" not in str(failure.value)
    assert failure.value.__suppress_context__


class FakeCounter:
    """Deterministic counter; optionally simulates a Redis outage."""

    def __init__(self, *, fail: bool = False, always: int | None = None) -> None:
        self.fail = fail
        self.always = always
        self.counts: dict[str, int] = {}

    async def hit(self, key: str, window_seconds: int) -> tuple[int, int]:
        if self.fail:
            raise rate_limit.RateLimiterUnavailable("redis down")
        if self.always is not None:
            return self.always, window_seconds * 1000
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key], window_seconds * 1000


@pytest.fixture(autouse=True)
def _reset_limiter(monkeypatch):
    rate_limit.set_test_counter(None)
    rate_limit._local_counters.clear()
    rate_limit._security_log_windows.clear()
    rate_limit._unavailable_until = 0.0
    monkeypatch.setattr(config, "RATE_LIMIT_MODE", "enforce")
    yield
    rate_limit.set_test_counter(None)
    rate_limit._local_counters.clear()
    rate_limit._security_log_windows.clear()
    rate_limit._unavailable_until = 0.0


def _evaluate(scope_key, method, path, subject):
    return asyncio.run(rate_limit.evaluate(scope_key, method, path, subject))


def _request(host: str = "203.0.113.9", user: str | None = None) -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "client": (host, 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    request.state.clerk_user_id = user
    return request


def test_admin_dashboard_and_benchmarks_are_exempt():
    assert rate_limit._exempt("/api/v1/evaluation/overview")
    assert rate_limit._exempt("/api/v1/evaluation/benchmarks")
    assert rate_limit._exempt("/api/v1/evaluation/benchmarks/abc")
    assert not rate_limit._exempt("/api/v1/documents")


def test_account_deletion_has_no_additional_limit():
    rate_limit.set_test_counter(FakeCounter(always=10**9))
    decision = _evaluate("account", "DELETE", "/api/v1/me", "acct")
    assert not decision.blocked


def test_upload_limit_is_two_per_minute_then_six_per_hour():
    counter = FakeCounter()
    rate_limit.set_test_counter(counter)
    assert not _evaluate("account", "POST", "/api/v1/documents", "acct").blocked
    assert not _evaluate("account", "POST", "/api/v1/documents", "acct").blocked
    decision = _evaluate("account", "POST", "/api/v1/documents", "acct")
    assert decision.blocked
    assert decision.rule == "upload"
    assert decision.retry_after >= 1
    assert decision.limit == 2


def test_export_limit_is_four_per_minute():
    rate_limit.set_test_counter(FakeCounter())
    for _ in range(4):
        assert not _evaluate("account", "POST", "/api/v1/exams/e1/export/pdf", "acct").blocked
    decision = _evaluate("account", "POST", "/api/v1/exams/e1/export/docx", "acct")
    assert decision.blocked and decision.rule == "export"


@pytest.mark.parametrize(
    "method,path,allowed",
    [
        ("GET", "/api/v1/jobs/j1", 240),
        ("GET", "/api/v1/documents", 120),
        ("GET", "/api/v1/documents/d1", 120),
        ("GET", "/api/v1/exams/e1", 120),
        ("GET", "/api/v1/exams/e1/usage", 120),
        ("GET", "/api/v1/exams/e1/document-ir", 120),
        ("GET", "/api/v1/exams/e1/audit-events", 120),
        ("GET", "/api/v1/me/exams", 120),
        ("GET", "/api/v1/me", 60),
        ("POST", "/api/v1/me/confirmations", 60),
    ],
)
def test_read_budgets_allow_normal_use_then_block(method, path, allowed):
    rate_limit.set_test_counter(FakeCounter())
    for _ in range(allowed):
        assert not _evaluate("account", method, path, "acct").blocked
    assert _evaluate("account", method, path, "acct").blocked


def test_accounts_are_isolated():
    rate_limit.set_test_counter(FakeCounter())
    for _ in range(3):
        _evaluate("account", "POST", "/api/v1/documents", "account-a")
    assert _evaluate("account", "POST", "/api/v1/documents", "account-a").blocked
    assert not _evaluate("account", "POST", "/api/v1/documents", "account-b").blocked


def test_ip_upload_backstop_is_generous():
    rate_limit.set_test_counter(FakeCounter())
    for _ in range(20):
        assert not _evaluate("ip", "POST", "/api/v1/documents", "ip-a").blocked
    assert _evaluate("ip", "POST", "/api/v1/documents", "ip-a").blocked


def test_generation_ip_backstop_fails_closed():
    rate_limit.set_test_counter(FakeCounter(fail=True))
    decision = _evaluate("ip", "POST", "/api/v1/documents/d1/exam-jobs", "ip-a")
    assert decision.blocked and decision.unavailable
    rate_limit.set_test_counter(FakeCounter())
    for _ in range(30):
        assert not _evaluate("ip", "POST", "/api/v1/documents/d1/exam-jobs", "ip-a").blocked
    assert _evaluate("ip", "POST", "/api/v1/documents/d1/exam-jobs", "ip-a").blocked


def test_public_config_and_webhook_rules():
    counter = FakeCounter()
    rate_limit.set_test_counter(counter)
    for _ in range(60):
        assert not _evaluate("ip", "GET", "/api/v1/auth/config", "ip-a").blocked
    assert _evaluate("ip", "GET", "/api/v1/auth/config", "ip-a").blocked
    assert not _evaluate("ip", "POST", "/webhooks/clerk", "ip-a").blocked


def test_webhook_never_fails_closed_when_redis_is_down():
    rate_limit.set_test_counter(FakeCounter(fail=True))
    decision = _evaluate("ip", "POST", "/webhooks/clerk", "ip-a")
    assert not decision.blocked


def test_writes_fail_closed_when_redis_is_down():
    rate_limit.set_test_counter(FakeCounter(fail=True))
    decision = _evaluate("account", "POST", "/api/v1/documents", "acct")
    assert decision.blocked and decision.unavailable
    response = rate_limit._blocked_response(decision)
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    assert b"rate_limiter_unavailable" in response.body


def test_reads_fail_open_then_bounded_fallback():
    rate_limit.set_test_counter(FakeCounter(fail=True))
    for _ in range(240):
        assert not _evaluate("account", "GET", "/api/v1/jobs/j1", "acct").blocked
    blocked = [
        _ for _ in range(400)
        if _evaluate("account", "GET", "/api/v1/jobs/j1", "acct").blocked
    ]
    assert blocked, "the bounded local fallback should eventually throttle"


def test_ip_subject_is_hashed_and_ipv6_is_aggregated():
    first = rate_limit.ip_subject(_request("2001:db8::1"))
    second = rate_limit.ip_subject(_request("2001:db8::2"))
    other = rate_limit.ip_subject(_request("2001:db8:1::1"))
    v4 = rate_limit.ip_subject(_request("203.0.113.9"))
    assert first == second
    assert first != other
    assert first != v4
    assert "2001" not in first and "203.0.113.9" not in v4


def test_account_subject_requires_identity():
    request = _request(user=None)
    assert rate_limit.account_subject(request) is None
    assert rate_limit.account_subject(_request(user="user_123")) == "user_123"


def _client_for(rate_limit_mode: str, counter) -> TestClient:
    async def ok(_request):
        return PlainTextResponse("ok")

    application = Starlette(routes=[Route("/api/v1/auth/config", ok)])
    application.add_middleware(rate_limit.RateLimitMiddleware, key_scope="ip")
    rate_limit.set_test_counter(counter)
    return TestClient(application)


def test_shadow_mode_never_blocks(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_MODE", "shadow")
    client = _client_for("shadow", FakeCounter(always=10**9))
    response = client.get("/api/v1/auth/config")
    assert response.status_code == 200


def test_enforce_mode_returns_429_with_headers(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_MODE", "enforce")
    client = _client_for("enforce", FakeCounter(always=10**9))
    response = client.get("/api/v1/auth/config")
    assert response.status_code == 429
    assert response.json()["detail"] == "rate_limited"
    assert int(response.headers["Retry-After"]) >= 1
    assert response.headers["RateLimit-Remaining"] == "0"
    assert response.headers["X-RateLimit-Policy"] == "public_config"
    assert response.json()["retry_after_seconds"] == int(response.headers["Retry-After"])


def test_local_counter_resets_on_window_boundary(monkeypatch):
    clock = SimpleNamespace(value=100.0)
    monkeypatch.setattr(rate_limit, "time", SimpleNamespace(monotonic=lambda: clock.value))
    assert rate_limit._local_hit("offline-window", 60)[0] == 1
    assert rate_limit._local_hit("offline-window", 60)[0] == 2
    clock.value += 60
    assert rate_limit._local_hit("offline-window", 60)[0] == 1


def test_redis_atomic_concurrent_admission_and_expiry(monkeypatch):
    url = os.getenv("DRAFTWORK_TEST_RATE_LIMIT_REDIS_URL")
    if not url:
        pytest.skip("requires the isolated Redis counter test connection")
    monkeypatch.setattr(config, "RATE_LIMIT_REDIS_URL", url)
    monkeypatch.setattr(config, "RATE_LIMIT_PREFIX", f"draftwork-rate-test:{uuid4().hex}")

    async def verify():
        redis = await rate_limit._client()
        try:
            assert await redis.ping()
            now, _ = await redis.time()
            if now % 60 >= 58:
                await asyncio.sleep(60 - now % 60)
            decisions = await asyncio.gather(*(
                rate_limit.evaluate("account", "POST", "/api/v1/documents", "fixture")
                for _ in range(config.RATE_LIMIT_UPLOAD_PER_MINUTE + 8)
            ))
            assert not any(decision.unavailable for decision in decisions)
            assert sum(not decision.blocked for decision in decisions) == config.RATE_LIMIT_UPLOAD_PER_MINUTE
            minute, _ = await rate_limit._redis_hit(f"{config.RATE_LIMIT_PREFIX}:upload:60:fixture", 60)
            assert minute == len(decisions) + 1
            key = f"{config.RATE_LIMIT_PREFIX}:expiry"
            _, ttl_ms = await rate_limit._redis_hit(key, 1)
            await asyncio.sleep(ttl_ms / 1000 + 0.05)
            reset, _ = await rate_limit._redis_hit(key, 1)
            assert reset == 1
        finally:
            await redis.aclose()

    asyncio.run(verify())


def test_celery_and_rate_limiter_use_separate_keys_in_redis_db_zero(monkeypatch):
    from kombu import Connection
    from redis import Redis

    url = os.getenv("DRAFTWORK_TEST_RATE_LIMIT_REDIS_URL")
    if not url:
        pytest.skip("requires the isolated Redis counter test connection")
    parsed = urlsplit(url)
    db_zero = parsed._replace(path="/0").geturl()
    nonce = uuid4().hex
    celery_prefix = f"draftwork-test:celery:{nonce}:"
    limiter_prefix = f"draftwork-test:limits:{nonce}"
    monkeypatch.setattr(config, "CELERY_REDIS_KEY_PREFIX", celery_prefix)
    monkeypatch.setattr(config, "RATE_LIMIT_REDIS_URL", db_zero)
    monkeypatch.setattr(config, "RATE_LIMIT_PREFIX", limiter_prefix)
    counter = f"{limiter_prefix}:fixture"

    async def hit_counter():
        try:
            assert (await rate_limit._redis_hit(counter, 30))[0] == 1
        finally:
            await (await rate_limit._client()).aclose()

    with Redis.from_url(db_zero) as raw, Connection(
        db_zero, transport_options={"global_keyprefix": celery_prefix},
    ) as broker:
        with broker.SimpleQueue(nonce) as queue:
            queue.put("offline fixture", serializer="json")
            asyncio.run(hit_counter())
            assert raw.llen(config.broker_key(nonce)) == 1
            assert not raw.exists(nonce)
            msg = queue.get(block=False)
            assert msg.payload == "offline fixture"
            assert raw.hlen(config.broker_key("unacked")) == 1
            msg.ack()
            assert raw.hlen(config.broker_key("unacked")) == 0


def test_untrusted_proxy_cannot_forge_another_counter(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PUBLIC_PER_MINUTE", 1)
    app = _client_for("enforce", FakeCounter()).app
    client = TestClient(ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1"),
                        client=("203.0.113.9", 1234))
    assert client.get("/api/v1/auth/config", headers={"X-Forwarded-For": "192.0.2.1"}).status_code == 200
    assert client.get("/api/v1/auth/config", headers={"X-Forwarded-For": "192.0.2.2"}).status_code == 429


def test_enforced_export_skips_operation_and_bounds_sanitized_security_logs(monkeypatch, caplog):
    monkeypatch.setattr(config, "RATE_LIMIT_EXPORT_PER_MINUTE", 1)
    clock = SimpleNamespace(value=100.0)
    monkeypatch.setattr(rate_limit, "time", SimpleNamespace(monotonic=lambda: clock.value))
    protected_calls = []
    rejected = []
    monkeypatch.setattr(rate_limit, "increment", lambda name, **_: rejected.append(name))
    rate_limit.set_test_counter(FakeCounter())

    async def export(scope, receive, send):
        protected_calls.append(True)
        await PlainTextResponse("ok")(scope, receive, send)

    middleware = rate_limit.RateLimitMiddleware(export, key_scope="account")

    async def app(scope, receive, send):
        scope["state"] = {"clerk_user_id": "private-clerk-user", "request_id": "private-request-token"}
        await middleware(scope, receive, send)

    headers = {"Authorization": "Bearer private-bearer", "X-Request-ID": "private-request-token"}
    client = TestClient(app, client=("203.0.113.9", 1234))
    url = "/api/v1/exams/private-exam/export/pdf?token=private-query"
    assert client.post(url, headers=headers).status_code == 200
    for _ in range(6):
        assert client.post(url, headers=headers).status_code == 429
    clock.value += rate_limit._SECURITY_LOG_INTERVAL_SECONDS
    assert client.post(url, headers=headers).status_code == 429
    logs = [r for r in caplog.records if getattr(r, "event", "") == "api_rate_limit_rejected"]
    assert len(logs) == 2
    assert len(protected_calls) == 1
    assert rejected.count("genexam_rate_limit_blocked") == 7
    entry = json.loads(JsonFormatter(sensitive_diagnostics=False).format(logs[-1]))
    assert entry["endpoint"] == "/api/v1/exams/{id}/export/pdf"
    assert entry["rate_limit_count"] == 8
    assert entry["rate_limit_limit"] == 1
    assert entry["rate_limit_suppressed"] == 5
    assert entry["rate_limit_decision"] == "reject_limit"
    assert entry["account_id_hash"] and entry["ip_id_hash"] and entry["request_id"]
    assert "private-" not in str(entry) and "203.0.113.9" not in str(entry)


def test_middleware_order_places_ip_before_session_and_account_after():
    from app.api.main import app

    entries = [
        (middleware.cls.__name__, middleware.kwargs.get("key_scope"))
        for middleware in app.user_middleware
    ]
    ip_index = entries.index(("RateLimitMiddleware", "ip"))
    account_index = entries.index(("RateLimitMiddleware", "account"))
    session_index = next(
        index for index, (name, _) in enumerate(entries) if name == "SessionMiddleware"
    )
    assert ip_index < session_index < account_index


def test_real_app_blocks_public_config_before_authentication(monkeypatch):
    from app.api.main import app as real_app

    monkeypatch.setattr(config, "RATE_LIMIT_MODE", "enforce")
    rate_limit.set_test_counter(FakeCounter(always=10**9))
    response = TestClient(real_app).get(
        "/api/v1/auth/config", headers={"Origin": config.CORS_ALLOW_ORIGINS[0]},
    )
    assert response.status_code == 429
    assert response.headers["X-RateLimit-Policy"] == "public_config"
    assert response.headers["Access-Control-Allow-Origin"] == config.CORS_ALLOW_ORIGINS[0]
    assert response.headers["Access-Control-Expose-Headers"] == "Retry-After"


def test_off_mode_disables_the_limiter(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_MODE", "off")
    client = _client_for("off", FakeCounter(always=10**9))
    assert client.get("/api/v1/auth/config").status_code == 200
