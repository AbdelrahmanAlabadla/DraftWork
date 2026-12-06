"""Distributed API rate limiting backed by the existing Redis instance.

Two ASGI middlewares are registered by ``app.api.main``:

* :class:`RateLimitMiddleware` with ``key_scope="ip"`` runs before
  ``SessionMiddleware`` so unauthenticated and expensive paths are capped
  before Clerk token verification or database work.
* The same class with ``key_scope="account"`` runs inside ``SessionMiddleware``
  so limits follow the authenticated account rather than the network.

Counters are fixed windows stored in Redis and incremented atomically by a Lua
script that reads Redis ``TIME``, so several API instances share one budget and
instance clock skew cannot split a window. Modes: ``off``, ``shadow`` (evaluate
and log, never block) and ``enforce``.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app import config
from app.api import security_events
from app.logging_conf import get_logger
from app.metrics import increment

logger = get_logger("RATE_LIMIT")

_LUA_SCRIPT = """
local now = redis.call('TIME')
local t = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
local window = tonumber(ARGV[1])
local bucket = math.floor(t / window)
local key = KEYS[1] .. ':' .. bucket
local count = redis.call('INCR', key)
if count == 1 then redis.call('PEXPIRE', key, window) end
return {count, window - (t % window)}
"""

# Administrator surfaces never receive additional rate limits.
_EXEMPT_PREFIXES = (
    "/api/v1/evaluation",
    "/api/v1/evaluation/benchmarks",
    "/api/v1/eval-summary",
    "/api/v1/api/eval-summary",
    "/api/eval-summary",
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
)

_EXPORT_PATH = re.compile(r"^/api/v1/exams/[^/]+/export/(pdf|docx)/?$")
_JOB_PATH = re.compile(r"^/api/v1/jobs/[^/]+/?$")
_DOCUMENT_PATH = re.compile(r"^/api/v1/documents/?$|^/api/v1/documents/[^/]+/?$")
_EXAM_PATH = re.compile(
    r"^/api/v1/exams/[^/]+/?(audit-events|usage|document-ir)?/?$"
)
_MY_EXAMS_PATH = re.compile(r"^/api/v1/me/exams/?$")
_ACCOUNT_PATH = re.compile(
    r"^/api/v1/(me|me/confirmations|auth/claim|auth/logout|auth/session/reset)/?$"
)
_PUBLIC_CONFIG_PATH = re.compile(r"^/api/v1/auth/config/?$")
_METRICS_PATH = re.compile(r"^/metrics/?$")
_WEBHOOK_PATH = re.compile(r"^/webhooks/clerk/?$")
_UPLOAD_PATH = re.compile(r"^/api/v1/documents/?$")


@dataclass(frozen=True)
class Rule:
    """One rate-limit rule: matching request paths and their windows."""

    name: str
    methods: frozenset[str]
    matcher: Any
    key: str  # "account" or "ip"
    windows: tuple[tuple[int, int], ...]  # (limit, window seconds)
    fail: str = "open"  # "open" or "closed"
    fallback_multiplier: int = 2


def _rules() -> tuple[Rule, ...]:
    return (
        Rule(
            "upload", frozenset({"POST"}), _UPLOAD_PATH, "account",
            ((config.RATE_LIMIT_UPLOAD_PER_MINUTE, 60),
             (config.RATE_LIMIT_UPLOAD_PER_HOUR, 3600)),
            fail="closed",
        ),
        Rule(
            "upload_ip", frozenset({"POST"}), _UPLOAD_PATH, "ip",
            ((config.RATE_LIMIT_UPLOAD_IP_PER_HOUR, 3600),),
            fail="closed",
        ),
        Rule(
            "export", frozenset({"POST"}), _EXPORT_PATH, "account",
            ((config.RATE_LIMIT_EXPORT_PER_MINUTE, 60),),
            fail="closed",
        ),
        Rule(
            "export_ip", frozenset({"POST"}), _EXPORT_PATH, "ip",
            ((config.RATE_LIMIT_EXPORT_IP_PER_MINUTE, 60),),
            fail="closed",
        ),
        Rule(
            "generation_ip", frozenset({"POST"}),
            re.compile(r"^/api/v1/documents/[^/]+/exam-jobs/?$"), "ip",
            ((30, 60),),
            fail="closed",
        ),
        Rule(
            "polling", frozenset({"GET"}), _JOB_PATH, "account",
            ((config.RATE_LIMIT_POLLING_PER_MINUTE, 60),),
        ),
        Rule(
            "polling_ip", frozenset({"GET"}), _JOB_PATH, "ip",
            ((config.RATE_LIMIT_POLLING_IP_PER_MINUTE, 60),),
        ),
        Rule(
            "retrieval", frozenset({"GET"}),
            (_DOCUMENT_PATH, _EXAM_PATH, _MY_EXAMS_PATH), "account",
            ((config.RATE_LIMIT_RETRIEVAL_PER_MINUTE, 60),),
        ),
        Rule(
            "retrieval_ip", frozenset({"GET"}),
            (_DOCUMENT_PATH, _EXAM_PATH, _MY_EXAMS_PATH), "ip",
            ((config.RATE_LIMIT_RETRIEVAL_IP_PER_MINUTE, 60),),
        ),
        Rule(
            "account", frozenset({"GET", "POST"}), _ACCOUNT_PATH, "account",
            ((config.RATE_LIMIT_ACCOUNT_PER_MINUTE, 60),),
        ),
        Rule(
            "public_config", frozenset({"GET"}), _PUBLIC_CONFIG_PATH, "ip",
            ((config.RATE_LIMIT_PUBLIC_PER_MINUTE, 60),),
        ),
        Rule(
            "metrics", frozenset({"GET"}), _METRICS_PATH, "ip",
            ((config.RATE_LIMIT_PUBLIC_PER_MINUTE, 60),),
        ),
        Rule(
            "webhook", frozenset({"POST"}), _WEBHOOK_PATH, "ip",
            ((config.RATE_LIMIT_WEBHOOK_PER_MINUTE, 60),),
        ),
    )


def _matches(rule: Rule, method: str, path: str) -> bool:
    if method not in rule.methods:
        return False
    matchers = rule.matcher if isinstance(rule.matcher, tuple) else (rule.matcher,)
    return any(matcher.fullmatch(path) for matcher in matchers)


def _exempt(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + "/")
               for prefix in _EXEMPT_PREFIXES)


class RateLimiterUnavailable(RuntimeError):
    """Redis could not answer a limiter request."""


# --- Redis client -----------------------------------------------------------

_redis_client: Any = None
_redis_loop: Any = None
_unavailable_until: float = 0.0
_test_counter: Any = None


def set_test_counter(counter: Any) -> None:
    """Install a fake counter for offline tests (``None`` restores Redis)."""
    global _test_counter
    _test_counter = counter


async def _client() -> Any:
    global _redis_client, _redis_loop
    loop = asyncio.get_running_loop()
    if _redis_client is None or _redis_loop is not loop:
        from redis.asyncio import Redis

        _redis_client = Redis.from_url(
            config.RATE_LIMIT_REDIS_URL,
            socket_timeout=config.REDIS_TIMEOUT_SECONDS,
            socket_connect_timeout=config.REDIS_TIMEOUT_SECONDS,
            decode_responses=True,
        )
        _redis_loop = loop
    return _redis_client


async def _redis_hit(key: str, window_seconds: int) -> tuple[int, int]:
    global _unavailable_until
    if time.monotonic() < _unavailable_until:
        raise RateLimiterUnavailable("circuit open")
    try:
        client = await _client()
        count, pttl = await client.eval(
            _LUA_SCRIPT, 1, key, int(window_seconds * 1000)
        )
        return int(count), int(pttl)
    except Exception as exc:  # noqa: BLE001 - any transport/protocol failure
        _unavailable_until = time.monotonic() + config.RATE_LIMIT_CIRCUIT_SECONDS
        increment("genexam_rate_limit_redis_failures", error=type(exc).__name__)
        raise RateLimiterUnavailable("Redis rate-limit counter unavailable") from None


async def _hit(key: str, window_seconds: int) -> tuple[int, int]:
    if _test_counter is not None:
        return await _test_counter.hit(key, window_seconds)
    return await _redis_hit(key, window_seconds)


# --- Local fallback (bounded, per process) ---------------------------------

_local_counters: dict[str, tuple[float, int]] = {}
_LOCAL_LIMIT = 5000


def _local_hit(key: str, window_seconds: int) -> tuple[int, int]:
    """Bounded per-process fallback used only when Redis is unavailable."""
    now = time.monotonic()
    if len(_local_counters) > _LOCAL_LIMIT:
        for stale in [k for k, (expiry, _) in _local_counters.items() if expiry <= now]:
            _local_counters.pop(stale, None)
        if len(_local_counters) > _LOCAL_LIMIT:
            _local_counters.clear()
    expiry, count = _local_counters.get(key, (now + window_seconds, 0))
    if expiry <= now:
        expiry, count = now + window_seconds, 0
    count += 1
    _local_counters[key] = (expiry, count)
    return count, int(max(1, expiry - now) * 1000)


# --- Subjects ---------------------------------------------------------------

def _client_ip(request: Request) -> str:
    client = request.client
    host = str(getattr(client, "host", "") or "unknown")
    try:
        address = ipaddress.ip_address(host)
        if address.version == 6:
            host = str(ipaddress.ip_network(f"{host}/64", strict=False))
    except ValueError:
        pass
    return host


def ip_subject(request: Request) -> str:
    digest = hashlib.sha256(
        (config.RATE_LIMIT_IP_PEPPER + _client_ip(request)).encode("utf-8")
    ).hexdigest()
    return digest[:24]


def account_subject(request: Request) -> str | None:
    state = request.state
    value = getattr(state, "clerk_user_id", None) or getattr(state, "user_id", None)
    return str(value) if value else None


# --- Decision ---------------------------------------------------------------

@dataclass
class Decision:
    blocked: bool = False
    unavailable: bool = False
    rule: str = ""
    retry_after: int = 0
    limit: int = 0
    count: int | None = None


async def _evaluate_rule(rule: Rule, subject: str) -> Decision:
    for limit, window in rule.windows:
        key = f"{config.RATE_LIMIT_PREFIX}:{rule.name}:{window}:{subject}"
        try:
            count, pttl = await _hit(key, window)
        except RateLimiterUnavailable:
            if rule.fail == "closed":
                return Decision(blocked=True, unavailable=True, rule=rule.name,
                                retry_after=30, limit=limit)
            # Reads fail open with a bounded local fallback so a Redis outage
            # cannot break polling or hide an active job.
            count, pttl = _local_hit(key, window)
            increment("genexam_rate_limit_degraded", rule=rule.name)
            if count <= limit * rule.fallback_multiplier:
                continue
        if count > limit:
            retry_after = max(1, math.ceil(pttl / 1000)) if pttl > 0 else window
            return Decision(blocked=True, rule=rule.name, retry_after=retry_after,
                            limit=limit, count=count)
    return Decision()


async def evaluate(key_scope: str, method: str, path: str, subject: str) -> Decision:
    """Evaluate every matching rule; the first exceeded window decides."""
    for rule in _rules():
        if rule.key != key_scope or not _matches(rule, method, path):
            continue
        decision = await _evaluate_rule(rule, subject)
        if decision.blocked:
            return decision
    return Decision()


# --- Responses --------------------------------------------------------------

def _rate_limit_endpoint(path: str) -> str:
    path = path.rstrip("/")
    for resource in ("documents", "exams", "jobs"):
        prefix = f"/api/v1/{resource}/"
        if path.startswith(prefix):
            _, _, suffix = path[len(prefix):].partition("/")
            return prefix + "{id}" + (f"/{suffix}" if suffix else "")
    return path


# Bound log lines per rule across subjects, including rotating IPs. The exact
# rejection metric is incremented for each decision, including coalesced logs.
_security_log_windows: dict[tuple[str, str, str], tuple[float, int]] = {}
_SECURITY_LOG_INTERVAL_SECONDS = 10


def _log_rejection(request: Request, scope: str, decision: Decision, endpoint: str) -> None:
    outcome = "reject_unavailable" if decision.unavailable else "reject_limit"
    key = (scope, decision.rule, outcome)
    now = time.monotonic()
    opened, suppressed = _security_log_windows.get(key, (float("-inf"), 0))
    if now - opened < _SECURITY_LOG_INTERVAL_SECONDS:
        _security_log_windows[key] = (opened, suppressed + 1)
        return
    _security_log_windows[key] = (now, 0)
    account = account_subject(request)
    account_id = hmac.new(
        config.RATE_LIMIT_IP_PEPPER.encode(), f"account:{account}".encode(), hashlib.sha256,
    ).hexdigest()[:24] if account else None
    request_id = getattr(request.state, "request_id", "-")
    if request_id == request.headers.get("X-Request-ID"):
        request_id = hmac.new(
            config.RATE_LIMIT_IP_PEPPER.encode(), f"request:{request_id}".encode(), hashlib.sha256,
        ).hexdigest()[:24]
    logger.warning("API rate limit rejection", extra={
        "event": "api_rate_limit_rejected",
        "request_id": request_id,
        "operation": request.method,
        "endpoint": endpoint,
        "account_id_hash": account_id,
        "ip_id_hash": ip_subject(request),
        "rate_limit_scope": scope,
        "rate_limit_rule": decision.rule,
        "rate_limit_limit": decision.limit,
        "rate_limit_count": decision.count,
        "retry_after_seconds": decision.retry_after,
        "rate_limit_decision": outcome,
        "rate_limit_suppressed": suppressed,
        "status_code": 503 if decision.unavailable else 429,
    })


def _blocked_response(decision: Decision) -> JSONResponse:
    if decision.unavailable:
        return JSONResponse(
            {"detail": "rate_limiter_unavailable"},
            status_code=503,
            headers={"Retry-After": str(decision.retry_after),
                     "X-RateLimit-Policy": decision.rule},
        )
    return JSONResponse(
        {"detail": "rate_limited", "retry_after_seconds": decision.retry_after},
        status_code=429,
        headers={
            "Retry-After": str(decision.retry_after),
            "RateLimit-Limit": str(decision.limit),
            "RateLimit-Remaining": "0",
            "RateLimit-Reset": str(decision.retry_after),
            "X-RateLimit-Policy": decision.rule,
        },
    )


class RateLimitMiddleware:
    """ASGI middleware enforcing one key scope (``ip`` or ``account``)."""

    def __init__(self, app: ASGIApp, *, key_scope: str) -> None:
        self.app = app
        self.key_scope = key_scope

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or config.RATE_LIMIT_MODE == "off":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "")
        if method == "OPTIONS" or _exempt(path):
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive=receive)
        subject = (
            ip_subject(request) if self.key_scope == "ip"
            else account_subject(request)
        )
        if not subject:
            await self.app(scope, receive, send)
            return
        decision = await evaluate(self.key_scope, method, path, subject)
        if not decision.blocked:
            await self.app(scope, receive, send)
            return
        if config.RATE_LIMIT_MODE == "shadow":
            label = "unavailable" if decision.unavailable else "blocked"
            increment("genexam_rate_limit_shadow", rule=decision.rule, reason=label)
            logger.warning(
                "Rate limit would block | scope=%s | rule=%s | reason=%s | path=%s",
                self.key_scope, decision.rule, label, path,
            )
            await self.app(scope, receive, send)
            return
        increment("genexam_rate_limit_blocked", rule=decision.rule,
                  scope=self.key_scope,
                  reason="unavailable" if decision.unavailable else "limit")
        endpoint = _rate_limit_endpoint(path)
        request.state.rate_limit_endpoint = endpoint
        if not decision.unavailable:
            security_events.record(request, "api_rate_limited")
        _log_rejection(request, self.key_scope, decision, endpoint)
        await _blocked_response(decision)(scope, receive, send)
