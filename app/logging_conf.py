from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone

from app.privacy import redact_paths

# ---------------------------------------------------------------------------
# Centralized logging configuration for the whole application.
#
# Log format:
#   2026-08-01 15:42:18 | INFO | Request=abc123 | PARSER | Starting LlamaParse...
#
# Every logger obtained via get_logger("COMPONENT") automatically emits the
# request/document id (from the context variable) and its component name.
# ---------------------------------------------------------------------------

_REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)
_JOB_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("job_id", default="-")
_DOCUMENT_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "document_id", default="-"
)
_LLM_ATTRIBUTION_VAR: contextvars.ContextVar[dict[str, object]] = contextvars.ContextVar(
    "llm_attribution", default={}
)

class RequestContextFilter(logging.Filter):
    """Attach the request id and component name to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = getattr(record, "request_id", None) or _REQUEST_ID_VAR.get()
        record.component = getattr(record, "component", None) or record.name
        record.job_id = getattr(record, "job_id", None) or _JOB_ID_VAR.get()
        record.document_id = (
            getattr(record, "document_id", None) or _DOCUMENT_ID_VAR.get()
        )
        return True


_SECRET_RE = re.compile(
    r"(?i)(authorization|api[_-]?key|password|secret|token|cookie)"
    r"(\s*[=:]\s*)(?:bearer\s+)?([^\s,;]+)"
)
_URL_PASSWORD_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^:/\s]+:)([^@/\s]+)(@)")


class JsonFormatter(logging.Formatter):
    def __init__(self, *, sensitive_diagnostics: bool = True) -> None:
        super().__init__()
        self.sensitive_diagnostics = sensitive_diagnostics

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "event": getattr(record, "event", "log"),
            "request_id": getattr(record, "request_id", "-"),
        }
        if self.sensitive_diagnostics:
            message = _SECRET_RE.sub(r"\1\2[REDACTED]", record.getMessage())
            payload["message"] = redact_paths(_URL_PASSWORD_RE.sub(r"\1[REDACTED]\3", message))
        else:
            # Free-form messages can include source text, filenames, or provider
            # response bodies. Keep a code location and structured fields instead.
            payload["location"] = f"{record.module}:{record.lineno}"
        job_id = getattr(record, "job_id", "-")
        document_id = getattr(record, "document_id", "-")
        if job_id != "-":
            payload["job_id"] = job_id
        if document_id != "-":
            payload["document_id"] = document_id
        for key in (
            "stage", "duration_ms", "provider", "model", "input_tokens",
            "output_tokens", "total_tokens", "status_code", "operation",
            "agent_role", "provider_request_id", "retry_count",
            "error_category", "provider_error_code", "retry_after_seconds",
            "candidate_count", "context_component_chars", "approx_prompt_tokens",
            "account_id_hash", "ip_id_hash", "rate_limit_scope", "rate_limit_rule",
            "rate_limit_limit", "rate_limit_count", "rate_limit_decision", "rate_limit_suppressed",
        ):
            value = getattr(record, key, None)
            if value is not None and (self.sensitive_diagnostics or (
                key not in {"provider_error_code", "provider_request_id"}
                and isinstance(value, (str, int, float))
                and (not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,80}", value))
            )):
                payload[key] = redact_paths(value) if isinstance(value, str) else value
        if payload["event"] == "api_rate_limit_rejected":
            payload["endpoint"] = record.endpoint
            payload.setdefault("account_id_hash", None)
            payload.setdefault("rate_limit_count", None)
        if record.exc_info:
            payload["exception_type"] = record.exc_info[0].__name__
        if record.exc_info and self.sensitive_diagnostics:
            try:
                exc_message = str(record.exc_info[1] or "")
                trace = "".join(traceback.format_exception(*record.exc_info))
                payload["exception_message"] = redact_paths(_URL_PASSWORD_RE.sub(
                    r"\1[REDACTED]\3",
                    _SECRET_RE.sub(r"\1\2[REDACTED]", exc_message),
                ))[:2000]
                payload["traceback"] = redact_paths(_URL_PASSWORD_RE.sub(
                    r"\1[REDACTED]\3",
                    _SECRET_RE.sub(r"\1\2[REDACTED]", trace),
                ))[-4000:]
            except Exception:
                # Logging must never raise while describing a failure.
                pass
        return json.dumps(payload, ensure_ascii=False, default=str)


_configured = False


def configure_logging(level: str | int = "INFO") -> None:
    from app import config

    global _configured
    if _configured:
        return

    numeric_level = (
        getattr(logging, str(level).upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )
    root = logging.getLogger()
    root.setLevel(numeric_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    handler.setFormatter(JsonFormatter(sensitive_diagnostics=config.SENSITIVE_DIAGNOSTICS))
    handler.addFilter(RequestContextFilter())

    root.handlers.clear()
    root.addHandler(handler)
    if not config.SENSITIVE_DIAGNOSTICS:
        for name in ("uvicorn", "uvicorn.access", "celery", "celery.task"):
            component = logging.getLogger(name)
            component.handlers.clear()
            component.propagate = True
    _configured = True


def get_logger(component: str) -> logging.Logger:
    """Return a logger bound to a component name (e.g. 'PARSER', 'RETRIEVAL')."""
    return logging.getLogger(component)


def set_request_id(request_id: str) -> None:
    _REQUEST_ID_VAR.set(request_id)


def set_job_context(job_id: str, document_id: str = "-", exam_id: str | None = None) -> None:
    _JOB_ID_VAR.set(job_id)
    _DOCUMENT_ID_VAR.set(document_id)
    _LLM_ATTRIBUTION_VAR.set({"exam_id": exam_id} if exam_id is not None else {})


def current_job_id() -> str | None:
    value = _JOB_ID_VAR.get()
    return None if value == "-" else value


def current_llm_attribution() -> dict[str, object]:
    return dict(_LLM_ATTRIBUTION_VAR.get() or {})


def set_llm_attribution(**values: object) -> None:
    _LLM_ATTRIBUTION_VAR.set({
        **current_llm_attribution(),
        **{key: value for key, value in values.items() if value is not None},
    })


@contextmanager
def llm_attribution(**values: object):
    """Attach durable request attribution to calls in this execution context."""
    merged = {**current_llm_attribution(), **{
        key: value for key, value in values.items() if value is not None
    }}
    token = _LLM_ATTRIBUTION_VAR.set(merged)
    try:
        yield
    finally:
        _LLM_ATTRIBUTION_VAR.reset(token)
