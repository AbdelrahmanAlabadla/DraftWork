from __future__ import annotations

import socket
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from billiard.exceptions import SoftTimeLimitExceeded
from celery import Task
from psycopg import InterfaceError, OperationalError

from app import config
from app.cleanup import _delete_pipeline_artifacts
from app.api import evaluation_store, repositories
from app.deadlines import DeadlineExceeded, deadline
from app.file_storage import get_file_storage
from app.file_validation import InvalidPdfError, validate_pdf
from app.jobs.celery_app import celery_app
from app.cleanup import run_cleanup
from app.logging_conf import get_logger, set_job_context, set_request_id
from app.offline.pipeline import PipelineCancelled, SourceIntegrityError, run_pipeline
from app.offline.parser import ParserError
from app.offline.chunk_store import ChunkStore
from app.offline.structure_store import build_structure_payload
from app.online.exam_builder import (
    UnsupportedExamRequestError, generate_exams, immutable_exam_request, request_fingerprint,
)
from app.online.assessment_catalog import CatalogBatchIncompleteError, CatalogCompilationCancelled
from app.online.eval_stats import summarize_pipeline_outcomes
from app.metrics import increment, observe
from app.online.diagnostics import record_optional_failure


logger = get_logger("WORKER")


def _section_question_count(section: Any) -> int:
    if isinstance(section, dict):
        return len(section.get("items") or [])
    return len(section or []) if isinstance(section, list) else 0


def _question_shortage_warnings(
    result: dict[str, Any], tasks: list[tuple[str, int]], num_models: int
) -> list[dict[str, Any]]:
    lifecycle = result.get("slot_lifecycle") or {}
    generated: dict[str, int] = {}
    for record in lifecycle.values():
        if record.get("terminal_status") == "finalized":
            qtype = str(record.get("question_type") or "")
            generated[qtype] = generated.get(qtype, 0) + 1
    if not lifecycle:
        for exam in result.get("exams") or []:
            for qtype, section in (exam.get("questions") or {}).items():
                generated[qtype] = generated.get(qtype, 0) + _section_question_count(section)
    warnings: list[dict[str, Any]] = []
    missing_ids = [str(value) for value in result.get("missing_slot_ids") or []]
    invalid_ids = [str(value) for value in result.get("invalid_slot_ids") or []]
    planning_issues = {
        issue.get("question_type"): issue for issue in result.get("planning_issues") or []
        if isinstance(issue, dict)
    }
    for qtype, count_per_model in tasks:
        requested = int(count_per_model) * int(num_models)
        produced = int(generated.get(qtype, 0))
        if produced >= requested:
            continue
        missing = requested - produced
        warning = {
            "type": "question_shortage",
            "question_type": qtype,
            "requested_count": requested,
            "generated_count": produced,
            "missing_count": missing,
            "requested": requested,
            "generated": produced,
            "missing": missing,
            "reason": "missing_questions",
        }
        slot_ids = [
            slot_id for slot_id in [*missing_ids, *invalid_ids]
            if f"_{qtype}_" in slot_id
        ]
        if slot_ids:
            warning["missing_slot_ids"] = slot_ids
        if issue := planning_issues.get(qtype):
            supported = int(issue["supported_count"]) * int(num_models)
            warning["catalog_supported_count"] = supported
            warning["catalog_shortage_count"] = requested - supported
            warning["catalog_shortage_reason"] = issue.get("reason")
        warnings.append(warning)
    return warnings


def _assert_persisted_exam_integrity(result: dict[str, Any]) -> None:
    """Refuse to persist a payload that disagrees with finalized lifecycle state."""
    lifecycle = result.get("slot_lifecycle") or {}
    if not lifecycle:
        # Saved legacy jobs may predate lifecycle state. Their existing payload
        # contract remains readable; all current graph runs provide lifecycle.
        return
    from app.online.lifecycle import accepted_slot_ids

    authoritative = accepted_slot_ids(lifecycle)
    public = {
        str(item.get("slot_id") or "")
        for exam in result.get("exams") or []
        for section in (exam.get("questions") or {}).values()
        for item in (
            section.get("items") if isinstance(section, dict) else section
        ) or []
        if item.get("slot_id")
    }
    if public != authoritative:
        raise RuntimeError(
            "Exam persistence integrity failure: payload question slots do not "
            "match authoritative finalized slots "
            f"(payload_only={sorted(public - authoritative)}, "
            f"finalized_only={sorted(authoritative - public)})."
        )


def _accepted_question_count(result: dict[str, Any]) -> int:
    quality = result.get("quality_summary") or {}
    return int(quality.get("accepted") or quality.get("valid") or 0)


def _difficulty_fallback_warnings(result: dict[str, Any]) -> list[dict[str, Any]]:
    identities = result.get("semantic_identities") or []
    lifecycle = result.get("slot_lifecycle") or {}
    finalized_slots = {
        str(slot_id) for slot_id, record in lifecycle.items()
        if record.get("terminal_status") == "finalized"
    }
    finalized = [
        row for row in identities
        if not finalized_slots or str(row.get("slot_id") or "") in finalized_slots
    ]
    fallbacks = [row for row in finalized if row.get("difficulty_fallback_reason")]
    if not fallbacks:
        return []
    requested_levels = {
        str(row.get("requested_difficulty") or "") for row in fallbacks
        if row.get("requested_difficulty") in {"easy", "medium", "hard"}
    }
    if len(requested_levels) != 1:
        return []
    requested_level = next(iter(requested_levels))
    counts: dict[str, int] = {}
    for row in finalized:
        level = str(row.get("actual_difficulty") or row.get("difficulty") or "unknown")
        counts[level] = counts.get(level, 0) + 1
    matched = counts.get(requested_level, 0)
    substitutions = {level: count for level, count in counts.items()
                     if level != requested_level and count}
    return [{
        "type": "difficulty_fallback",
        "requested_difficulty": requested_level,
        f"{requested_level}_count": matched,
        "actual_difficulty_counts": counts,
        "fallback_counts": substitutions,
        "reason": "difficulty_substitution",
    }]


class TrackedJobTask(Task):
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        if args:
            try:
                job = repositories.get_job(str(args[0]))
                generation = getattr(self.request, "claim_generation", None)
                if job and job["status"] == "running" and generation is not None:
                    repositories.fail_job(
                        str(args[0]),
                        _error_code(exc),
                        _public_error_message(exc, "Background job"),
                        claim_generation=int(generation),
                    )
                    _record_terminal_evaluation(
                        str(args[0]),
                        status="failed",
                        error_code=_error_code(exc),
                        error_message=_public_error_message(exc, "Background job"),
                    )
            except Exception:
                logger.exception("Could not persist task failure | task_id=%s", task_id)
        super().on_failure(exc, task_id, args, kwargs, einfo)


def _worker_id(task: Task) -> str:
    return str(getattr(task.request, "hostname", None) or socket.gethostname())


def _error_code(exc: BaseException) -> str:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, SoftTimeLimitExceeded)):
            return "TIMEOUT"
        if isinstance(current, CatalogBatchIncompleteError) and current.insufficiencies:
            return "CATALOG_INSUFFICIENT"
        if isinstance(current, ParserError) and str(current).startswith(
            "Invalid LlamaParse JSON:"
        ):
            return "PARSER_RESPONSE_INVALID"
        name = type(current).__name__.lower()
        if name.startswith("deepseek") or "connection" in name or "network" in name:
            return "PROVIDER_UNAVAILABLE"
        current = current.__cause__ or current.__context__
    return "GENERATION_FAILED"


def _is_retryable_generation_error(exc: BaseException) -> bool:
    """Retry only transport/service failures, never deterministic data defects."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (OperationalError, InterfaceError)):
            return True
        current = current.__cause__ or current.__context__
    return _error_code(exc) in {"TIMEOUT", "PROVIDER_UNAVAILABLE"}


def _complete_generation_with_transient_retry(*args, **kwargs) -> bool:
    """Retry the final idempotent transaction without rerunning paid stages."""
    for attempt in range(3):
        try:
            return repositories.complete_generation_job(*args, **kwargs)
        except (OperationalError, InterfaceError):
            if attempt == 2:
                raise
            time.sleep(1 << attempt)
    raise AssertionError("unreachable")


def _record_terminal_evaluation(
    job_id: str,
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
    duration_ms: int | None = None,
) -> None:
    """Persist a failed or cancelled run so evaluation reliability is measurable.

    This is deliberately best-effort: telemetry must never change the outcome of
    a generation job or mask its original error.
    """
    try:
        job = repositories.get_job(job_id)
        if not job or job.get("type") != "exam_generation":
            return
        request_data = dict(job.get("request_data") or {})
        exam_id = str(request_data.get("exam_id") or "") or str(
            repositories.get_exam_id_for_job(job_id) or ""
        )
        if not exam_id:
            return
        tasks = [tuple(item) for item in request_data.get("tasks") or []]
        per_model = sum(int(count) for _qtype, count in tasks)
        evaluation_store.save_terminal_failure(
            exam_id=exam_id,
            models_count=int(request_data.get("num_models") or 1),
            questions_requested_per_model=per_model,
            status=status,
            job_id=job_id,
            duration_ms=duration_ms,
            failure_code=error_code,
            failure_message=error_message,
            benchmark_id=request_data.get("benchmark_id"),
            require_job=True,
        )
    except Exception as exc:
        logger.warning(
            "Terminal evaluation telemetry was not saved | job_id=%s | error=%s: %s",
            job_id,
            type(exc).__name__,
            exc,
        )


def _public_error_message(exc: BaseException, operation: str) -> str:
    if isinstance(exc, UnsupportedExamRequestError):
        return str(exc)
    code = _error_code(exc)
    if code == "CATALOG_INSUFFICIENT" and isinstance(exc, CatalogBatchIncompleteError):
        return ("Assessment Catalog could not cover the requested exam: " + "; ".join(exc.insufficiencies))[:500]
    if code == "TIMEOUT":
        return f"{operation} timed out"
    if code == "PROVIDER_UNAVAILABLE":
        return "The configured AI provider is temporarily unavailable"
    if code == "PARSER_RESPONSE_INVALID":
        current: BaseException | None = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            message = str(current)
            prefix = "Invalid LlamaParse JSON:"
            if message.startswith(prefix):
                reason = message[len(prefix):].strip()
                return f"Document parser response was invalid: {reason}"[:500]
            current = current.__cause__ or current.__context__
        return "Document parser response was invalid"
    return f"{operation} failed"


@contextmanager
def _heartbeat(job_id: str, claim_generation: int):
    stop = threading.Event()

    def pulse() -> None:
        while not stop.wait(config.JOB_HEARTBEAT_SECONDS):
            try:
                repositories.heartbeat_job(job_id, claim_generation=claim_generation)
            except repositories.StaleJobExecution:
                stop.set()
                return
            except Exception:
                logger.exception("Job heartbeat failed | job_id=%s", job_id)

    thread = threading.Thread(target=pulse, daemon=True, name=f"heartbeat-{job_id}")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


class _CheckpointWriter:
    """Serialize and monotonically number one execution's durable events."""

    def __init__(
        self, *, job_id: str, exam_id: str, claim_generation: int,
        request_fingerprint_value: str, revision: int,
    ) -> None:
        self.job_id = job_id
        self.exam_id = exam_id
        self.claim_generation = claim_generation
        self.request_fingerprint = request_fingerprint_value
        self.revision = revision
        self._lock = threading.Lock()

    def append(self, stage: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            next_revision = self.revision + 1
            repositories.append_exam_audit_event(
                self.exam_id, job_id=self.job_id,
                claim_generation=self.claim_generation,
                checkpoint_revision=next_revision,
                request_fingerprint=self.request_fingerprint,
                stage=stage, event_type=event_type, payload=payload,
            )
            self.revision = next_revision


def _optional_checkpoint_append(
    checkpoint_writer: _CheckpointWriter, *,
    job_id: str, exam_id: str, stage: str, event_type: str,
    payload: dict[str, Any],
) -> None:
    """Append optional provenance/diagnostic events without hiding checkpoint faults."""
    try:
        checkpoint_writer.append(
            stage=stage, event_type=event_type, payload=payload,
        )
    except repositories.InvalidState:
        raise
    except Exception as exc:
        record_optional_failure(
            exc, stage=stage, component=f"{event_type}_audit",
            job_id=job_id, exam_id=exam_id, continued=True,
        )
        logger.warning(
            "optional checkpoint audit append failed; continuing | stage=%s | event=%s | error=%s: %s",
            stage, event_type, type(exc).__name__, exc, exc_info=True,
        )


@celery_app.task(
    bind=True,
    base=TrackedJobTask,
    name="genexam.ingest_document",
    max_retries=config.INGESTION_MAX_RETRIES,
    default_retry_delay=config.TASK_RETRY_DELAY_SECONDS,
    soft_time_limit=max(1, config.INGESTION_TIMEOUT_SECONDS - 10),
    time_limit=config.INGESTION_TIMEOUT_SECONDS,
)
def ingest_document(self: Task, job_id: str) -> dict[str, Any]:
    started = time.perf_counter()
    set_request_id(job_id)
    job = repositories.claim_job(job_id, _worker_id(self))
    if job is None:
        existing = repositories.get_job(job_id)
        return {"job_id": job_id, "status": (existing or {}).get("status", "missing")}

    claim_generation = int(job["claim_generation"])
    self.request.claim_generation = claim_generation
    document = repositories.get_document(str(job["document_id"]))
    if document is None:
        repositories.fail_job(job_id, "DOCUMENT_NOT_FOUND", "Document record is missing", claim_generation=claim_generation)
        return {"job_id": job_id, "status": "failed"}
    set_job_context(job_id, str(document["id"]))

    storage = get_file_storage()
    try:
        repositories.update_job_progress(job_id, "validating", 5, claim_generation=claim_generation)
        with _heartbeat(job_id, claim_generation):
            with storage.materialize(str(document["source_storage_key"])) as source_path:
                validate_pdf(source_path)
                if repositories.job_is_cancelled(job_id, claim_generation=claim_generation):
                    raise PipelineCancelled("Document processing was cancelled")
                summary = run_pipeline(
                    source_path,
                    str(document["id"]),
                    session_id=str(document["session_id"]),
                    job_id=job_id,
                    claim_generation=claim_generation,
                    file_sha256_value=str(document.get("sha256") or "") or None,
                    on_stage=lambda stage: repositories.update_job_progress(
                        job_id, stage, {
                            "extracting": 15,
                            "detecting_language": 30,
                            "detecting_headings": 40,
                            "chunking": 50,
                            "generating_titles": 75,
                        }.get(stage, 10), claim_generation=claim_generation,
                    ),
                    is_cancelled=lambda: repositories.job_is_cancelled(
                        job_id, claim_generation=claim_generation
                    ),
                )

        # Use this execution's in-memory result. The diagnostic structure file
        # is document-scoped and may be rewritten by another indexing attempt.
        structure = build_structure_payload(
            str(document["id"]), dict(summary.pop("structure_data"))
        )
        structure_key = (
            f"sessions/{document['session_id']}/documents/{document['id']}/"
            f"jobs/{job_id}/structure.json"
        )
        storage.put_json(structure_key, structure)
        if repositories.job_is_cancelled(job_id, claim_generation=claim_generation):
            raise PipelineCancelled("Document processing was cancelled")
        completed = repositories.complete_ingestion_job(
            job_id, claim_generation=claim_generation,
            structure_storage_key=structure_key, stats=summary
        )
        if completed is False:
            return {"job_id": job_id, "status": "cancelled"}
        increment("genexam_jobs", type="document_ingestion", status="completed")
        observe("genexam_job_duration_seconds", time.perf_counter() - started, type="document_ingestion")
        logger.info(
            "Ingestion job completed | job_id=%s",
            job_id,
            extra={
                "event": "job_completed",
                "stage": "completed",
                "duration_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return {"job_id": job_id, "status": "completed"}
    except PipelineCancelled:
        increment("genexam_jobs", type="document_ingestion", status="cancelled")
        return {"job_id": job_id, "status": "cancelled"}
    except InvalidPdfError as exc:
        repositories.fail_job(job_id, "INVALID_FILE", str(exc), claim_generation=claim_generation)
        increment("genexam_jobs", type="document_ingestion", status="failed")
        return {"job_id": job_id, "status": "failed"}
    except SoftTimeLimitExceeded as exc:
        repositories.fail_job(job_id, "TIMEOUT", "Document processing timed out", claim_generation=claim_generation)
        raise exc
    except repositories.StaleJobExecution:
        logger.warning("Ingestion execution fenced | job_id=%s", job_id)
        return {"job_id": job_id, "status": "superseded"}
    except Exception as exc:
        logger.error(
            "Ingestion job failed | job_id=%s | error=%s", job_id, exc,
            exc_info=True,
            extra={"event": "job_failed", "stage": "failed"},
        )
        if not isinstance(exc, SourceIntegrityError) and self.request.retries < self.max_retries:
            repositories.retry_job(job_id, _error_code(exc), _public_error_message(exc, "Document processing"), claim_generation=claim_generation)
            increment("genexam_jobs", type="document_ingestion", status="retrying")
            raise self.retry(exc=exc, countdown=15 * (2 ** self.request.retries))
        if isinstance(exc, SourceIntegrityError):
            repositories.fail_job(
                job_id, "SOURCE_INTEGRITY_FAILED", "Document processing could not preserve all source content.",
                claim_generation=claim_generation,
            )
        else:
            repositories.fail_job(job_id, _error_code(exc), _public_error_message(exc, "Document processing"), claim_generation=claim_generation)
        increment("genexam_jobs", type="document_ingestion", status="failed")
        return {"job_id": job_id, "status": "failed"}


@celery_app.task(
    bind=True,
    base=TrackedJobTask,
    name="genexam.generate_exam",
    max_retries=config.GENERATION_MAX_RETRIES,
    default_retry_delay=config.TASK_RETRY_DELAY_SECONDS,
    soft_time_limit=max(1, config.GENERATION_TIMEOUT_SECONDS - 10),
    time_limit=config.GENERATION_TIMEOUT_SECONDS,
)
def generate_exam(self: Task, job_id: str) -> dict[str, Any]:
    started = time.perf_counter()
    set_request_id(job_id)
    job = repositories.claim_job(job_id, _worker_id(self))
    if job is None:
        existing = repositories.get_job(job_id)
        return {"job_id": job_id, "status": (existing or {}).get("status", "missing")}

    claim_generation = int(job["claim_generation"])
    self.request.claim_generation = claim_generation
    request_data = dict(job.get("request_data") or {})
    exam_id = str(
        request_data.get("exam_id")
        or repositories.get_exam_id_for_job(job_id)
        or ""
    )
    if not exam_id:
        repositories.fail_job(job_id, "EXAM_NOT_FOUND", "Pre-created exam record is missing", claim_generation=claim_generation)
        _record_terminal_evaluation(
            job_id, status="failed", error_code="EXAM_NOT_FOUND",
            error_message="Pre-created exam record is missing",
        )
        return {"job_id": job_id, "status": "failed"}
    document = repositories.get_document(str(job["document_id"]))
    if document is None:
        repositories.fail_job(job_id, "DOCUMENT_NOT_FOUND", "Document record is missing", claim_generation=claim_generation)
        _record_terminal_evaluation(
            job_id, status="failed", error_code="DOCUMENT_NOT_FOUND",
            error_message="Document record is missing",
        )
        return {"job_id": job_id, "status": "failed"}
    set_job_context(job_id, str(document["id"]), exam_id=exam_id)
    first_started = job.get("started_at")
    elapsed = max(0.0, (datetime.now(timezone.utc) - first_started).total_seconds()) if first_started else 0.0
    expires_at = time.monotonic() + config.GENERATION_TIMEOUT_SECONDS - elapsed

    try:
        repositories.update_job_progress(job_id, "analyzing_request", 5, claim_generation=claim_generation)
        tasks = [tuple(item) for item in request_data["tasks"]]
        immutable_request = immutable_exam_request(
            job_id=job_id, document_id=str(document["id"]), tasks=tasks,
            num_models=int(request_data["num_models"]),
            selected_child_ids=list(request_data["child_ids"]),
            difficulty=str(request_data["difficulty"]),
            processed_document_key=str(
                (document.get("stats") or {}).get("processed_document_key") or ""
            ) or None,
            domain_type=str((document.get("stats") or {}).get("domain_type") or "") or None,
            subject=str((document.get("stats") or {}).get("subject") or "") or None,
            document_language=str(
                (document.get("stats") or {}).get("document_language") or ""
            ) or None,
        )
        fingerprint = request_fingerprint(immutable_request)
        checkpoint_writer = _CheckpointWriter(
            job_id=job_id, exam_id=exam_id, claim_generation=claim_generation,
            request_fingerprint_value=fingerprint,
            revision=int(job.get("checkpoint_revision") or 0),
        )
        replay_source_job_id = str(request_data.get("replay_source_job_id") or "")
        if replay_source_job_id:
            checkpoint_state, provenance = repositories.load_generation_replay_checkpoint(
                source_job_id=replay_source_job_id,
                target_job_id=job_id,
                target_immutable_request=immutable_request,
                target_request_fingerprint=fingerprint,
            )
            from app.online.assessment_catalog import validate_plan_catalog_bindings
            from app.online.multi_validator import clear_job_validation_cache

            chunk_ids = {
                str(chunk.get("child_id")) for chunk in checkpoint_state.get("retrieved_chunks") or []
                if chunk.get("child_id")
            }
            binding_errors = validate_plan_catalog_bindings(
                checkpoint_state.get("assessment_catalog") or {},
                checkpoint_state.get("plans") or [], chunk_ids or None,
            )
            if binding_errors:
                raise RuntimeError("Replay checkpoint catalog binding failure: " + "; ".join(binding_errors))
            clear_job_validation_cache(job_id)
            _optional_checkpoint_append(
                checkpoint_writer,
                job_id=job_id, exam_id=exam_id, stage="replay",
                event_type="questions_generated",
                payload={"node_output": checkpoint_state, "replay_provenance": provenance},
            )
        else:
            checkpoint_state = repositories.load_generation_checkpoint(
                job_id, claim_generation=claim_generation,
                request_fingerprint=fingerprint,
            )
        with _heartbeat(job_id, claim_generation):
            remaining = expires_at - time.monotonic()
            if remaining <= 0:
                raise DeadlineExceeded("Exam generation deadline expired")
            with deadline(remaining, "Exam generation"):
                result = generate_exams(
                    str(document["id"]),
                    tasks,
                    int(request_data["num_models"]),
                    list(request_data["child_ids"]),
                    str(request_data["difficulty"]),
                    session_id=str(document["session_id"]) if document.get("session_id") else None,
                    index_job_id=str(document["active_index_job_id"]) if document.get("active_index_job_id") else None,
                    processed_document_key=str(
                        (document.get("stats") or {}).get("processed_document_key") or ""
                    ) or None,
                    source_document_hash=str(document.get("sha256") or "") or None,
                    domain_type=str(
                        (document.get("stats") or {}).get("domain_type") or ""
                    ) or None,
                    subject=str(
                        (document.get("stats") or {}).get("subject") or ""
                    ) or None,
                    document_language=str(
                        (document.get("stats") or {}).get("document_language") or ""
                    ) or None,
                    job_id=job_id,
                    progress_callback=lambda stage, progress: repositories.update_job_progress(
                        job_id, stage, progress, claim_generation=claim_generation
                    ),
                    audit_callback=checkpoint_writer.append,
                    is_cancelled=lambda: repositories.job_is_cancelled(
                        job_id, claim_generation=claim_generation
                    ),
                    resume_state=checkpoint_state,
                )
        if repositories.job_is_cancelled(job_id, claim_generation=claim_generation):
            increment("genexam_jobs", type="exam_generation", status="cancelled")
            _record_terminal_evaluation(
                job_id, status="cancelled", error_code="CANCELLED",
                error_message="Generation was cancelled after generation",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            return {"job_id": job_id, "status": "cancelled"}
        exams = result.get("exams") or []
        accepted_count = _accepted_question_count(result)
        if accepted_count == 0:
            raise RuntimeError(
                "; ".join(str(value) for value in result.get("warnings") or [])
                or "No validated questions were accepted; refusing to save an empty exam."
            )

        shortage_warnings = _question_shortage_warnings(
            result, tasks, int(request_data["num_models"])
        )
        difficulty_warnings = _difficulty_fallback_warnings(result)
        persisted_warnings: list[Any] = [
            *list(result.get("warnings") or []),
            *shortage_warnings,
            *difficulty_warnings,
        ]
        if shortage_warnings:
            _optional_checkpoint_append(
                checkpoint_writer,
                job_id=job_id, exam_id=exam_id, stage="finalization",
                event_type="question_shortage",
                payload={"warnings": shortage_warnings},
            )
        metadata = dict(request_data.get("metadata") or {})
        metadata["document_language"] = result.get("document_language") or "en"
        if request_data.get("benchmark_id"):
            metadata["benchmark_id"] = str(request_data["benchmark_id"])
        metadata["quality_summary"] = dict(result.get("quality_summary") or {})
        metadata["duplicate_quality"] = dict(result.get("duplicate_quality") or {})
        metadata["original_request"] = {
            "total": sum(int(count) for _qtype, count in tasks) * int(request_data["num_models"]),
            "question_counts": {
                qtype: int(count) * int(request_data["num_models"])
                for qtype, count in tasks
            },
            "num_models": int(request_data["num_models"]),
        }
        metadata["question_shortages"] = shortage_warnings
        metadata["difficulty_fallbacks"] = difficulty_warnings
        metadata["generation_audit"] = {
            "invalid_questions": list(result.get("invalid_questions") or []),
            "unrepairable_plan_slots": list(result.get("unrepairable_plan_slots") or []),
            "semantic_identities": list(result.get("semantic_identities") or []),
            "duplicate_repair_history": list(result.get("duplicate_repair_history") or []),
            "plan_duplicate_repair_attempts": dict(
                result.get("plan_duplicate_repair_attempts") or {}
            ),
            "unresolved_plan_duplicate_conflicts": list(
                result.get("unresolved_plan_duplicate_conflicts") or []
            ),
            "difficulty_adjustment_history": list(result.get("difficulty_adjustment_history") or []),
            "difficulty_adjustment_attempts": dict(result.get("difficulty_adjustment_attempts") or {}),
            "duplicate_repair_rounds": int(result.get("duplicate_repair_rounds") or 0),
            "duplicate_replacement_attempts": dict(
                result.get("duplicate_replacement_attempts") or {}
            ),
            "duplicate_candidate_blacklist": dict(
                result.get("duplicate_candidate_blacklist") or {}
            ),
            "duplicate_replacement_failures": dict(
                result.get("duplicate_replacement_failures") or {}
            ),
            "unresolved_duplicate_conflicts": list(
                result.get("unresolved_duplicate_conflicts") or []
            ),
            "validation_repair_history": list(result.get("validation_repair_history") or []),
            "repair_manifest": list(result.get("repair_manifest") or []),
            "repair_replacement_memory": dict(result.get("repair_replacement_memory") or {}),
            "final_unresolved_slots": list(result.get("final_unresolved_slots") or []),
            "initial_global_reviews": list(result.get("initial_global_reviews") or []),
            "final_global_reviews": list(result.get("final_global_reviews") or []),
            "exam_quality_findings": list(result.get("exam_quality_findings") or []),
            "duplicate_reports": list(result.get("duplicate_reports") or []),
            "duplicate_similarity_distributions": list(
                result.get("duplicate_similarity_distributions") or []
            ),
            "assessment_catalog_key": result.get("assessment_catalog_key"),
            "assessment_catalog_cache_hit": result.get("assessment_catalog_cache_hit"),
            "assessment_compiler_cache_hit": result.get("assessment_compiler_cache_hit"),
            "assessment_catalog_compatibility_cache_hit": result.get(
                "assessment_catalog_compatibility_cache_hit"
            ),
            "assessment_catalog_usage": result.get("assessment_catalog_usage") or {},
            "accepted_slot_ids": list(result.get("accepted_slot_ids") or []),
            "slot_lifecycle": dict(result.get("slot_lifecycle") or {}),
            "developer_diagnostics": list(result.get("developer_diagnostics") or []),
            "mcq_task_reassignments": list(result.get("mcq_task_reassignments") or []),
        }
        for invalid in result.get("invalid_questions") or []:
            logger.warning(
                "Question omitted from public exam | slot_id=%s | failure_code=%s | reason=%s",
                invalid.get("slot_id"), invalid.get("failure_code"), invalid.get("reason"),
            )
        for missing in result.get("unrepairable_plan_slots") or []:
            logger.warning(
                "Plan slot omitted from public exam | slot_id=%s | failure_code=%s | reason=%s",
                missing.get("slot_id"), missing.get("failure_code"), missing.get("reason"),
            )
        _assert_persisted_exam_integrity(result)
        status = "partial" if shortage_warnings or not result.get("complete") else "complete"
        completed = _complete_generation_with_transient_retry(
            job_id,
            claim_generation=claim_generation,
            exam_id=exam_id,
            document_id=str(document["id"]),
            session_id=str(job["session_id"]),
            status="complete" if status == "complete" else "partial",
            exams=exams,
            warnings=persisted_warnings,
            metadata=metadata,
            evaluation=dict(result.get("eval") or {}),
        )
        if completed is False:
            increment("genexam_jobs", type="exam_generation", status="cancelled")
            _record_terminal_evaluation(
                job_id, status="cancelled", error_code="CANCELLED",
                error_message="Generation was cancelled before persistence",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            return {"job_id": job_id, "status": "cancelled"}
        try:
            evaluation_store.save_evaluation(
                exam_id=exam_id,
                eval_stats=dict(result.get("eval") or {}),
                models_count=int(request_data["num_models"]),
                questions_requested_per_model=sum(int(count) for _, count in tasks),
                job_id=job_id,
                duration_ms=int((time.perf_counter() - started) * 1000),
                outcomes=summarize_pipeline_outcomes(result),
                benchmark_id=request_data.get("benchmark_id"),
                require_job=True,
            )
        except Exception as exc:
            logger.warning("Evaluation telemetry was not saved | exam_id=%s | error=%s", exam_id, exc)
        increment("genexam_jobs", type="exam_generation", status="completed")
        observe("genexam_job_duration_seconds", time.perf_counter() - started, type="exam_generation")
        logger.info(
            "Generation job completed | job_id=%s | exam_id=%s",
            job_id,
            exam_id,
            extra={
                "event": "job_completed",
                "stage": "completed",
                "duration_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "exam_id": exam_id,
            "exam_status": status,
        }
    except (CatalogCompilationCancelled, PipelineCancelled):
        increment("genexam_jobs", type="exam_generation", status="cancelled")
        _record_terminal_evaluation(
            job_id, status="cancelled", error_code="CANCELLED",
            error_message="Generation was cancelled",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return {"job_id": job_id, "status": "cancelled"}
    except (DeadlineExceeded, SoftTimeLimitExceeded) as exc:
        repositories.fail_job(job_id, "TIMEOUT", "Generation exceeded its configured time limit", claim_generation=claim_generation)
        _record_terminal_evaluation(
            job_id, status="failed", error_code="TIMEOUT",
            error_message="Generation exceeded its configured time limit",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        increment("genexam_jobs", type="exam_generation", status="failed")
        raise exc
    except (repositories.StaleJobExecution, repositories.StaleCheckpoint):
        logger.warning("Generation execution fenced | job_id=%s", job_id)
        return {"job_id": job_id, "status": "superseded"}
    except repositories.InvalidState as exc:
        repositories.fail_job(
            job_id, "CHECKPOINT_INCOMPATIBLE", str(exc),
            claim_generation=claim_generation,
        )
        _record_terminal_evaluation(
            job_id, status="failed", error_code="CHECKPOINT_INCOMPATIBLE",
            error_message=str(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return {"job_id": job_id, "status": "failed"}
    except Exception as exc:
        logger.error(
            "Generation job failed | job_id=%s | error=%s", job_id, exc,
            exc_info=True,
            extra={"event": "job_failed", "stage": "failed"},
        )
        if (
            self.request.retries < self.max_retries
            and _is_retryable_generation_error(exc)
            and expires_at - time.monotonic() > config.TASK_RETRY_DELAY_SECONDS
        ):
            repositories.retry_job(job_id, _error_code(exc), _public_error_message(exc, "Exam generation"), claim_generation=claim_generation)
            increment("genexam_jobs", type="exam_generation", status="retrying")
            raise self.retry(exc=exc, countdown=config.TASK_RETRY_DELAY_SECONDS)
        repositories.fail_job(job_id, _error_code(exc), _public_error_message(exc, "Exam generation"), claim_generation=claim_generation)
        _record_terminal_evaluation(
            job_id, status="failed", error_code=_error_code(exc),
            error_message=_public_error_message(exc, "Exam generation"),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        increment("genexam_jobs", type="exam_generation", status="failed")
        return {"job_id": job_id, "status": "failed"}


@celery_app.task(name="genexam.cleanup_cancelled_document", ignore_result=True)
def cleanup_cancelled_document(document_id: str, session_id: str) -> dict[str, int]:
    """Remove regenerable artifacts left by a cancelled ingestion job."""
    document = repositories.get_document(document_id)
    if document is None or document.get("user_id") is not None:
        return {"files": 0, "chunks": 0}
    deleted_chunks = ChunkStore().delete_document(document_id)
    deleted_files = get_file_storage().delete_tree(
        f"sessions/{session_id}/documents/{document_id}"
    )
    deleted_files += _delete_pipeline_artifacts(document_id)
    logger.info(
        "Cancelled ingestion artifacts removed | document_id=%s | files=%d | vectors=%d",
        document_id,
        deleted_files,
        deleted_chunks,
    )
    return {"files": deleted_files, "chunks": deleted_chunks}


@celery_app.task(name="genexam.recover_stale_jobs")
def recover_stale_jobs() -> dict[str, int]:
    stale = repositories.recover_stale_jobs(config.JOB_STALE_AFTER_SECONDS)
    for job in stale:
        if job["type"] == "document_ingestion":
            ingest_document.apply_async(args=[str(job["id"])], task_id=str(job["id"]))
        elif job["type"] == "exam_generation":
            generate_exam.apply_async(args=[str(job["id"])], task_id=str(job["id"]))
        repositories.mark_job_dispatched(str(job["id"]))
    return {"requeued": len(stale)}


@celery_app.task(name="genexam.dispatch_undispatched_jobs")
def dispatch_undispatched_jobs() -> dict[str, int]:
    queued = repositories.undispatched_jobs()
    dispatched = 0
    for job in queued:
        if job["type"] == "document_ingestion":
            ingest_document.apply_async(args=[str(job["id"])], task_id=str(job["id"]))
        elif job["type"] == "exam_generation":
            generate_exam.apply_async(args=[str(job["id"])], task_id=str(job["id"]))
        else:
            continue
        repositories.mark_job_dispatched(str(job["id"]))
        dispatched += 1
    return {"dispatched": dispatched}


@celery_app.task(name="genexam.cleanup_expired_data")
def cleanup_expired_data() -> dict[str, Any]:
    from app.privacy_cleanup import expire_privacy_artifacts

    return {**run_cleanup(), **expire_privacy_artifacts()}


@celery_app.task(name="genexam.process_data_erasures")
def process_data_erasures() -> int:
    from app.api.data_lifecycle import process_clerk_erasure_intents
    from app.privacy_cleanup import process_erasures

    process_clerk_erasure_intents()
    return process_erasures()
