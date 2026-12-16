from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import StateGraph, END

from app.online.validator import (
    MAX_QUESTION_REPAIR_ATTEMPTS, REPAIR_ACTIONS, recovery_eligibility,
)
from app.config import (
    MAX_CONTENT_REPAIR_CALLS_PER_SLOT,
    MAX_COMPLETION_ATTEMPTS_PER_SLOT,
)
from app.online.eval_stats import PipelineEvalStats
from app.deadlines import check_deadline
from app.logging_conf import get_logger
from app.api.repositories import InvalidState
from app.online.diagnostics import record_optional_failure

logger = get_logger("GRAPH")


def _safe_optional_callback(
    callback: Any, *args: Any,
    job_id: str | None = None, stage: str = "pipeline",
    component: str = "callback", propagate_control: bool = True,
) -> None:
    """Run diagnostic/progress side effects without aborting the exam.

    Checkpoint ownership/revision/corruption errors are never swallowed while
    the pipeline is healthy. During handling of an already-fatal node error,
    audit failures are logged rather than replacing the original traceback.
    """
    if not callable(callback):
        return
    try:
        callback(*args)
    except InvalidState:
        if propagate_control:
            raise
        logger.warning(
            "checkpoint audit failed while reporting a node error | stage=%s",
            stage, exc_info=True,
        )
    except Exception as exc:
        record_optional_failure(
            exc, stage=stage, component=component,
            job_id=job_id, continued=True,
        )
        logger.warning(
            "optional pipeline callback failed | component=%s | error=%s: %s",
            component, type(exc).__name__, exc, exc_info=True,
        )


class ExamState(TypedDict):
    # --- Request -------------------------------------------------------
    document_id: str
    job_id: str
    immutable_request: dict[str, Any]
    request_fingerprint: str
    plan_schema_version: str
    tasks: list[tuple[str, int]]  # [(question_type, count), ...]
    num_models: int
    selected_child_ids: Optional[list[str]]
    session_id: Optional[str]
    index_job_id: Optional[str]
    processed_document_key: Optional[str]
    source_document_hash: Optional[str]
    domain_type: str
    subject: str
    difficulty: Optional[str]
    document_language: str  # language detected from the uploaded content ("en" | "ar")
    # --- Retrieval (once) ----------------------------------------------
    retrieved_chunks: list[dict[str, Any]]
    context: str  # selected-content fallback, capped by deployment prompt budget
    planner_context: str  # selected content for one planner call, capped at 120k
    assessment_catalog: dict[str, Any]
    assessment_catalog_planner_index: list[dict[str, Any]]
    assessment_catalog_key: str
    assessment_catalog_cache_hit: bool
    assessment_compiler_cache_hit: bool
    assessment_catalog_compatibility_cache_hit: bool
    # --- Planning -------------------------------------------------------
    plans: list[dict[str, Any]]  # one plan per model
    assessment_profile: dict[str, Any]  # one compact analysis shared by all models
    planning_issues: list[dict[str, Any]]  # unsupported requested forms/counts
    plan_errors: list[str]  # validation failures from the last attempt
    plan_attempts: int
    plan_failed_candidate_ids: list[str]
    unrepairable_plan_slots: list[dict[str, Any]]  # omitted slots with repair reasons
    plan_duplicate_repair_attempts: dict[str, int]
    unresolved_plan_duplicate_conflicts: list[dict[str, Any]]
    difficulty_adjustment_history: list[dict[str, Any]]
    difficulty_adjustment_attempts: dict[str, int]
    difficulty_adaptation_records: dict[str, dict[str, Any]]
    difficulty_policy: str
    post_generation_adjusted: bool
    difficulty_verification_slot_ids: list[str]
    # --- Generation -----------------------------------------------------
    generated_exams: list[dict[str, Any]]  # one result per model, accumulates cross-model memory
    rejection_feedback: Optional[str]
    mcq_task_reassignments: list[dict[str, Any]]
    # --- Post-generation validation / repair ----------------------------
    validation_reports: list[dict[str, Any]]  # one report per validated model
    model_lifecycle_status: dict[int, dict[str, Any]]  # independent local readiness
    cross_model_duplicate_scan_after_local_completion: bool
    _independent_model_rounds: dict[int, int]
    validation_ledger: dict[str, dict[str, Any]]
    validation_call_logs: list[dict[str, Any]]
    repair_call_logs: list[dict[str, Any]]
    validated_models: list[int]  # models that fully passed (skip re-validation)
    question_repair_attempts: dict[str, int]  # per-slot repair budget already used
    question_repair_calls: dict[str, int]  # every content Repair-agent call
    question_repair_failures: dict[str, int]  # rejected/no-progress/revalidation failures
    slot_completion_attempts: dict[str, int]  # assignment replacements after repair exhaustion
    repair_working_candidates: dict[str, dict[str, Any]]  # durable accepted revisions
    repair_manifest: list[dict[str, Any]]
    repair_candidates: list[dict[str, Any]]
    revalidation_progress: dict[str, dict[str, Any]]
    blocked_revalidation_candidates: list[dict[str, Any]]
    repair_retry_seeds: dict[str, dict[str, Any]]
    repair_replacement_memory: dict[str, dict[str, Any]]
    fitb_recovery_history: list[dict[str, Any]]
    pending_revalidation_ids: dict[int, list[str]]  # repaired IDs awaiting validation
    invalid_questions: list[dict[str, Any]]  # internal audit only; never rendered
    duplicate_repair_history: list[dict[str, Any]]  # semantic plan replacements and outcomes
    validation_repair_history: list[dict[str, Any]]  # all post-generation repair outcomes
    initial_global_reviews: list[dict[str, Any]]  # complete-exam AI reviews before repair
    final_global_reviews: list[dict[str, Any]]  # complete-exam AI reviews after changes
    exam_quality_findings: list[dict[str, Any]]  # persisted exam-level issues/warnings
    duplicate_reports: list[dict[str, Any]]  # actual-question pair adjudications by scan
    duplicate_findings: list[dict[str, Any]]  # structured pair findings with lifecycle
    duplicate_similarity_distributions: list[dict[str, Any]]
    pending_duplicate_groups: list[dict[str, Any]]
    duplicate_repair_rounds: int  # complete exam-wide scan/repair cycles already used
    duplicate_judge_exempt_ids: list[str]  # validated attempt-three numeric variants
    duplicate_numeric_fallback_pending_validation: bool
    duplicate_repair_finalization_pending: bool
    duplicate_verification_pending: bool  # replacement awaits post-validation Duplicate Judge
    duplicate_verification_attempt: int  # full attempt completed by that verification
    duplicate_replacement_attempts: dict[str, int]  # "model:slot" -> replacements tried
    duplicate_candidate_blacklist: dict[str, list[str]]
    duplicate_replacement_failures: dict[str, list[dict[str, Any]]]
    unresolved_duplicate_conflicts: list[dict[str, Any]]
    duplicate_scan_count: int
    duplicate_fact_cache: dict[str, dict[str, str]]  # content-keyed Luna facts for unchanged pairs
    duplicate_screen_fingerprints: dict[str, dict[str, str]]
    cross_model_duplicate_scan_complete: bool
    cross_model_duplicate_scan_revision: int
    cross_model_duplicate_findings: list[dict[str, Any]]
    cross_model_duplicate_fingerprints: dict[str, str]
    cross_model_duplicate_fact_cache: dict[str, dict[str, Any]]
    cross_model_duplicate_last_review: dict[str, Any]
    slot_lifecycle: dict[str, dict[str, Any]]
    developer_diagnostics: list[dict[str, Any]]
    eval_stats: PipelineEvalStats  # JSON-safe V1 pipeline telemetry
    # --- Warnings / Result ----------------------------------------------
    warnings: list[str]
    error: Optional[str]
    progress_callback: Optional[Callable[[str, int], None]]
    audit_callback: Optional[Callable[[str, str, dict[str, Any]], None]]
    performance_telemetry: list[dict[str, Any]]
    is_cancelled: Optional[Callable[[], bool]]


_AUDIT_NODE_EVENTS = {
    "retrieve_context": ("retrieval", "retrieval_completed"),
    "prepare_assessment_catalog": ("planning", "assessment_catalog_compiled"),
    "plan_exams": ("planning", "plan_completed"),
    "repair_plan": ("planning", "plan_repaired"),
    "adjust_plan_difficulty": ("difficulty_adjustment", "difficulty_adjustment_completed"),
    "adjust_generated_exams": ("difficulty_adjustment", "difficulty_adjustment_completed"),
    "generate_exams_node": ("generation", "questions_generated"),
    "validate_generated_questions": ("general_validation", "validation_completed"),
    "repair_invalid_questions": ("repair", "repair_completed"),
    "assemble_exams_node": ("finalization", "exam_assembled"),
}


def _audit_node_output(
    state: ExamState, node_name: str, result: dict[str, Any],
    before: dict[str, Any] | None = None,
) -> None:
    callback = state.get("audit_callback")
    event = _AUDIT_NODE_EVENTS.get(node_name)
    if not callback or not event:
        return
    stage, event_type = event
    durable_output = deepcopy(result)
    for key in (
        "job_id", "immutable_request", "request_fingerprint", "plan_schema_version",
        "document_id", "processed_document_key", "selected_child_ids", "tasks",
        "num_models", "difficulty", "difficulty_policy", "post_generation_adjusted", "domain_type", "subject", "document_language",
        "assessment_catalog_key", "assessment_catalog", "assessment_profile",
        "retrieved_chunks",
    ):
        if key not in durable_output and key in state:
            durable_output[key] = deepcopy(state.get(key))
    payload: dict[str, Any] = {"node_output": durable_output}
    if before:
        payload["stage_input"] = before
    if node_name in {
        "generate_exams_node", "adjust_generated_exams", "validate_generated_questions",
        "repair_invalid_questions", "assemble_exams_node",
    }:
        payload["plans_after_stage"] = deepcopy(
            result.get("plans", state.get("plans") or [])
        )
        payload["generated_exams_after_stage"] = deepcopy(
            result.get("generated_exams", state.get("generated_exams") or [])
        )
    if node_name == "repair_invalid_questions":
        payload["repair_input_verdicts"] = state.get("validation_reports") or []
    callback(stage, event_type, payload)
    if node_name == "validate_generated_questions":
        quantitative = [
            report.get("quantitative_review")
            for report in (result.get("validation_reports") or [])
            if report.get("quantitative_review")
        ]
        if quantitative:
            callback(
                "quantitative_validation",
                "quantitative_validation_completed",
                {"reports": quantitative},
            )


def _with_progress(node, stage: str, progress: int, *, after_repair: bool = False):
    """Report the real graph step before running a node."""
    def wrapped(state: ExamState):
        check_deadline()
        from app.online.performance import finish_timing, merge_telemetry, start_timing
        from app.llm.scheduler import scheduler_request_events, scheduler_snapshot
        stage_timing = start_timing(stage=stage)
        scheduler_before = scheduler_snapshot(str(state.get("job_id") or "") or None)
        events_before = len(scheduler_request_events(str(state.get("job_id") or "") or None))
        from app.llm.factory import (
            reset_online_assessment_domain,
            set_online_assessment_domain,
        )
        domain_token = set_online_assessment_domain(
            (state.get("assessment_profile") or {}).get("domain")
        )
        callback = state.get("progress_callback")
        if callback:
            current_stage = stage
            current_progress = progress
            if after_repair and (
                state.get("pending_revalidation_ids")
                or state.get("repair_candidates")
                or state.get("duplicate_numeric_fallback_pending_validation")
            ):
                current_stage = "validating_updates"
                current_progress = 95
            _safe_optional_callback(
                callback, current_stage, current_progress,
                job_id=str(state.get("job_id") or ""),
                stage=current_stage, component="progress_callback",
            )
        before = None
        if state.get("audit_callback") and node.__name__ in _AUDIT_NODE_EVENTS:
            before = deepcopy({
                "plans": state.get("plans") or [],
                "generated_exams": state.get("generated_exams") or [],
                "validation_reports": state.get("validation_reports") or [],
                "planning_issues": state.get("planning_issues") or [],
                "duplicate_reports": state.get("duplicate_reports") or [],
                "duplicate_fact_cache": state.get("duplicate_fact_cache") or {},
            })
        try:
            result = node(state)
            check_deadline()
        except Exception as exc:
            from app.online.lifecycle import developer_diagnostic
            diagnostic = developer_diagnostic(
                exc,
                stage=_AUDIT_NODE_EVENTS.get(node.__name__, (stage, ""))[0],
                node=node.__name__,
            )
            audit_callback = state.get("audit_callback")
            if audit_callback:
                _safe_optional_callback(
                    audit_callback, diagnostic["stage"], "stage_exception", diagnostic,
                    job_id=str(state.get("job_id") or ""),
                    stage=diagnostic["stage"], component="audit_callback",
                    propagate_control=False,
                )
            raise
        finally:
            reset_online_assessment_domain(domain_token)
        from app.online.lifecycle import reconcile_slot_lifecycle
        merged_state = {**state, **result}
        result["slot_lifecycle"] = reconcile_slot_lifecycle(
            state.get("slot_lifecycle") or {},
            merged_state,
            stage=_AUDIT_NODE_EVENTS.get(node.__name__, (stage, ""))[0],
        )
        scheduler_after = scheduler_snapshot(str(state.get("job_id") or "") or None)
        new_request_events = scheduler_request_events(
            str(state.get("job_id") or "") or None
        )[events_before:]
        stage_event = finish_timing(
            stage_timing,
            scheduler_completed_delta=(
                int(scheduler_after.get("completed") or 0)
                - int(scheduler_before.get("completed") or 0)
            ),
            scheduler_queue_ms_delta=round(
                float(scheduler_after.get("total_queue_ms") or 0)
                - float(scheduler_before.get("total_queue_ms") or 0), 3,
            ),
            scheduler_peak_active=scheduler_after.get("peak"),
            synchronization_barrier=node.__name__ in {
                "prepare_assessment_catalog", "adjust_plan_difficulty",
                "validate_generated_questions", "assemble_exams_node",
            },
        )
        provider_events = [{
            "stage": "provider_request", **value,
        } for value in new_request_events]
        result["performance_telemetry"] = merge_telemetry(
            state, result.get("performance_telemetry") or [],
            provider_events, [stage_event],
        )
        try:
            _audit_node_output(state, node.__name__, result, before)
        except InvalidState:
            raise
        except Exception as exc:
            record_optional_failure(
                exc, stage=stage, component="audit_callback",
                job_id=str(state.get("job_id") or ""), continued=True,
            )
            logger.warning(
                "optional audit callback failed | node=%s | error=%s: %s",
                node.__name__, type(exc).__name__, exc, exc_info=True,
            )
        return result

    return wrapped


def build_exam_graph() -> StateGraph:
    from app.online.retrieval import retrieve_context
    from app.online.assessment_catalog import prepare_assessment_catalog
    from app.online.planner import plan_exams, repair_plan
    from app.online.difficulty_adjustment import adjust_plan_difficulty
    from app.online.difficulty_policy import POLICY
    from app.online.post_generation_adjustment import adjust_generated_exams
    from app.online.exam_builder import generate_exams_node, assemble_exams_node
    from app.online.independent_recovery import run_independent_model_recovery
    from app.online.receive import receive_request
    from app.online.validator import (
        validate_generated_questions,
        repair_invalid_questions,
    )

    builder = StateGraph(ExamState)

    def stop_with_error(state: ExamState) -> dict[str, Any]:
        errors = list(state.get("plan_errors") or [])
        return {"error": state.get("error") or (
            "Planner could not produce a fully valid exam plan: " + "; ".join(errors)
        )}

    def receive_with_policy(state):
        from app.config import POST_GENERATION_DIFFICULTY_ENABLED
        result = receive_request(state)
        policy = POLICY if POST_GENERATION_DIFFICULTY_ENABLED else "legacy"
        return {**result, "difficulty_policy": state.get("difficulty_policy", policy)}

    builder.add_node("receive_request", _with_progress(receive_with_policy, "analyzing_request", 5))
    builder.add_node("stop_with_error", stop_with_error)
    builder.add_node("retrieve_context", retrieve_context)
    builder.add_node(
        "prepare_assessment_catalog",
        _with_progress(prepare_assessment_catalog, "compiling_assessment_catalog", 20),
    )
    builder.add_node("plan_exams", _with_progress(plan_exams, "planning_exam", 25))
    builder.add_node("repair_plan", _with_progress(repair_plan, "planning_exam", 25))
    builder.add_node("adjust_plan_difficulty", _with_progress(
        adjust_plan_difficulty, "adjusting_difficulty", 30
    ))
    builder.add_node("generate_exams", _with_progress(generate_exams_node, "generating_exam", 50))
    builder.add_node("adjust_generated_exams", _with_progress(
        adjust_generated_exams, "adjusting_difficulty", 65
    ))
    builder.add_node(
        "independent_model_recovery",
        _with_progress(
            run_independent_model_recovery,
            "validating_exam", 80,
        ),
    )
    builder.add_node(
        "validate_generated_questions",
        _with_progress(
            validate_generated_questions, "validating_exam", 75, after_repair=True
        ),
    )
    builder.add_node(
        "repair_invalid_questions",
        _with_progress(repair_invalid_questions, "repairing_exam", 90),
    )
    builder.add_node(
        "assemble_exams",
        _with_progress(assemble_exams_node, "finalizing_exam", 99),
    )

    builder.set_entry_point("receive_request")
    builder.add_node(
        "retrieve_context_progress",
        _with_progress(retrieve_context, "retrieving_context", 10),
    )
    builder.add_conditional_edges(
        "receive_request",
        _route_after_receive,
        {
            "retrieve_context_progress": "retrieve_context_progress",
            "prepare_assessment_catalog": "prepare_assessment_catalog",
            "plan_exams": "plan_exams",
            "repair_plan": "repair_plan",
            "adjust_plan_difficulty": "adjust_plan_difficulty",
            "adjust_generated_exams": "adjust_generated_exams",
            "generate_exams": "generate_exams",
            "independent_model_recovery": "independent_model_recovery",
            "validate_generated_questions": "validate_generated_questions",
            "stop_with_error": "stop_with_error",
        },
    )
    builder.add_conditional_edges(
        "retrieve_context_progress",
        _route_after_retrieval,
        {
            "prepare_assessment_catalog": "prepare_assessment_catalog",
            "repair_plan": "repair_plan",
            "adjust_plan_difficulty": "adjust_plan_difficulty",
            "adjust_generated_exams": "adjust_generated_exams",
            "generate_exams": "generate_exams",
            "independent_model_recovery": "independent_model_recovery",
            "validate_generated_questions": "validate_generated_questions",
            "stop_with_error": "stop_with_error",
        },
    )
    builder.add_edge("prepare_assessment_catalog", "plan_exams")
    builder.add_conditional_edges(
        "plan_exams",
        _route_after_plan,
        {"repair_plan": "repair_plan", "adjust_plan_difficulty": "adjust_plan_difficulty", "generate_exams": "generate_exams", "stop_with_error": "stop_with_error"},
    )
    builder.add_conditional_edges(
        "repair_plan",
        _route_after_plan,
        {"repair_plan": "repair_plan", "adjust_plan_difficulty": "adjust_plan_difficulty", "generate_exams": "generate_exams", "stop_with_error": "stop_with_error"},
    )
    builder.add_conditional_edges(
        "adjust_plan_difficulty",
        _route_after_difficulty_adjustment,
        {
            "adjust_plan_difficulty": "adjust_plan_difficulty",
            "generate_exams": "generate_exams",
            "repair_plan": "repair_plan",
            "stop_with_error": "stop_with_error",
        },
    )
    builder.add_conditional_edges(
        "generate_exams",
        _route_after_generate,
        {
            "adjust_generated_exams": "adjust_generated_exams",
            "independent_model_recovery": "independent_model_recovery",
            "validate_generated_questions": "validate_generated_questions",
        },
    )
    builder.add_conditional_edges(
        "adjust_generated_exams", _route_after_question_adjustment,
        {"independent_model_recovery": "independent_model_recovery",
         "validate_generated_questions": "validate_generated_questions"},
    )
    builder.add_edge("independent_model_recovery", "assemble_exams")
    builder.add_conditional_edges(
        "validate_generated_questions",
        _route_after_validation,
        {
            "validate_generated_questions": "validate_generated_questions",
            "repair_invalid_questions": "repair_invalid_questions",
            "assemble_exams": "assemble_exams",
        },
    )
    builder.add_edge("repair_invalid_questions", "validate_generated_questions")
    builder.add_edge("assemble_exams", END)
    builder.add_edge("stop_with_error", END)

    return builder.compile()


def _route_after_receive(state: ExamState) -> str:
    """Resume from the latest complete job-scoped checkpoint."""
    if state.get("error"):
        return "stop_with_error"
    plans = state.get("plans") or []
    generated = state.get("generated_exams") or []
    planned_slots = {
        str(item.get("slot_id") or "")
        for plan in plans
        for values in (plan.get("items") or {}).values()
        for item in values or [] if item.get("slot_id")
    }
    generated_slots = {
        str(item.get("slot_id") or "")
        for exam in generated
        for section in (exam.get("questions") or {}).values()
        for item in (
            section.get("items") if isinstance(section, dict) else section
        ) or [] if item.get("slot_id")
    }
    if plans and not state.get("retrieved_chunks"):
        # Older job checkpoints may contain a durable plan but predate the
        # retrieval checkpoint event. Reload that same job's selected evidence,
        # then continue from the plan without compiling or allocating again.
        return "retrieve_context_progress"
    if plans and planned_slots and planned_slots.issubset(generated_slots):
        from app.online.difficulty_policy import POLICY
        if state.get("difficulty_policy") == POLICY:
            if not state.get("post_generation_adjusted"):
                return "adjust_generated_exams"
            return _route_after_question_adjustment(state)
        return "validate_generated_questions"
    if plans:
        # A resumed plan is revalidated in place before any pending difficulty
        # work or generation. repair_plan preserves valid slots/checkpoints.
        return "repair_plan"
    if state.get("assessment_catalog"):
        return "plan_exams"
    if state.get("retrieved_chunks"):
        return "prepare_assessment_catalog"
    return "retrieve_context_progress"


def _route_after_retrieval(state: ExamState) -> str:
    """Restore evidence for an older checkpoint without rebuilding its plan."""
    if state.get("error"):
        return "stop_with_error"
    if state.get("plans"):
        return _route_after_receive(state)
    return "prepare_assessment_catalog"


def _route_after_plan(state: ExamState) -> str:
    """Cycle to repair while a plan is invalid within the bounded attempt budget."""
    from app.online.planner import MAX_PLAN_ATTEMPTS

    if state.get("error"):
        return "stop_with_error"
    if state.get("plan_errors"):
        return (
            "repair_plan" if (state.get("plan_attempts") or 0) < MAX_PLAN_ATTEMPTS
            else "stop_with_error"
        )
    from app.llm.schemas import DIFFICULTY_DESIGN_STATUSES
    malformed_design = any(
        not isinstance(design := item.get("difficulty_design"), dict)
        or str(design.get("status") or "") not in DIFFICULTY_DESIGN_STATUSES
        or (
            str(design.get("status") or "") in {"pending", "not_required"}
            and bool(item.get("effective_instance_id") or design.get("effective_instance_id"))
        )
        or (
            str(design.get("status") or "") == "designed"
            and not item.get("effective_instance_id")
        )
        for plan in state.get("plans") or []
        for values in (plan.get("items") or {}).values()
        for item in values or []
        if item.get("difficulty_design") is not None
    )
    if malformed_design:
        return (
            "repair_plan" if (state.get("plan_attempts") or 0) < MAX_PLAN_ATTEMPTS
            else "stop_with_error"
        )
    from app.online.difficulty_policy import POLICY
    if state.get("difficulty_policy") == POLICY:
        return "generate_exams"
    requested = str(state.get("difficulty") or "mix")
    if any(
        (item.get("difficulty_design") or {}).get("status") == "pending"
        or (item.get("difficulty_adaptation") or {}).get("status") == "pending"
        or (
            not item.get("difficulty_design")
            and requested in {"easy", "medium", "hard"}
            and str(item.get("actual_difficulty") or item.get("difficulty")) != requested
        )
        for plan in state.get("plans") or []
        for values in (plan.get("items") or {}).values()
        for item in values or []
    ):
        return "adjust_plan_difficulty"
    return "generate_exams"


def _route_after_difficulty_adjustment(state: ExamState) -> str:
    """One design pass only; never loop on an unattainable difficulty label."""
    from app.online.planner import MAX_PLAN_ATTEMPTS
    if state.get("error"):
        return "stop_with_error"
    if state.get("plan_errors"):
        return (
            "repair_plan" if (state.get("plan_attempts") or 0) < MAX_PLAN_ATTEMPTS
            else "stop_with_error"
        )
    return "generate_exams"


def _route_after_generate(state: ExamState) -> str:
    from app.online.difficulty_policy import POLICY
    if state.get("difficulty_policy") == POLICY:
        return "adjust_generated_exams"
    return _route_after_question_adjustment(state)


def _route_after_question_adjustment(state: ExamState) -> str:
    """Use isolated local lifecycles when more than one model is requested."""
    if int(state.get("num_models") or 1) > 1:
        return "independent_model_recovery"
    return "validate_generated_questions"


def _route_after_validation(state: ExamState) -> str:
    """Route unresolved requested slots through their own bounded budgets."""
    if state.get("repair_candidates"):
        return "validate_generated_questions"
    failures = (
        state.get("question_repair_failures")
        or state.get("question_repair_attempts") or {}
    )
    calls = state.get("question_repair_calls") or {}
    completion = state.get("slot_completion_attempts") or {}
    completion_enabled = "slot_completion_attempts" in state
    for target in state.get("repair_manifest") or []:
        target_status = str(target.get("status") or "")
        if target_status == "resolved":
            continue
        # Persisted states created before slot completion existed used these as
        # final statuses.  Do not reopen them merely because their newer split
        # call/failure counters are absent.  New states explicitly carry the
        # completion counter and may route the slot into bounded replacement.
        if (
            target_status in {"exhausted", "terminal_failure", "failed_to_repair"}
            and not completion_enabled
        ):
            continue
        slot_id = str(target.get("slot_id") or "")
        decision = recovery_eligibility(
            target,
            failures=int(failures.get(slot_id) or 0),
            calls=int(calls.get(slot_id) or 0),
            completion_attempts=int(completion.get(slot_id) or 0),
            completion_enabled=completion_enabled,
        )
        if slot_id and decision["eligible"]:
            return "repair_invalid_questions"
    # Compatibility for an in-flight/pre-manifest state. New validations always
    # populate the manifest; this prevents persisted older jobs from skipping a
    # repair solely because their state predates the contract.
    if not state.get("repair_manifest"):
        for report in state.get("validation_reports") or []:
            if any(
                v.get("action") in REPAIR_ACTIONS
                or (
                    v.get("action") == "UNVALIDATED"
                    and v.get("validation_status") == "VALIDATION_BLOCKED"
                )
                for v in report.get("verdicts") or []
            ):
                return "repair_invalid_questions"
    if state.get("duplicate_repair_finalization_pending") and not state.get(
        "duplicate_verification_pending"
    ):
        from app.online.multi_validator import clear_job_validation_cache
        clear_job_validation_cache(str(state.get("job_id") or ""))
        return "assemble_exams"
    from app.online.multi_validator import clear_job_validation_cache
    clear_job_validation_cache(str(state.get("job_id") or ""))
    return "assemble_exams"


exam_graph = None


def get_exam_graph() -> StateGraph:
    global exam_graph
    if exam_graph is None:
        exam_graph = build_exam_graph()
    return exam_graph
