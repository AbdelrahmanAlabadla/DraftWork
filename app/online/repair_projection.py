"""Scoped repair payload projection and safe certificate synchronization."""
from copy import deepcopy

from app.online.multi_validator import _prompt_fields

TASK_FIELDS = {
    "difficulty_policy",
    "task_id", "concept", "knowledge_focus", "learning_objective", "task_operation",
    "operation", "target", "student_work_product", "reasoning_mode", "reasoning_requirements",
    "complexity_boundaries", "required_givens", "given_conditions", "variable_givens",
    "exact_source_instance", "immutable_values", "value_policy", "effective_givens",
    "selected_variation_id", "selected_variation", "source_evidence_ids", "support_chunk_ids",
    "source_chunk_id", "subject", "unit_policy", "required_answer_polarity", "assessment_guidance",
    "requires_supplied_graph", "prerequisites", "requested_difficulty", "actual_difficulty",
    "question_type", "evidence_chunk_ids", "constraints", "fixed_givens",
    "required_conditions", "prohibited_assumptions", "knowledge_anchor",
    "equation_structure", "validity_constraints", "variable_parameters", "value_constraints",
}
FINDING_FIELDS = {
    "issue_id", "validator", "failure_code", "fields_to_fix", "dependent_fields_to_update",
    "reason", "expected_fix", "expected_results", "category", "missing_information",
    "source_evidence_ids", "defect_scope", "challenged_claim", "calculation_evidence",
    "dependency_reason", "required_value", "conflicting_value", "affected_option",
}
KEYS = {"answer", "correct_answer", "final_answer", "reference_answer", "answers"}
WORK = {"solution_steps", "solution_certificate", "key_points"}


def compact_repair_payload(payload):
    """Keep role inputs and field constraints without copying assignment history."""
    from app.online.multi_repair import _field_root
    qtype, agent = payload["question_type"], payload["repair_agent"]
    current = payload["current_question"]
    findings = payload.get("findings") or []
    fields = set(payload["editable_fields"]) | set(_prompt_fields(qtype)) | KEYS
    fields.update({"options", "distractors"} & current.keys())
    for issue in findings:
        fields.update(_field_root(path) for path in (
            *(issue.get("fields_to_fix") or ()), *(issue.get("dependent_fields_to_update") or ()),
        ))
    quantitative = qtype in {"equation", "word_problem"} or any(
        i.get("validator") == "quantitative" for i in findings
    )
    if agent in {"solution", "answer", "options"} or quantitative or payload.get("dependent_synchronization"):
        fields |= WORK
    task = payload.get("immutable_task_contract") or {}
    contract = {k: v for k, v in task.items() if k in TASK_FIELDS}
    selected_id = task.get("selected_variation_id")
    if selected_id and not contract.get("selected_variation"):
        selected = next(
            (v for v in task.get("permitted_variations") or []
             if isinstance(v, dict) and v.get("variation_id") == selected_id),
            None,
        )
        if selected is not None:
            contract["selected_variation"] = selected
    return {
        **{k: v for k, v in payload.items() if k not in {
            "step_index", "route", "previous_attempts", "current_question",
            "original_question", "immutable_task_contract", "findings",
        }},
        "current_question": {k: v for k, v in current.items() if k in fields},
        **({"original_question": {k: v for k, v in payload["original_question"].items() if k in fields}}
           if "original_question" in payload else {}),
        "immutable_task_contract": contract,
        "findings": [{k: v for k, v in issue.items() if k in FINDING_FIELDS} for issue in findings],
    }


def apply_repair_step(original, qtype, current, step, row):
    """Sync mirrors and unambiguous MCQ label moves around the existing fence."""
    patch = row.get("patch") or {}
    if qtype in {"equation", "word_problem"} and "solution_certificate" in step.fields:
        cert = patch.get("solution_certificate")
        if isinstance(cert, dict):
            row = deepcopy(row)
            accepted_fields = row["patch"]
            mirror = accepted_fields["solution_certificate"]
            final = accepted_fields.get("final_answer", current.get("final_answer"))
            if isinstance(final, str) and final.strip():
                mirror["final_answer"] = final
            if "solution_steps" in accepted_fields:
                mirror["calculation_steps"] = deepcopy(accepted_fields["solution_steps"])
    repaired, metadata, error = original(qtype, current, step, row)
    if error or qtype != "mcq" or repaired is None or "solution_certificate" in step.fields:
        return repaired, metadata, error
    old_key, new_key = current.get("correct_answer"), repaired.get("correct_answer")
    before, after = current.get("options") or {}, repaired.get("options") or {}
    cert = current.get("solution_certificate")
    if (isinstance(cert, dict) and old_key and new_key and old_key != new_key
            and cert.get("matching_correct_option") == old_key
            and current.get("question") == repaired.get("question")
            and before.get(old_key) and before[old_key] == after.get(new_key)
            and sorted(before.values()) == sorted(after.values())):
        from app.online.exam_builder import _remap_structured_certificate
        mapped = _remap_structured_certificate(cert, old_key, new_key)
        if mapped is not None:
            mapped["matching_correct_option"] = new_key
            repaired["solution_certificate"] = mapped
            metadata = deepcopy(metadata or {})
            metadata["modified_fields"] = sorted(set(metadata.get("modified_fields") or []) | {
                "solution_certificate.matching_correct_option",
            })
    return repaired, metadata, error
