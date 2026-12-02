"""Mocked production-node verification for bounded adaptive repair recovery."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from app.online import graph, multi_repair, multi_validator
from app.online import duplicate_pipeline
from app.online.exam_builder import assemble_exams_node
from app.online.lifecycle import initialize_slot_lifecycle, reconcile_slot_lifecycle
from app.online.validator import repair_invalid_questions, validate_generated_questions


def _certificate(option: str, text: str) -> dict:
    return {
        "method": "substitution",
        "important_givens": ["g(x)=3x-4", "x=-2"],
        "calculation_steps": ["g(-2) = 3(-2) - 4 = -10"],
        "final_answer": "-10",
        "units": "",
        "matching_correct_option": option,
        "verification_method": text,
    }


def _mcq(question_id: str = "model1_mcq_4", slot_id: str = "m1_mcq_4") -> dict:
    return {
        "question_id": question_id, "slot_id": slot_id,
        "question": "g(x)=3x-4. Find g(-2).",
        "options": {"A": "2", "B": "-2", "C": "-10", "D": "-6"},
        "correct_answer": "C",
        "solution_certificate": _certificate("A", "-10 matches option A."),
    }


def _plan(slot_id: str, qtype: str = "mcq") -> dict:
    return {
        "slot_id": slot_id, "question_type": qtype, "task_id": f"task-{slot_id}",
        "selected_variation_id": f"variation-{slot_id}", "source_chunk_id": "c1",
        "support_chunk_ids": [], "difficulty": "medium", "task_operation": "evaluate",
        "target": "result", "required_givens": [],
    }


def _issue(code: str, fields: list[str], reason: str, expected: str) -> dict:
    return {
        "validator": "answer_correctness", "validation_status": "FAIL",
        "failure_code": code, "fields_to_fix": fields, "reason": reason,
        "expected_fix": expected, "issue_id": f"I-{code}",
    }


def _state(question: dict, verdict: dict, *, attempts: int = 0) -> dict:
    slot_id, qid = question["slot_id"], question["question_id"]
    return {
        "generated_exams": [{"model_number": 1, "questions": {"mcq": [deepcopy(question)]}}],
        "plans": [{"model_number": 1, "items": {"mcq": [_plan(slot_id)]}}],
        "retrieved_chunks": [{"child_id": "c1", "content": "Evaluate g(x)=3x-4."}],
        "assessment_profile": {"domain": "STEM"}, "difficulty": "medium",
        "repair_manifest": [{
            "model_number": 1, "slot_id": slot_id, "question_id": qid,
            "question_type": "mcq", "status": "invalid", "repair_type": "repair_question",
            "failure_code": verdict["failure_code"], "failure_reason": verdict["reason"],
            "fields_to_fix": list(verdict["fields_to_fix"]), "verdict": deepcopy(verdict),
            "recovery_v3": {"version": "recovery-v3-task-alignment", "status": "ready",
                            "decision": "REPAIR", "reason": "localized defect",
                            "plan": ["REPAIR", "REGENERATE", "SWITCH_TASK"],
                            "fallback_sequence": ["REGENERATE", "SWITCH_TASK"],
                            "next_index": 0, "attempted_strategies": [], "decision_calls": 1},
        }],
        "question_repair_attempts": ({slot_id: attempts} if attempts else {}),
        "repair_replacement_memory": {}, "repair_retry_seeds": {},
        "repair_candidates": [], "validation_reports": [], "validation_ledger": {},
        "validated_models": [], "pending_revalidation_ids": {}, "warnings": [],
        "validation_repair_history": [], "repair_call_logs": [],
        "slot_lifecycle": initialize_slot_lifecycle([("mcq", 1)], 1),
        "duplicate_reports": [], "duplicate_scan_count": 0, "duplicate_fact_cache": {},
        "duplicate_screen_fingerprints": {}, "unresolved_duplicate_conflicts": [],
    }


def _pass_report(qid: str) -> dict:
    return {
        "model_number": 1, "all_pass": True,
        "verdicts": [{"question_id": qid, "action": "PASS", "validation_status": "PASS",
                      "failure_code": "pass", "fields_to_fix": [], "required_fixes": []}],
        "role_results": {}, "role_fingerprints": {}, "validation_call_logs": [],
    }


@pytest.mark.parametrize("qtype,field", [
    ("mcq", "question"), ("true_false", "statement"), ("definition", "term"),
    ("why", "question"), ("fill_in_the_blank", "question"), ("equation", "equation"),
    ("word_problem", "question"), ("essay", "question"),
])
def test_grounding_narrowing_requires_recovery_authorization(qtype, field):
    issue = {**_issue("insufficient_evidence", [field], "Extra claim", "Remove the extra claim"),
             "validator": "grounding", "defect_scope": "assignment"}
    verdict = {"required_fixes": [issue]}
    assert multi_repair.build_repair_route(qtype, verdict)["status"] == "VALIDATION_BLOCKED"
    assert multi_repair.build_repair_route(qtype, verdict, allow_evidence_narrowing=True)["status"] == "READY"
    issue["fields_to_fix"] = ["task_id"]
    assert multi_repair.build_repair_route(qtype, verdict, allow_evidence_narrowing=True)["status"] == "VALIDATION_BLOCKED"


@pytest.mark.parametrize("domain", ["STEM", "NON_STEM"])
@pytest.mark.parametrize("outcome", ["pass", "assignment_violation", "no_progress"])
def test_saved_poncho_repair_is_staged_and_revalidated(monkeypatch, domain, outcome):
    path = Path("artifacts/economics_compiler_v10_20261129/run.json")
    if not path.exists():
        pytest.skip("Saved economics audit is unavailable")
    audit = json.loads(path.read_text(encoding="utf-16"))["audit"]
    saved = next(event["payload"] for event in audit if event["event_type"] == "validation_completed")
    slot, qid = "m1_why_3", "model1_why_3"
    verdict = next(v for r in saved["node_output"]["validation_reports"] for v in r["verdicts"] if v["question_id"] == qid)
    item = next(q for q in saved["generated_exams_after_stage"][0]["questions"]["why"] if q["question_id"] == qid)
    plan = next(p for p in saved["plans_after_stage"][0]["items"]["why"] if p["slot_id"] == slot)
    chunks = [c for c in saved["node_output"]["retrieved_chunks"] if c["child_id"] == plan["source_chunk_id"]]
    state = _state(item, verdict)
    state.update(generated_exams=[{"model_number": 1, "questions": {"why": [deepcopy(item)]}}],
                 plans=[{"model_number": 1, "items": {"why": [plan]}}],
                 retrieved_chunks=chunks, assessment_profile={"domain": domain},
                 slot_lifecycle=initialize_slot_lifecycle([("why", 3)], 1))
    target = state["repair_manifest"][0]
    target["question_type"] = "why"
    target["recovery_v3"].update(plan=["REPAIR", "SWITCH_TASK"], fallback_sequence=["SWITCH_TASK"])

    def fake_step(**kwargs):
        payload = kwargs["payload"]
        assert payload["original_question"]["question"] == item["question"]
        assert payload["immutable_task_contract"]["task_id"] == plan["task_id"]
        assert payload["assigned_child_chunks"][0]["content"] == chunks[0]["content"]
        current = payload["current_question"]
        if not payload["dependent_synchronization"]:
            assert payload["findings"][0]["reason"] == verdict["reason"]
        changes = {"question": "Why do the price-change and rainfall-change cases represent different changes to the graph?",
                   "reference_answer": "Price varies along the base curve. Rainfall changes the held condition."}
        patch = {f: current.get(f) if outcome == "no_progress" else changes.get(f, current.get(f)) for f in kwargs["fields"]}
        return {"question_id": qid, "patch": patch, "repair_metadata": {}}, None, {}

    monkeypatch.setattr(multi_repair, "_call_step", fake_step)
    staged = repair_invalid_questions(state)
    if outcome == "no_progress":
        assert staged["repair_candidates"] == []
        assert staged["repair_manifest"][0]["recovery_v3"]["next_index"] == 1
        return
    assert len(staged["repair_candidates"]) == 1
    assert ({**state, **staged})["generated_exams"][0]["questions"]["why"][0]["question"] == item["question"]
    report = _pass_report(qid)
    if outcome == "assignment_violation":
        issue = {**_issue("wrong_variation", ["question"], "Changed required reasoning", "Preserve assignment"), "validator": "task_alignment"}
        report.update(all_pass=False, verdicts=[{**verdict, "failure_code": "wrong_variation",
                                                "required_fixes": [issue], "reason": issue["reason"]}])
    monkeypatch.setattr(multi_validator, "validate_exam_multi", lambda *_a, **_k: report)
    validated = validate_generated_questions({**state, **staged})
    final = validated["generated_exams"][0]["questions"]["why"][0]
    assert final["task_id"] == item["task_id"]
    if outcome == "pass":
        assert final["question"] != item["question"]
    else:
        assert final["question"] == item["question"]
        assert validated["repair_manifest"][0]["repair_type"] == "replace_assignment"


def test_mcq_conflict_reconciles_then_revalidates_with_production_nodes(monkeypatch, offline_routed_clients):
    question = _mcq()
    answer_issue = _issue("answer_inconsistent", ["solution_certificate"],
                          "Certificate says option A.", "Use option C.")
    quantity_issue = {**_issue("incorrect_option_mapping", ["solution_certificate"],
                               "Certificate mapping is stale.", "Use option C."),
                      "validator": "quantitative", "issue_id": "I-map"}
    verdict = {
        "question_id": question["question_id"], "action": "FIX_ANSWER",
        "validation_status": "FAIL", "failure_code": "answer_inconsistent",
        "fields_to_fix": ["solution_certificate"], "reason": answer_issue["reason"],
        "required_fixes": [answer_issue, quantity_issue],
        "repair_instruction_conflicts": [{"field": "solution_certificate",
                                           "instructions": ["Use A", "Use C"]}],
    }
    state = _state(question, verdict)
    provider_calls: list[str] = []

    def fake_structured(_client, prompt, **_kwargs):
        provider_calls.append(prompt)
        payload = json.loads(prompt.split("<REPAIR_DATA>\n", 1)[1].split("\n</REPAIR_DATA>", 1)[0])
        current = payload["questions"][0]["current_question"]
        agent = payload["repair_agent"]
        repaired = _certificate("C", "-10 matches option C.")
        if agent == "options":
            patch = {"options": dict(current["options"])}
        elif agent == "answer":
            patch = {"correct_answer": "C"}
        else:
            patch = {"solution_certificate": repaired}
        changes = [{
            "field": field,
            "previous_value": json.dumps(current.get(field), ensure_ascii=False, sort_keys=True),
            "new_value": json.dumps(value, ensure_ascii=False, sort_keys=True),
            "reason": f"{agent} synchronization.",
        } for field, value in patch.items()]
        return {"repairs": [{
            "question_id": question["question_id"],
            "patch": patch,
            "repair_metadata": {
                "modified_fields": list(patch),
                "changes": changes,
                "targeted_failure_codes": ["answer_inconsistent", "incorrect_option_mapping"],
            },
        }]}

    monkeypatch.setattr(multi_repair, "request_structured", fake_structured)
    first = repair_invalid_questions(state)
    assert first["question_repair_attempts"] == {"m1_mcq_4": 1}
    assert first["repair_manifest"][0]["status"] == "candidate_generated"
    assert len(provider_calls) == 3
    assert first["repair_candidates"][0]["repair_strategy"] == "recovery_v3_targeted_repair"

    monkeypatch.setattr(multi_validator, "validate_exam_multi", lambda *_a, **_k: _pass_report(question["question_id"]))
    final = validate_generated_questions({**state, **first})
    item = final["generated_exams"][0]["questions"]["mcq"][0]
    assert item["correct_answer"] == "C"
    assert item["options"] == question["options"]
    assert item["solution_certificate"]["matching_correct_option"] == "C"
    assert "option C" in item["solution_certificate"]["verification_method"]
    assert first["question_repair_attempts"] == {"m1_mcq_4": 1}


def test_tf5_descriptive_metadata_stages_atomically_and_reaches_revalidation(monkeypatch, offline_routed_clients):
    slot_id, qid = "m1_true_false_5", "model1_true_false_5"
    old_certificate = {
        "method": "old", "important_givens": ["(1,2,3)"],
        "calculation_steps": ["old"], "final_answer": "True", "units": "",
        "matching_correct_option": None, "verification_method": "old tuple",
    }
    question = {
        "question_id": qid, "slot_id": slot_id,
        "statement": "The tuple (1,2,3) satisfies the displayed system.",
        "answer": True, "solution_certificate": old_certificate,
    }
    issue = {
        "validator": "grounding", "validation_status": "FAIL",
        "failure_code": "unsupported", "fields_to_fix": ["statement"],
        "reason": "Use the source-backed tuple and equations.",
        "expected_fix": "Synchronize statement, answer and certificate.",
        "issue_id": "I-tf5-grounding",
    }
    verdict = {
        "question_id": qid, "action": "FIX_QUESTION", "validation_status": "FAIL",
        "failure_code": "unsupported", "fields_to_fix": ["statement"],
        "reason": issue["reason"], "required_fixes": [issue],
        "repair_instruction_conflicts": [],
    }
    state = {
        "job_id": "tf5-metadata-regression",
        "generated_exams": [{"model_number": 1, "questions": {"true_false": [deepcopy(question)]}}],
        "plans": [{"model_number": 1, "items": {"true_false": [_plan(slot_id, "true_false")]}}],
        "retrieved_chunks": [{"child_id": "c1", "content": "Use (-1,-5,7) in the displayed system."}],
        "assessment_profile": {"domain": "STEM"}, "difficulty": "easy",
        "repair_manifest": [{
            "model_number": 1, "slot_id": slot_id, "question_id": qid,
            "question_type": "true_false", "status": "invalid",
            "repair_type": "repair_question", "failure_code": "unsupported",
            "failure_reason": issue["reason"], "fields_to_fix": ["statement"],
            "verdict": verdict,
            "recovery_v3": {"version": "recovery-v3-task-alignment", "status": "ready",
                            "decision": "REPAIR", "reason": "localized defect",
                            "plan": ["REPAIR", "REGENERATE", "SWITCH_TASK"],
                            "fallback_sequence": ["REGENERATE", "SWITCH_TASK"],
                            "next_index": 0, "attempted_strategies": [], "decision_calls": 1},
        }],
        "question_repair_attempts": {}, "repair_replacement_memory": {},
        "repair_retry_seeds": {}, "repair_candidates": [], "validation_reports": [],
        "validation_ledger": {}, "validated_models": [], "pending_revalidation_ids": {},
        "warnings": [], "validation_repair_history": [], "repair_call_logs": [],
        "slot_lifecycle": initialize_slot_lifecycle([("true_false", 1)], 1),
    }
    new_certificate = {
        "method": "substitution", "important_givens": ["(-1,-5,7)"],
        "calculation_steps": ["first equation fails"], "final_answer": "False", "units": "",
        "matching_correct_option": None,
        "verification_method": "substitute (-1,-5,7) into all displayed equations",
    }

    def tf_repair(_client, prompt, **_kwargs):
        payload = json.loads(
            prompt.split("<REPAIR_DATA>\n", 1)[1].split("\n</REPAIR_DATA>", 1)[0]
        )["questions"][0]
        agent = payload["repair_agent"]
        current = payload["current_question"]
        if agent == "task_alignment":
            patch = {"statement": "The tuple (-1,-5,7) satisfies this displayed system: ..."}
        elif agent == "answer":
            patch = {"answer": False}
        else:
            patch = {"solution_certificate": new_certificate}
        changes = [{
            "field": field,
            "previous_value": json.dumps(current.get(field), ensure_ascii=False, sort_keys=True),
            "new_value": json.dumps(value, ensure_ascii=False, sort_keys=True),
            "reason": "Synchronize the atomic True/False claim.",
        } for field, value in patch.items()]
        return {"repairs": [{
            "question_id": qid, "patch": patch,
            "repair_metadata": {
                "modified_fields": list(patch), "changes": changes,
                "targeted_failure_codes": ["unsupported"],
            },
        }]}

    monkeypatch.setattr(multi_repair, "request_structured", tf_repair)
    staged = repair_invalid_questions(state)
    assert len(staged["repair_candidates"]) == 1
    called = []

    def pass_revalidation(*_args, **_kwargs):
        called.append(True)
        return _pass_report(qid)

    monkeypatch.setattr(multi_validator, "validate_exam_multi", pass_revalidation)
    completed = validate_generated_questions({**state, **staged})
    final = completed["generated_exams"][0]["questions"]["true_false"][0]
    assert called
    assert final["statement"].startswith("The tuple (-1,-5,7)")
    assert final["answer"] is False
    assert final["solution_certificate"] == new_certificate


def test_restart_uses_different_strategy_after_identical_candidate(monkeypatch):
    question = _mcq("q1", "m1_mcq_1")
    verdict = _issue("incorrect_answer", ["solution_certificate"], "Certificate is wrong.", "Fix it.")
    state = _state(question, verdict, attempts=1)
    state["repair_manifest"][0]["recovery_v3"].update(
        decision="REGENERATE", plan=["REGENERATE", "SWITCH_TASK"],
        fallback_sequence=["SWITCH_TASK"],
    )
    state["repair_replacement_memory"] = {"m1_mcq_1": {"force_alternative_strategy": True}}
    calls: list[dict] = []

    def regenerate(_state, staged_exam, _mn, qid, plan_by_slot, _sources):
        calls.append(deepcopy(plan_by_slot["m1_mcq_1"]))
        item = staged_exam["questions"]["mcq"][0]
        item["question"] = "g(x)=2x-1. Find g(3)."
        item["options"] = {"A": "5", "B": "4", "C": "6", "D": "7"}
        item["correct_answer"] = "A"
        item["solution_certificate"] = _certificate("A", "5 matches option A.")
        return True, []

    monkeypatch.setattr("app.online.validator._regenerate_plan_slot", regenerate)
    resumed = repair_invalid_questions(deepcopy(state))
    candidate = resumed["repair_candidates"][0]
    assert candidate["repair_strategy"] == "recovery_v3_regenerate_assignment"
    assert candidate["attempt"] == 2
    assert calls[0]["task_id"] == "task-m1_mcq_1"
    assert calls[0]["source_chunk_id"] == "c1"

    monkeypatch.setattr(multi_validator, "validate_exam_multi", lambda *_a, **_k: _pass_report("q1"))
    accepted = validate_generated_questions({**state, **resumed})
    assert accepted["generated_exams"][0]["questions"]["mcq"][0]["question"] == "g(x)=2x-1. Find g(3)."
    assert resumed["question_repair_attempts"] == {"m1_mcq_1": 2}


def test_terminal_slot_is_excluded_and_partial_assembly_keeps_three_questions(monkeypatch):
    questions = [_mcq(f"q{index}", f"m1_mcq_{index}") for index in range(1, 5)]
    plans = [{"model_number": 1, "items": {"mcq": [_plan(q["slot_id"]) for q in questions]}}]
    lifecycle = initialize_slot_lifecycle([("mcq", 4)], 1)
    for question in questions[:3]:
        lifecycle[question["slot_id"]].update({"generated": True, "validated": True,
                                                  "finalized": True, "terminal_status": "finalized"})
    lifecycle["m1_mcq_4"].update({"generated": True, "validated": False,
                                    "terminal_status": "repair_failed", "current_status": "FAILED_TO_REPAIR"})
    state = {
        "generated_exams": [{"model_number": 1, "questions": {"mcq": questions}}],
        "plans": plans, "slot_lifecycle": lifecycle,
        "validation_reports": [{"model_number": 1, "verdicts": [
            {"question_id": q["question_id"], "action": "PASS" if index < 4 else "FIX_ANSWER"}
            for index, q in enumerate(questions, start=1)
        ]}],
        "repair_manifest": [{"model_number": 1, "slot_id": "m1_mcq_4",
                             "status": "terminal_failure", "failure_code": "content_repair_budget_exhausted"}],
        "question_repair_attempts": {"m1_mcq_4": 3}, "invalid_questions": [],
        "validation_repair_history": [], "warnings": [],
    }
    assert graph._route_after_validation(state) == "assemble_exams"
    assembled = assemble_exams_node(state)
    public = assembled["generated_exams"][0]["questions"]["mcq"]
    assert [item["slot_id"] for item in public] == ["m1_mcq_1", "m1_mcq_2", "m1_mcq_3"]
    assert assembled["accepted_slot_ids"] == ["m1_mcq_1", "m1_mcq_2", "m1_mcq_3"]


def test_failed_generation_does_not_consume_completion_budget(monkeypatch):
    question = _mcq("q-fail", "m1_mcq_1")
    state = _state(question, _issue("incorrect_answer", ["solution_certificate"], "wrong", "fix"))
    provider_calls: list[str] = []
    monkeypatch.setattr(multi_repair, "repair_question_specialized", lambda **_kwargs: (
        provider_calls.append("targeted") or {
            "sent_ids": ["q-fail"], "repaired_ids": [], "failed_ids": ["q-fail"],
            "warnings": ["no candidate"], "repair_route": ["solution"],
            "repair_traces": [], "route_status": "READY",
        }
    ))
    monkeypatch.setattr("app.online.validator._regenerate_plan_slot", lambda *_a, **_k: (False, ["regeneration failed"]))
    monkeypatch.setattr(duplicate_pipeline, "_candidate_pool", lambda *_a, **_k: [])

    first = repair_invalid_questions(state)
    second = repair_invalid_questions({**state, **first})
    third = repair_invalid_questions({**state, **first, **second})
    resumed = repair_invalid_questions({**state, **first, **second, **third})

    assert first["question_repair_attempts"] == {"m1_mcq_1": 1}
    assert second["question_repair_attempts"] == {"m1_mcq_1": 2}
    assert third["question_repair_attempts"] == {"m1_mcq_1": 2}
    # A generation that produced no candidate is not a completed replacement;
    # it must not consume the inventory budget needed for the next eligible task.
    assert third["slot_completion_attempts"] == {}
    assert resumed["slot_completion_attempts"] == {}
    assert provider_calls == ["targeted"]
    assert graph._route_after_validation({**state, **third}) == "repair_invalid_questions"


def test_operational_failure_does_not_spend_content_attempt(monkeypatch):
    question = _mcq("q-op", "m1_mcq_1")
    state = _state(question, _issue("incorrect_answer", ["solution_certificate"], "wrong", "fix"))
    monkeypatch.setattr(multi_repair, "repair_question_specialized", lambda **_kwargs: {
        "sent_ids": ["q-op"], "repaired_ids": [], "failed_ids": ["q-op"],
        "warnings": ["provider timeout"], "repair_route": ["solution"],
        "repair_traces": [], "route_status": "READY", "operational_error": True,
    })
    result = repair_invalid_questions(state)
    assert result["question_repair_attempts"] == {}
    assert result["repair_manifest"][0]["status"] == "operational_retry_pending"
