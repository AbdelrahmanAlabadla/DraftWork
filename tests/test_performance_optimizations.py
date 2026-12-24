from __future__ import annotations
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app.llm import scheduler
from app.online import assessment_catalog, duplicate_judge, validator
from app.online import duplicate_pipeline


def test_shared_scheduler_never_exceeds_configured_job_ceiling(monkeypatch):
    monkeypatch.setattr(scheduler.config, "LLM_JOB_CONCURRENCY_LIMIT", 3)
    scheduler.reset_scheduler_for_tests()


def test_catalog_scheduler_shares_the_configured_job_ceiling(monkeypatch):
    monkeypatch.setattr(scheduler.config, "LLM_JOB_CONCURRENCY_LIMIT", 3)
    monkeypatch.setattr(scheduler.config, "MAX_PARALLEL_CATALOG_CALLS", 50)
    scheduler.reset_scheduler_for_tests()
    assert scheduler.scheduler_snapshot()["limit"] == 3
    assert scheduler.scheduler_snapshot(agent="assessment_compiler")["limit"] == 3
    scheduler.reset_scheduler_for_tests()
    active = 0
    peak = 0
    lock = threading.Lock()

    def work():
        nonlocal active, peak
        with scheduler.llm_request_slot(agent="test", operation="bounded"):
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with lock:
                active -= 1

    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(lambda _index: work(), range(12)))

    assert peak == 3
    assert scheduler.scheduler_snapshot("__unscoped__")["peak"] == 3
    assert scheduler.scheduler_snapshot("__unscoped__")["completed"] == 12
    scheduler.reset_scheduler_for_tests()


def _parent_chunks(parent_count: int) -> list[dict]:
    return [
        {
            "child_id": f"p{parent}-c{child}", "parent_id": f"p{parent}",
            "parent_title": f"Section {parent}", "chunk_title": f"Part {child}",
            "content": "x" * (parent + child + 1),
        }
        for parent in range(parent_count)
        for child in range((parent % 4) + 1)
    ]


@pytest.mark.parametrize("parent_count", [2, 4, 5, 20, 100])
def test_catalog_batches_pack_at_most_three_chunks_in_source_order(parent_count):
    chunks = _parent_chunks(parent_count)
    batches = assessment_catalog._balanced_catalog_batches(chunks, 99)
    assert len(batches) == (len(chunks) + 2) // 3
    assert [row["child_id"] for batch in batches for row in batch] == [
        row["child_id"] for row in chunks
    ]
    assert all(1 <= len(batch) <= 3 for batch in batches)


def test_catalog_batches_respect_partial_selection_and_skip_empty_parents():
    all_chunks = _parent_chunks(4)
    selected_ids = {"p0-c0", "p1-c1", "p2-c0", "p2-c1", "p2-c2"}
    selected = [row for row in all_chunks if row["child_id"] in selected_ids]
    batches = assessment_catalog._balanced_catalog_batches(selected)
    assert [[row["child_id"] for row in batch] for batch in batches] == [
        ["p0-c0", "p1-c1"], ["p2-c0", "p2-c1", "p2-c2"]
    ]
    assert all(row["parent_id"] != "p3" for batch in batches for row in batch)


def test_catalog_batch_membership_is_stable_across_selection_order():
    chunks = _parent_chunks(5)
    for index, chunk in enumerate(chunks):
        chunk["child_order"] = index
    reversed_chunks = list(reversed(chunks))

    assert assessment_catalog._catalog_source_membership(chunks) == (
        assessment_catalog._catalog_source_membership(reversed_chunks)
    )
    assert [
        row["child_id"]
        for batch in assessment_catalog._balanced_catalog_batches(reversed_chunks)
        for row in batch
    ] == [row["child_id"] for row in chunks]


def test_parent_relationship_changes_compiler_cache_identity():
    chunks = [
        {"child_id": "c1", "parent_id": "p1"},
        {"child_id": "c2", "parent_id": "p1"},
    ]
    regrouped = [
        {"child_id": "c1", "parent_id": "p1"},
        {"child_id": "c2", "parent_id": "p2"},
    ]
    membership_one = assessment_catalog._catalog_source_membership(chunks)
    membership_two = assessment_catalog._catalog_source_membership(regrouped)
    assert membership_one != membership_two
    base = {"batching": assessment_catalog.CATALOG_BATCHING_VERSION}
    first = assessment_catalog.compiler_cache_key("doc", ["c1", "c2"], {
        **base, "membership": str(membership_one),
    })
    second = assessment_catalog.compiler_cache_key("doc", ["c1", "c2"], {
        **base, "membership": str(membership_two),
    })
    legacy = assessment_catalog.compiler_cache_key("doc", ["c1", "c2"], {})
    assert first != second != legacy


def test_dynamic_usage_index_tracks_slots_and_questions():
    plans = [{"model_number": 1, "items": {"mcq": [
        {"slot_id": "s1", "task_id": "t1"},
        {"slot_id": "s2", "task_id": "t1"},
        {"slot_id": "s3", "task_id": "t2"},
    ]}}]
    exams = [{"model_number": 1, "questions": {"mcq": [
        {"slot_id": "s1", "question_id": "q1"},
        {"slot_id": "s2", "question_id": "q2"},
    ]}}]
    usage = assessment_catalog.build_task_usage_index(plans, exams)
    assert usage["t1"] == {
        "count": 2, "slot_ids": ["s1", "s2"], "question_ids": ["q1", "q2"]
    }
    assert usage["t2"]["count"] == 1


def test_duplicate_validator_runs_thirteen_independent_batches_with_ten_workers(monkeypatch):
    pairs = [{
        "pair_id": f"pair_{index}",
        "left": {"question_id": f"q{index}a", "question_type": "why",
                 "stem": f"Left {index}", "answer": f"Answer L{index}"},
        "right": {"question_id": f"q{index}b", "question_type": "why",
                  "stem": f"Right {index}", "answer": f"Answer R{index}"},
    } for index in range(13)]
    monkeypatch.setattr(
        duplicate_judge, "shortlist_duplicate_pairs",
        lambda _exam, *_args, **_kwargs: (pairs, {"candidate_count": 13}),
    )
    monkeypatch.setattr(duplicate_judge, "DUPLICATE_VALIDATOR_BATCH_SIZE", 1)
    monkeypatch.setattr(duplicate_judge, "MAX_PARALLEL_DUPLICATE_VALIDATOR_CALLS", 10)
    monkeypatch.setattr(duplicate_judge, "create_llm_client", lambda: SimpleNamespace(last_usage={}))
    active = 0
    peak = 0
    calls = 0
    lock = threading.Lock()

    def fake_request(_client, _prompt, **kwargs):
        nonlocal active, peak, calls
        with lock:
            active += 1
            calls += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return {"verdicts": [{
            "pair_id": kwargs["expected_ids"][0],
            **{field: "no" for field in duplicate_judge.SEMANTIC_FACT_FIELDS},
        }]}

    monkeypatch.setattr(duplicate_judge, "request_structured", fake_request)
    result = duplicate_judge.review_duplicate_candidates({"questions": {}})
    assert calls == 13
    assert peak == 10
    assert [row["pair_id"] for row in result["pair_verdicts"]] == [
        pair["pair_id"] for pair in pairs
    ]


def test_validation_ledger_reuses_unchanged_failed_verdict(monkeypatch):
    calls: list[list[str] | None] = []

    def fake_validate(_exam, question_ids, _plans, _sources, *_args):
        ids = list(question_ids) if question_ids is not None else None
        calls.append(ids)
        return {
            "model_number": 1, "all_pass": False, "warnings": [], "coverage": [],
            "verdicts": [{
                "question_id": "q1", "question_valid": False,
                "answer_valid": True, "action": "FIX_QUESTION",
                "fields_to_fix": ["question"], "failure_code": "clarity",
                "expected_results": [], "reason": "unclear", "expected_fix": "clarify",
                "validation_role": "general",
            }],
        }

    monkeypatch.setattr(validator, "_validate_with_context", fake_validate)
    state = {
        "generated_exams": [{"model_number": 1, "questions": {"why": [{
            "slot_id": "s1", "question_id": "q1", "question": "Why?",
            "reference_answer": "Because.",
        }]}}],
        "plans": [{"model_number": 1, "items": {"why": [{
            "slot_id": "s1", "question_type": "why", "task_id": "t1",
            "source_chunk_id": "c1", "support_chunk_ids": [],
        }]}}],
        "retrieved_chunks": [{"child_id": "c1", "content": "Evidence"}],
        "validation_reports": [], "validated_models": [],
        "question_repair_attempts": {}, "pending_revalidation_ids": {},
        "repair_manifest": [], "repair_candidates": [], "warnings": [],
    }
    state.update(validator.validate_generated_questions(state))
    assert len(calls) == 1
    state.update(validator.validate_generated_questions(state))
    assert len(calls) == 1
    state["generated_exams"][0]["questions"]["why"][0]["question"] = "Why exactly?"
    state.update(validator.validate_generated_questions(state))
    assert len(calls) == 2
    assert calls[-1] == ["q1"]


def test_specialized_validator_findings_share_one_repair_record():
    general = {"model_number": 1, "coverage": [], "warnings": [], "verdicts": [{
        "question_id": "q4", "action": "FIX_OPTIONS", "failure_code": "options",
        "fields_to_fix": ["options"], "reason": "bad options", "expected_fix": "replace",
        "validation_role": "general",
    }]}
    quantitative = {"model_number": 1, "coverage": [], "warnings": [], "verdicts": [{
        "question_id": "q4", "action": "FIX_ANSWER", "failure_code": "incorrect_calculation",
        "fields_to_fix": ["solution_steps"], "reason": "bad step", "expected_fix": "recalculate",
        "validation_role": "stem_quantitative",
    }]}
    merged = validator._merge_role_reports(general, quantitative)
    verdict = merged["verdicts"][0]
    assert verdict["validation_role"] == "combined"
    assert verdict["fields_to_fix"] == ["options", "solution_steps"]
    assert [item["validator"] for item in verdict["required_fixes"]] == [
        "general", "stem_quantitative",
    ]


def test_independent_repair_jobs_overlap_and_merge_by_slot(monkeypatch):
    barrier = threading.Barrier(2)

    def fake_serial(local_state):
        target = dict(local_state["repair_manifest"][0])
        barrier.wait(timeout=2)
        target["status"] = "candidate_generated"
        slot = target["slot_id"]
        return {
            "repair_manifest": [target], "repair_candidates": [{"slot_id": slot}],
            "question_repair_attempts": {slot: 1}, "repair_replacement_memory": {},
            "repair_retry_seeds": {}, "validation_repair_history": [{"slot_id": slot}],
            "validated_models": [], "warnings": [], "eval_stats": None,
        }

    monkeypatch.setattr(validator, "_repair_invalid_questions_serial", fake_serial)
    state = {
        "repair_manifest": [
            {"model_number": 1, "slot_id": "s1", "question_type": "why", "status": "invalid"},
            {"model_number": 1, "slot_id": "s2", "question_type": "equation", "status": "invalid"},
        ],
        "question_repair_attempts": {}, "repair_replacement_memory": {},
        "repair_retry_seeds": {}, "validation_repair_history": [],
        "validated_models": [1], "warnings": [],
    }
    result = validator.repair_invalid_questions(state)
    assert [item["slot_id"] for item in result["repair_candidates"]] == ["s1", "s2"]
    assert all(item["status"] == "candidate_generated" for item in result["repair_manifest"])


def test_independent_candidate_revalidations_overlap_and_commit_separately(monkeypatch):
    scopes = []
    monkeypatch.setattr(
        "app.online.duplicate_pipeline.scan_exam_duplicates",
        lambda _state: {"duplicate_reports": []},
    )
    monkeypatch.setattr(
        "app.online.duplicate_judge.review_duplicate_candidates",
        lambda _exam, **kwargs: {
            "candidate_pairs": [], "pair_verdicts": [], "duplicate_groups": [],
            "similarity_distribution": {}, "usage": {},
            "fact_cache": kwargs.get("fact_cache") or {},
            "fact_cache_hits": 0, "fact_cache_misses": 0,
        },
    )

    def fake_validate(exam, question_ids, *_args):
        ids = list(question_ids)
        scopes.append(ids)
        return {"model_number": 1, "all_pass": True, "warnings": [], "coverage": [],
                "verdicts": [{"question_id": qid, "action": "PASS",
                              "validation_role": "general", "fields_to_fix": []}
                             for qid in ids]}

    monkeypatch.setattr(validator, "_validate_with_context", fake_validate)
    active_exam = {"model_number": 1, "questions": {"why": [
        {"slot_id": "s1", "question_id": "q1", "question": "old 1", "reference_answer": "a"},
        {"slot_id": "s2", "question_id": "q2", "question": "old 2", "reference_answer": "b"},
    ]}}
    plans = [{"model_number": 1, "items": {"why": [
        {"slot_id": "s1", "question_type": "why"},
        {"slot_id": "s2", "question_type": "why"},
    ]}}]
    candidates = []
    for index in (1, 2):
        staged = {"model_number": 1, "questions": {"why": [
            {"slot_id": f"s{index}", "question_id": f"q{index}",
             "question": f"new {index}", "reference_answer": "ok"},
        ]}}
        candidates.append({"model_number": 1, "slot_id": f"s{index}",
                           "question_id": f"q{index}", "question_type": "why",
                           "exam": staged, "plans": plans, "attempt": 1})
    state = {
        "generated_exams": [active_exam], "plans": plans, "repair_candidates": candidates,
        "repair_manifest": [
            {"model_number": 1, "slot_id": "s1", "status": "invalid"},
            {"model_number": 1, "slot_id": "s2", "status": "invalid"},
        ],
        "validated_models": [1], "validation_reports": [], "warnings": [],
    }
    result = validator.validate_generated_questions(state)
    assert [item["question"] for item in result["generated_exams"][0]["questions"]["why"]] == [
        "new 1", "new 2",
    ]
    assert scopes == [["q1", "q2"]]
    assert all(item["status"] == "resolved" for item in result["repair_manifest"])


def test_replacement_selector_decides_after_metadata_differences(monkeypatch, offline_routed_clients):
    from app.llm import client as llm_client

    monkeypatch.setattr(
        llm_client, "request_structured",
        lambda *_args, **_kwargs: {
            "replacement_task_id": "different",
            "slot_to_replace": "replace",
            "checked_against_active_slots": True,
        },
    )
    candidates = [
        {"task_id": "same", "concept": "motion", "target": "distance",
         "task_operation": "calculate", "reasoning_mode": "substitution"},
        {"task_id": "different", "concept": "motion", "target": "time",
         "task_operation": "rearrange", "reasoning_mode": "algebra"},
    ]
    active = [{"slot_id": "conflict", "task_id": "old", "concept": "motion",
               "target": "distance", "task_operation": "calculate",
               "reasoning_mode": "substitution"}]
    chosen, context = duplicate_pipeline._select_replacement_candidate(
        slot_id="replace", qtype="word_problem", conflict_slots=["conflict"],
        conflict_edges=[{"reason": "same target and reasoning"}], candidates=candidates,
        active_items=active, blacklist=set(), previous_failures=[],
        allow_semantic_overlap_candidates=True,
    )
    assert chosen["task_id"] == "different"
    assert context.get("selection_source") != "deterministic_conflict_ranking"
    assert context["agent_choice"]["replacement_task_id"] == "different"


def test_catalog_cache_key_ignores_unrelated_module_bytes(monkeypatch):
    before = assessment_catalog.catalog_cache_key("doc", ["c1"])
    monkeypatch.setattr(assessment_catalog.Path, "read_bytes", lambda _self: b"unrelated logging")
    assert assessment_catalog.catalog_cache_key("doc", ["c1"]) == before


def test_catalog_prompt_has_no_task_quota_with_three_chunk_batch_cap():
    prompt = assessment_catalog._catalog_prompt(
        "source", "en", ["c1"], domain_type="stem", subject="mathematics"
    )
    assert "no more than" not in prompt.casefold()
    assert "minimum, quota, or maximum" in prompt
    chunks = _parent_chunks(3)
    batches = assessment_catalog._balanced_catalog_batches(chunks, 99)
    assert [len(batch) for batch in batches] == [3, 3]


def test_catalog_finalizer_does_not_truncate_at_legacy_48_task_cap():
    tasks = [{
        "knowledge_anchor": f"knowledge {index}", "topic": "math",
        "concept": f"concept {index}", "relationship": None,
        "task_operation": "solve", "student_work_product": "answer",
        "target": f"target {index}", "reasoning_mode": "quantitative_reasoning",
        "allowed_question_types": ["equation"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "allowed_variations": [], "variable_givens": [],
        "complexity_boundaries": [], "exact_source_instance": False,
        "scenario_family": None, "text_answerable": True,
        "native_difficulty": "easy", "reasoning_depth": "easy",
        "reasoning_requirements": ["solve"], "prerequisites": [],
    } for index in range(60)]
    finalized = assessment_catalog._finalize_catalog(
        {"assessment_profile": {}, "tasks": tasks, "fitb_bank": []},
        key="k", processed_document_key="doc", selected_chunk_ids=["c1"], usage=None,
    )
    assert len(finalized["tasks"]) == 60


def test_catalog_batches_split_before_input_budget_and_keep_whole_evidence(monkeypatch):
    monkeypatch.setattr(assessment_catalog.config, "GENERATION_CONTEXT_TOKENS", 78000)
    chunks = [
        {"child_id": f"c{i}", "parent_id": f"p{i}", "child_order": i, "content": str(i) * 15000}
        for i in range(3)
    ]
    batches = assessment_catalog._balanced_catalog_batches(chunks)
    assert [len(batch) for batch in batches] == [1, 1, 1]
    for batch, child in zip(batches, chunks, strict=True):
        registry = json.loads(assessment_catalog._catalog_evidence_registry(batch, "batch"))
        assert registry["allowed_child_chunks"][0]["text"] == child["content"]
        assert registry["allowed_child_chunks"][0]["source_chunk_id"] == child["child_id"]
