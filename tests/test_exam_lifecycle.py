from __future__ import annotations

import json
import os
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import repositories
from app.api.main import app
from app.jobs import tasks as task_module
from tests.auth_fakes import stub_signed_in


EXAM_ID = "exam_canonical123"
JOB_ID = "22222222-2222-4222-8222-222222222222"
DOCUMENT_ID = "33333333-3333-4333-8333-333333333333"
SESSION_ID = "11111111-1111-4111-8111-111111111111"


def _session(monkeypatch):
    stub_signed_in(monkeypatch)
    value = {"id": SESSION_ID}
    monkeypatch.setattr(
        "app.api.session_middleware.repositories.resolve_session", lambda _token: value
    )
    monkeypatch.setattr(
        "app.api.session_middleware.repositories.create_session", lambda _token: value
    )


def test_generate_request_returns_the_precreated_exam_id(monkeypatch):
    _session(monkeypatch)

    class Storage:
        def read_json(self, _key):
            return {"sections": [{"child_ids": ["c1"]}]}

    monkeypatch.setattr(
        repositories,
        "get_document_for_session",
        lambda *_args, **_kwargs: {
            "id": DOCUMENT_ID,
            "status": "ready",
            "structure_storage_key": "structure.json",
        },
    )
    monkeypatch.setattr("app.api.job_routes.get_file_storage", lambda: Storage())
    monkeypatch.setattr(
        repositories,
        "create_generation_job",
        lambda **_kwargs: {
            "id": JOB_ID,
            "exam_id": EXAM_ID,
            "status": "queued",
            "_idempotency_reused": False,
        },
    )
    monkeypatch.setattr("app.api.job_routes.job_service.enqueue_generation", lambda _job: None)
    monkeypatch.setattr(repositories, "mark_job_dispatched", lambda _job: None)

    response = TestClient(app).post(
        f"/api/v1/documents/{DOCUMENT_ID}/exam-jobs",
        json={"mcq_count": 1, "child_ids": ["c1"]},
    )

    assert response.status_code == 202
    assert response.json()["exam_id"] == EXAM_ID


def _questions(qtype: str, count: int):
    if qtype == "fill_in_the_blank":
        return {"word_bank": [], "items": []}
    return [
        {"question_id": f"model1_{qtype}_{index}", "slot_id": f"m1_{qtype}_{index}"}
        for index in range(1, count + 1)
    ]


def test_zero_accepted_question_count_drives_empty_exam_guard():
    assert task_module._accepted_question_count({
        "quality_summary": {
            "requested": 23, "generated": 23, "accepted": 0,
            "valid": 0, "failed": 23,
        },
    }) == 0


def test_twenty_one_of_twenty_three_preserves_partial_count():
    assert task_module._accepted_question_count({
        "quality_summary": {
            "requested": 23, "generated": 23, "accepted": 21,
            "valid": 21, "failed": 2,
        },
    }) == 21


def test_partial_exam_is_saved_with_shortage_and_same_id(monkeypatch):
    request = {
        "exam_id": EXAM_ID,
        "tasks": [
            ["mcq", 7], ["true_false", 5], ["fill_in_the_blank", 5],
            ["definition", 3], ["why", 3],
        ],
        "num_models": 1,
        "child_ids": ["c1"],
        "difficulty": "easy",
        "metadata": {},
    }
    job = {
        "document_id": DOCUMENT_ID, "session_id": SESSION_ID,
        "request_data": request, "claim_generation": 1, "checkpoint_revision": 0,
    }
    document = {
        "id": DOCUMENT_ID,
        "active_index_job_id": "index-job",
        "stats": {"processed_document_key": "cache", "domain_type": "stem", "subject": "math"},
    }
    saved = {}
    audit_events = []
    monkeypatch.setattr(task_module.repositories, "claim_job", lambda *_args: job)
    monkeypatch.setattr(task_module.repositories, "get_document", lambda *_args: document)
    monkeypatch.setattr(task_module.repositories, "get_exam_id_for_job", lambda *_args: EXAM_ID)
    monkeypatch.setattr(task_module.repositories, "update_job_progress", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        task_module.repositories, "load_generation_checkpoint", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(task_module.repositories, "job_is_cancelled", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(task_module.repositories, "complete_generation_job", lambda *args, **kwargs: saved.update(kwargs) or True)
    monkeypatch.setattr(
        task_module.repositories,
        "append_exam_audit_event",
        lambda exam_id, **kwargs: audit_events.append({"exam_id": exam_id, **kwargs}),
    )
    monkeypatch.setattr(task_module.evaluation_store, "save_evaluation", lambda **_kwargs: None)
    monkeypatch.setattr(task_module, "_heartbeat", lambda *_args: nullcontext())

    def generated(*_args, **kwargs):
        questions = {
            "mcq": _questions("mcq", 7),
            "true_false": _questions("true_false", 5),
            "fill_in_the_blank": _questions("fill_in_the_blank", 0),
            "definition": _questions("definition", 3),
            "why": _questions("why", 3),
        }
        kwargs["audit_callback"](
            "generation", "questions_generated", {"generated_exams": [{"questions": questions}]}
        )
        kwargs["audit_callback"](
            "general_validation", "validation_completed", {"verdicts": [{"action": "PASS"}]}
        )
        kwargs["audit_callback"](
            "repair", "repair_completed", {"validation_repair_history": []}
        )
        kwargs["audit_callback"](
            "duplicate_scan", "duplicate_scan_completed", {
                "candidate_pairs": [], "pair_verdicts": [], "fact_cache_hits": 0,
            }
        )
        return {
            "exams": [{"model_number": 1, "questions": questions, "markdown": "exam"}],
            "warnings": [],
            "planning_issues": [{
                "question_type": "fill_in_the_blank",
                "requested_count": 5,
                "supported_count": 0,
                "reason": "The unique catalog has too few distinct grounded tasks.",
            }],
            "assessment_profile": {"domain": "STEM", "subject": "math"},
            "quality_summary": {"requested": 23, "valid": 18, "missing": 5, "invalid": 0},
            "document_language": "en",
            "complete": False,
            "status": "needs_attention",
            "eval": {},
        }

    monkeypatch.setattr(task_module, "generate_exams", generated)

    response = task_module.generate_exam.run(JOB_ID)

    assert response["exam_id"] == EXAM_ID
    assert response["exam_status"] == "partial"
    assert saved["exam_id"] == EXAM_ID
    assert saved["status"] == "partial"
    assert len(saved["exams"][0]["questions"]["mcq"]) == 7
    shortage = next(item for item in saved["warnings"] if isinstance(item, dict))
    assert shortage == {
        "type": "question_shortage",
        "question_type": "fill_in_the_blank",
        "requested_count": 5,
        "generated_count": 0,
        "missing_count": 5,
        "requested": 5,
        "generated": 0,
        "missing": 5,
        "reason": "missing_questions",
        "catalog_supported_count": 0,
        "catalog_shortage_count": 5,
        "catalog_shortage_reason": "The unique catalog has too few distinct grounded tasks.",
    }
    assert saved["metadata"]["question_shortages"] == [shortage]
    assert saved["metadata"]["original_request"] == {
        "total": 23,
        "question_counts": {
            "mcq": 7, "true_false": 5, "fill_in_the_blank": 5,
            "definition": 3, "why": 3,
        },
        "num_models": 1,
    }
    assert {event["stage"] for event in audit_events} >= {
        "generation", "general_validation", "repair", "duplicate_scan"
    }
    generated_event = next(event for event in audit_events if event["stage"] == "generation")
    assert generated_event["payload"]["generated_exams"][0]["questions"]["mcq"]


def test_replay_job_restores_generated_checkpoint_before_validation_only(monkeypatch):
    request = {
        "exam_id": EXAM_ID,
        "tasks": [["mcq", 1]], "num_models": 1, "child_ids": ["c1"],
        "difficulty": "mix", "metadata": {}, "replay_source_job_id": "source-job",
    }
    job = {
        "document_id": DOCUMENT_ID, "session_id": SESSION_ID,
        "request_data": request, "claim_generation": 1, "checkpoint_revision": 0,
    }
    document = {
        "id": DOCUMENT_ID, "active_index_job_id": "index-job",
        "stats": {"processed_document_key": "cache", "domain_type": "stem", "subject": "math"},
    }
    events = []
    source_state = {
        "plans": [{"model_number": 1, "items": {"mcq": [{"slot_id": "m1_mcq_1"}]}}],
        "generated_exams": [{"model_number": 1, "questions": {"mcq": [
            {"question_id": "model1_mcq_1", "slot_id": "m1_mcq_1"},
        ]}}],
        "retrieved_chunks": [{"child_id": "c1"}], "assessment_catalog": {"cache_key": "catalog"},
        "assessment_catalog_key": "catalog",
    }
    monkeypatch.setattr(task_module.repositories, "claim_job", lambda *_args: job)
    monkeypatch.setattr(task_module.repositories, "get_document", lambda *_args: document)
    monkeypatch.setattr(task_module.repositories, "get_exam_id_for_job", lambda *_args: EXAM_ID)
    monkeypatch.setattr(task_module.repositories, "update_job_progress", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        task_module.repositories, "load_generation_replay_checkpoint",
        lambda **_kwargs: (source_state, {"source_job_id": "source-job", "source_checkpoint_revision": 5}),
    )
    monkeypatch.setattr(task_module.repositories, "job_is_cancelled", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(task_module.repositories, "complete_generation_job", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        task_module.repositories, "append_exam_audit_event",
        lambda exam_id, **kwargs: events.append({"exam_id": exam_id, **kwargs}),
    )
    monkeypatch.setattr(task_module.evaluation_store, "save_evaluation", lambda **_kwargs: None)
    monkeypatch.setattr(task_module, "_heartbeat", lambda *_args: nullcontext())
    monkeypatch.setattr(
        "app.online.assessment_catalog.validate_plan_catalog_bindings", lambda *_args: [],
    )
    monkeypatch.setattr("app.online.multi_validator.clear_job_validation_cache", lambda *_args: None)

    def validate_only(*_args, **kwargs):
        restored = kwargs["resume_state"]
        assert restored["generated_exams"] == source_state["generated_exams"]
        assert restored["plans"] == source_state["plans"]
        return {
            "exams": restored["generated_exams"], "warnings": [], "planning_issues": [],
            "assessment_profile": {}, "quality_summary": {"requested": 1, "valid": 1},
            "document_language": "ar", "complete": True, "status": "completed", "eval": {},
        }

    monkeypatch.setattr(task_module, "generate_exams", validate_only)
    response = task_module.generate_exam.run(JOB_ID)

    assert response["exam_status"] == "complete"
    assert events[0]["stage"] == "replay"
    assert events[0]["event_type"] == "questions_generated"
    assert events[0]["payload"]["replay_provenance"]["source_job_id"] == "source-job"


def test_lifecycle_migration_keeps_failed_exam_and_audit_rows():
    migration = (
        Path(__file__).parents[1]
        / "migrations" / "versions" / "0004_exam_lifecycle_audit.py"
    ).read_text(encoding="utf-8")
    assert "'failed'" in migration
    assert "CREATE TABLE exam_audit_events" in migration
    assert "REFERENCES exams(id)" in migration


def test_completed_full_exam_has_no_shortage_warning():
    result = {
        "exams": [{
            "model_number": 1,
            "questions": {"mcq": _questions("mcq", 2)},
        }],
        "planning_issues": [],
        "complete": True,
    }
    assert task_module._question_shortage_warnings(result, [("mcq", 2)], 1) == []


def test_persistence_integrity_rejects_nonfinal_question_in_payload():
    result = {
        "exams": [{
            "model_number": 1,
            "questions": {"mcq": [
                {"slot_id": "m1_mcq_1", "question_id": "model1_mcq_1"},
                {"slot_id": "m1_mcq_2", "question_id": "model1_mcq_2"},
            ]},
        }],
        "slot_lifecycle": {
            "m1_mcq_1": {
                "validated": True, "finalized": True,
                "terminal_status": "finalized", "failure_code": None,
            },
            "m1_mcq_2": {
                "validated": True, "finalized": False,
                "terminal_status": "repair_failed",
                "failure_code": "repair_exhausted",
            },
        },
    }

    with pytest.raises(RuntimeError, match="persistence integrity failure"):
        task_module._assert_persisted_exam_integrity(result)


def test_persistence_integrity_accepts_exact_authoritative_set():
    result = {
        "exams": [{
            "model_number": 1,
            "questions": {"mcq": [
                {"slot_id": "m1_mcq_1", "question_id": "model1_mcq_1"},
            ]},
        }],
        "slot_lifecycle": {
            "m1_mcq_1": {
                "validated": True, "finalized": True,
                "terminal_status": "finalized", "failure_code": None,
            },
            "m1_mcq_2": {
                "validated": False, "finalized": False,
                "terminal_status": "validation_failed",
                "failure_code": "validation_blocked",
            },
        },
    }

    task_module._assert_persisted_exam_integrity(result)


def test_difficulty_warning_never_recalculates_requested_total_from_survivors():
    warning = task_module._difficulty_fallback_warnings({
        "slot_lifecycle": {
            f"m1_mcq_{index}": {"terminal_status": "finalized"}
            for index in range(1, 20)
        },
        "semantic_identities": [
            {
                "slot_id": f"m1_mcq_{index}",
                "requested_difficulty": "easy",
                "actual_difficulty": "easy" if index < 19 else "medium",
                "difficulty_fallback_reason": (
                    None if index < 19 else "source did not support safe simplification"
                ),
            }
            for index in range(1, 20)
        ],
    })[0]
    assert warning["type"] == "difficulty_fallback"
    assert warning["reason"] == "difficulty_substitution"
    assert "requested_count" not in warning
    assert "message" not in warning


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_frontend_opens_partial_exam_and_never_builds_undefined_path(tmp_path):
    source = Path(__file__).parents[1] / "FrontEnd" / "js" / "exam-lifecycle.js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        source.read_text(encoding="utf-8").replace('./i18n.js', './i18n.mjs'),
        encoding="utf-8",
    )
    i18n_source = Path(__file__).parents[1] / "FrontEnd" / "js" / "i18n.js"
    (tmp_path / "i18n.mjs").write_text(i18n_source.read_text(encoding="utf-8"), encoding="utf-8")
    script = """
globalThis.localStorage = {getItem: () => 'en', setItem: () => {}};
const lifecycle = await import(process.env.MODULE_URL);
const examId = lifecycle.resolveExamId(
  {exam_id: 'exam_fixed'},
  {status: 'completed', result: {status: 'partial', exam_id: 'exam_fixed'}}
);
const summary = lifecycle.partialExamSummary({
  status: 'partial',
  metadata: {quality_summary: {requested: 23, valid: 18}},
  warnings: [{type: 'question_shortage', question_type: 'fill_in_the_blank', missing_count: 5}]
});
const fullSummary = lifecycle.partialExamSummary({status: 'complete', warnings: []});
const fullMessage = lifecycle.completionSummaryMessage({
  status: 'complete', metadata: {original_request: {total: 23}, quality_summary: {valid: 23}}
});
const partialMessage = lifecycle.completionSummaryMessage({
  status: 'partial', metadata: {original_request: {total: 23}, quality_summary: {valid: 19}}
});
let undefinedRejected = false;
try { lifecycle.examResourcePath(undefined); } catch (_) { undefinedRejected = true; }
console.log(JSON.stringify({examId, path: lifecycle.examResourcePath(examId), summary, fullSummary, fullMessage, partialMessage, undefinedRejected}));
"""
    module_url = module.resolve().as_uri()
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "MODULE_URL": module_url},
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["path"] == "/exams/exam_fixed"
    assert result["summary"]["generated"] == 18
    assert result["fullSummary"] is None
    assert "23 of 23" in result["fullMessage"]
    assert "19 of 23" in result["partialMessage"] and "4" in result["partialMessage"]
    assert result["undefinedRejected"] is True


@pytest.mark.skipif(NODE is None, reason="node not available")
@pytest.mark.parametrize("language", ["en", "ar"])
def test_partial_exam_warning_uses_ui_language_and_dynamic_values(tmp_path, language):
    frontend = Path(__file__).parents[1] / "FrontEnd" / "js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        (frontend / "exam-lifecycle.js").read_text(encoding="utf-8")
        .replace('./i18n.js', './i18n.mjs'),
        encoding="utf-8",
    )
    (tmp_path / "i18n.mjs").write_text(
        (frontend / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    script = """
globalThis.localStorage = {getItem: () => process.env.UI_LANG, setItem: () => {}};
const warning = {hidden: true, textContent: ''};
globalThis.document = {getElementById: () => warning};
const lifecycle = await import(process.env.MODULE_URL);
lifecycle.renderPartialExamWarning({
  status: 'partial',
  metadata: {quality_summary: {requested: 23, valid: 18}},
  warnings: [{
    type: 'question_shortage', question_type: 'fill_in_the_blank',
    requested_count: 5, generated_count: 0, missing_count: 5,
    missing_slot_ids: ['m1_fill_in_the_blank_4'],
    reason: 'No compatible finalized catalog tasks were available', stage: 'planning'
  }]
});
console.log(JSON.stringify(warning));
"""
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
        env={**os.environ, "MODULE_URL": module.resolve().as_uri(), "UI_LANG": language},
    )
    assert process.returncode == 0, process.stderr
    rendered = json.loads(process.stdout)["textContent"]
    assert "18" in rendered and "23" in rendered and "5" in rendered
    if language == "en":
        assert "Fill-in-the-Blank" in rendered
        assert "Missing question: Fill-in-the-Blank #4" in rendered
        assert "m1_fill_in_the_blank_4" not in rendered
        assert not any("\u0600" <= char <= "\u06ff" for char in rendered)
    else:
        assert "ملء الفراغ" in rendered
        assert "المفقود" in rendered
        assert "Your exam" not in rendered and "Fill-in" not in rendered


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_partial_exam_warning_never_renders_empty_missing_details(tmp_path):
    frontend = Path(__file__).parents[1] / "FrontEnd" / "js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        (frontend / "exam-lifecycle.js").read_text(encoding="utf-8")
        .replace('./i18n.js', './i18n.mjs'), encoding="utf-8",
    )
    (tmp_path / "i18n.mjs").write_text(
        (frontend / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    script = """
globalThis.localStorage = {getItem: () => 'en', setItem: () => {}};
const warning = {hidden: true, textContent: ''};
globalThis.document = {getElementById: () => warning};
const lifecycle = await import(process.env.MODULE_URL);
lifecycle.renderPartialExamWarning({
  status: 'partial', metadata: {quality_summary: {requested: 19, valid: 17}}, warnings: []
});
console.log(warning.textContent);
"""
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True,
        text=True, encoding="utf-8", timeout=30,
        env={**os.environ, "MODULE_URL": module.resolve().as_uri()},
    )
    assert process.returncode == 0, process.stderr
    assert "Missing: 2." in process.stdout
    assert "Missing: ." not in process.stdout
@pytest.mark.skipif(NODE is None, reason="node not available")
def test_complete_saved_exam_hides_internal_cross_model_duplicate_warning(tmp_path):
    frontend = Path(__file__).parents[1] / "FrontEnd" / "js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        (frontend / "exam-lifecycle.js").read_text(encoding="utf-8")
        .replace('./i18n.js', './i18n.mjs'), encoding="utf-8",
    )
    (tmp_path / "i18n.mjs").write_text(
        (frontend / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    script = """
globalThis.localStorage = {getItem: () => 'en', setItem: () => {}};
const warning = {hidden: true, textContent: ''};
globalThis.document = {getElementById: () => warning};
const lifecycle = await import(process.env.MODULE_URL);
lifecycle.renderPartialExamWarning({
  status: 'complete',
  metadata: {duplicate_quality: {status: 'warning', unresolved_count: 2}}
});
console.log(JSON.stringify(warning));
"""
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True,
        text=True, encoding="utf-8", timeout=30,
        env={**os.environ, "MODULE_URL": module.resolve().as_uri()},
    )
    assert process.returncode == 0, process.stderr
    warning = json.loads(process.stdout)
    assert warning["hidden"] is True
    assert warning["textContent"] == ""


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_frontend_consumes_concurrent_model_recovery_events(tmp_path):
    frontend = Path(__file__).parents[1] / "FrontEnd" / "js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        (frontend / "exam-lifecycle.js").read_text(encoding="utf-8")
        .replace('./i18n.js', './i18n.mjs'), encoding="utf-8",
    )
    (tmp_path / "i18n.mjs").write_text(
        (frontend / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    script = """
globalThis.localStorage = {getItem: () => 'en', setItem: () => {}};
const lifecycle = await import(process.env.MODULE_URL);
const rows = lifecycle.recoveryProgressRows([
 {event_type:'model_recovery_progress', payload:{model_number:2, phase:'repairing'}},
 {event_type:'model_recovery_progress', payload:{model_number:1, phase:'locally_ready'}},
 {event_type:'model_recovery_progress', payload:{model_number:2, phase:'revalidating'}},
]);
console.log(JSON.stringify(rows));
"""
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True,
        text=True, encoding="utf-8", timeout=30,
        env={**os.environ, "MODULE_URL": module.resolve().as_uri()},
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == [
        {"model": 1, "model_number": 1, "phase": "locally_ready"},
        {"model": 2, "model_number": 2, "phase": "revalidating"},
    ]


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_partial_45_of_46_shows_failed_equation_slot_and_reason(tmp_path):
    frontend = Path(__file__).parents[1] / "FrontEnd" / "js"
    module = tmp_path / "exam-lifecycle.mjs"
    module.write_text(
        (frontend / "exam-lifecycle.js").read_text(encoding="utf-8")
        .replace('./i18n.js', './i18n.mjs'), encoding="utf-8",
    )
    (tmp_path / "i18n.mjs").write_text(
        (frontend / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    script = """
globalThis.localStorage = {getItem: () => 'en', setItem: () => {}};
const warning = {hidden: true, textContent: '', dir: ''};
globalThis.document = {getElementById: () => warning};
const lifecycle = await import(process.env.MODULE_URL);
lifecycle.renderPartialExamWarning({status:'partial', metadata:{document_language:'en',
 original_request:{total:46}, quality_summary:{requested:46,generated:46,accepted:45,invalid:1,missing:0},
 generation_audit:{final_unresolved_slots:[{slot_id:'m1_equation_1',model_number:1,
 question_type:'equation',failure_reason:'Recovery exhausted without a valid accepted question.'}]}}, warnings:[]});
console.log(JSON.stringify(warning));
"""
    process = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True,
        text=True, encoding="utf-8", timeout=30,
        env={**os.environ, "MODULE_URL": module.resolve().as_uri()},
    )
    assert process.returncode == 0, process.stderr
    rendered = json.loads(process.stdout)
    assert rendered["hidden"] is False
    assert rendered["textContent"] == "Requested: 46 · Generated: 46 · Accepted: 45 · Failed: 1 · Missing: 0"
