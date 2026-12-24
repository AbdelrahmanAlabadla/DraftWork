"""Production contracts with provider calls replaced by local fixtures."""
import json
from dataclasses import replace

from app.online import graph, multi_validator as validator, post_generation_adjustment as adjustment
from app.online import multi_repair
from app.online.difficulty_policy import POLICY
from app.online.question_adjustment_batches import BATCH_MODELS


def make_state(count=1):
    questions = [{"question_id": f"q{i}", "slot_id": f"s{i}", "statement": f"Claim {i}", "answer": True}
                 for i in range(count)]
    tasks = [{"slot_id": f"s{i}", "source_chunk_id": "source", "requested_difficulty": "hard",
              "difficulty_policy": POLICY, "assessment_guidance": {"educational_level": "Secondary"}}
             for i in range(count)]
    return {"difficulty_policy": POLICY, "assessment_profile": {"educational_level": "Secondary", "domain": "STEM"},
            "difficulty": "hard", "plans": [{"model_number": 1, "items": {"true_false": tasks}}],
            "generated_exams": [{"model_number": 1, "questions": {"true_false": questions}}],
            "retrieved_chunks": [{"child_id": "source", "content": "Assigned facts"}]}


def test_checkpoint_adjusts_once_and_retries_failed_rows(monkeypatch):
    calls = []

    def provider(client, prompt, *, response_model, system_prompt, max_tokens, **kwargs):
        assert response_model is BATCH_MODELS["true_false"]
        assert max_tokens == 8000 and "educational level: Secondary." in system_prompt
        items = json.loads(prompt)["items"]
        calls.append([item["question_id"] for item in items])
        return {"items": [
            {"question_id": item["question_id"], "question_type": "true_false",
             "status": "revised", "reason": None, "revised": {
                 "statement": f"Revised {item['question_id']}",
                 "answer": "false" if item["question_id"] == "q1" and len(items) > 1 else False,
                 "solution_certificate": None,
             }} for item in items
        ]}

    monkeypatch.setattr(adjustment, "request_structured", provider)
    monkeypatch.setattr(adjustment, "create_difficulty_adjustment_client", lambda **kwargs: object())
    state = make_state(3)
    assert graph._route_after_receive(state) == "adjust_generated_exams"
    updated = {**state, **adjustment.adjust_generated_exams(state)}
    assert calls == [["q0", "q1", "q2"], ["q1"]]
    assert graph._route_after_receive(updated) == "validate_generated_questions"
    adjustment.adjust_generated_exams(updated)
    assert len(calls) == 2
    assert all(q["answer"] is False for q in updated["generated_exams"][0]["questions"]["true_false"])


def test_validator_batches_compact_inputs_and_keeps_valid_shortfalls(monkeypatch):
    state = make_state(4)
    plan = {i["slot_id"]: i for i in state["plans"][0]["items"]["true_false"]}
    batches = []

    def provider(client, prompt, *, system_prompt, agent, **kwargs):
        role = agent.removesuffix("_validator")
        if role == "difficulty":
            data = json.loads(prompt)
            assert set(data) == {"questions"}
            assert "educational level: Secondary." in system_prompt
            assert all(set(q) == {"question_id", "question", "solution_steps", "required_student_reasoning"}
                       for q in data["questions"])
            batches.append(len(data["questions"]))
        else:
            data = json.loads(prompt.split("<VALIDATION_DATA>\n")[1].split("\n</VALIDATION_DATA>")[0])
        verdicts = []
        for q in data["questions"]:
            issues = []
            if role == "difficulty" and q["question_id"] == "q1":
                issues = [{"failure_code": "difficulty_mismatch", "reason": "Reported below target"}]
            if role == "task_alignment" and q["question_id"] == "q0":
                issues = [{"failure_code": "untaught_complexity", "fields_to_fix": ["statement"],
                           "reason": "Requires an inappropriate prerequisite", "expected_fix": "Use the taught method"}]
            verdicts.append({"question_id": q["question_id"], "status": "FAIL" if issues else "PASS",
                             "issues": issues, "grounding_outcome": "SUPPORTED" if role == "grounding" else None,
                             "actual_difficulty": "medium" if role == "difficulty" else None,
                             "difficulty_basis": "Connect the givens" if role == "difficulty" else None})
        return {"validator": role, "verdicts": verdicts}

    monkeypatch.setattr(validator, "request_structured", provider)
    result = validator.validate_exam_multi(
        state["generated_exams"][0], plan_by_slot=plan, source_by_chunk={"source": "Assigned facts"},
        domain="STEM", client_factory=lambda role: object(),
    )
    assert sorted(batches) == [1, 3]
    verdicts = {v["question_id"]: v for v in result["verdicts"]}
    assert verdicts["q1"]["action"] == "PASS"
    assert verdicts["q1"]["difficulty_observation"]["actual_difficulty"] == "medium"
    issue = verdicts["q0"]["required_fixes"][0]
    assert issue["failure_code"] == "untaught_complexity"
    assert multi_repair._issue_agents(issue, "true_false") == ["question"]


def test_quantitative_phase_is_blind_then_compares(monkeypatch):
    item = validator.protect_question(
        "equation", {"question_id": "q", "slot_id": "s", "equation": r"Solve \(2x=4\).",
                     "final_answer": "KEY_SENTINEL", "solution_steps": ["WORK_SENTINEL"]},
        {"source_chunk_id": "source", "difficulty_policy": POLICY, "requires_quantitative_validation": True},
        {"source": "Linear equations"},
    )
    payloads = []

    def provider(client, prompt, **kwargs):
        payload = json.loads(prompt.split("<VALIDATION_DATA>\n")[1].split("\n</VALIDATION_DATA>")[0])
        payloads.append(payload["questions"][0])
        return {"validator": "quantitative", "verdicts": [
            {"question_id": "q", "status": "PASS", "issues": [], "calculation_evidence": ["x=2"]},
        ]}

    monkeypatch.setattr(validator, "request_structured", provider)
    results, traces = validator._run_role_batch("quantitative", [item], lambda role: object())
    assert results["q"]["status"] == "PASS"
    assert [trace["quantitative_phase"] for trace in traces] == ["blind", "comparison"]
    assert "KEY_SENTINEL" not in str(payloads[0]) and "WORK_SENTINEL" not in str(payloads[0])
    assert payloads[1]["independent_solution"] == ["x=2"]
    assert "KEY_SENTINEL" in str(payloads[1])


def test_duplicate_regeneration_keeps_valid_replacement_without_adjustment(monkeypatch):
    from app.online import duplicate_pipeline
    from app.online import difficulty_adjustment

    def unexpected_adjustment(**kwargs):
        raise AssertionError("Replacement must not run difficulty adjustment")

    replacement = {"slot_id": "s", "question_id": "q", "statement": "Replacement", "answer": False}
    monkeypatch.setattr(duplicate_pipeline, "_generate_reserved",
                        lambda *args: ("q", replacement, "true_false", []))
    monkeypatch.setattr(difficulty_adjustment, "adjust_generated_question", unexpected_adjustment)
    result = duplicate_pipeline._generate_reserved_with_adjustment(
        {"difficulty_policy": POLICY}, [], 1, {"question_id": "q"}, {},
    )
    assert result == ("q", replacement, "true_false", [], {"status": "not_needed"})


def test_compiled_graph_runs_generation_then_adjustment_before_validation(monkeypatch):
    from app.online import assessment_catalog, difficulty_adjustment, exam_builder, planner, receive, retrieval
    from app.online import validator as pipeline_validator

    example = make_state()
    order = []

    def stage(name, fields):
        def run(state):
            order.append(name)
            return fields
        return run

    monkeypatch.setattr(receive, "receive_request", stage("request", {"tasks": [("true_false", 1)]}))
    monkeypatch.setattr(retrieval, "retrieve_context", stage("retrieve", {
        "retrieved_chunks": example["retrieved_chunks"],
    }))
    monkeypatch.setattr(assessment_catalog, "prepare_assessment_catalog", stage("catalog", {
        "assessment_catalog": {"tasks": []}, "assessment_profile": example["assessment_profile"],
    }))
    monkeypatch.setattr(planner, "plan_exams", stage("plan", {"plans": example["plans"]}))
    monkeypatch.setattr(difficulty_adjustment, "adjust_plan_difficulty", stage("legacy_adjust", {}))
    monkeypatch.setattr(exam_builder, "generate_exams_node", stage("generate", {
        "generated_exams": example["generated_exams"],
    }))

    def provider(client, prompt, **kwargs):
        order.append("adjust")
        assert json.loads(prompt)["items"][0]["content"]["statement"] == "Claim 0"
        return {"items": [{"question_id": "q0", "question_type": "true_false",
                           "status": "unchanged", "reason": None, "revised": None}]}

    monkeypatch.setattr(adjustment, "request_structured", provider)
    monkeypatch.setattr(adjustment, "create_difficulty_adjustment_client", lambda **kwargs: object())
    monkeypatch.setattr(pipeline_validator, "validate_generated_questions", stage("validate", {"validated_models": [1]}))
    monkeypatch.setattr(exam_builder, "assemble_exams_node", stage("assemble", {}))
    result = graph.build_exam_graph().invoke({"num_models": 1, "difficulty": "hard"})
    assert result["post_generation_adjusted"]
    assert order == ["request", "retrieve", "catalog", "plan", "generate", "adjust", "validate", "assemble"]


def test_regeneration_carries_work_reference_without_reusing_old_evidence(monkeypatch):
    from app.online import exam_builder
    from app.online.prompts import build_obj_bundled_prompt
    from app.online.validation.context import _regenerate_plan_slot

    state = make_state()
    state["difficulty_adaptation_records"] = {"s0": {"v5_demand_reference": {"statement": "Old work"}}}
    exam = state["generated_exams"][0]
    plan = state["plans"][0]["items"]["true_false"][0]

    def generate(planned, source, difficulty, model, *args, **kwargs):
        system, user = build_obj_bundled_prompt(planned, source)
        assert "comparable" in system
        assert "Old work" in user and "Assigned replacement facts" in user
        return {"true_false": [{"statement": "A simpler valid replacement", "answer": False}]}, []

    monkeypatch.setattr(exam_builder, "_generate_obj_bundle", generate)
    assert _regenerate_plan_slot(state, exam, 1, "q0", {"s0": plan},
                                {"source": "Assigned replacement facts"}) == (True, [])
    assert exam["questions"]["true_false"][0]["post_generation_rewrite"] is True
    assert exam["questions"]["true_false"][0]["question_id"] == "q0"


def test_difficulty_cache_tracks_level_and_visible_work():
    state = make_state()
    task = state["plans"][0]["items"]["true_false"][0]
    q = state["generated_exams"][0]["questions"]["true_false"][0]
    item = validator.protect_question("true_false", q, task, {"source": "Assigned facts"})
    cache_key = validator._role_cache_fingerprint("difficulty", item)
    newer_level = replace(item, task={**task, "assessment_guidance": {"educational_level": "University"}})
    newer_work = replace(item, question={**q, "statement": "Different reasoning"})
    edited_key = replace(item, question={**q, "answer": not q["answer"]})
    assert validator._role_cache_fingerprint("difficulty", newer_level) != cache_key
    assert validator._role_cache_fingerprint("difficulty", newer_work) != cache_key
    assert validator._role_cache_fingerprint("difficulty", edited_key) == cache_key


def test_calibrated_leakage_repair_keeps_stem_and_key(monkeypatch):
    question = {"question_id": "q", "slot_id": "s", "question": "Compare two plans.",
                "options": {"A": "One", "B": "Two", "C": "Three, the correct answer", "D": "Four"},
                "correct_answer": "C"}
    options = {**question["options"], "C": "Three"}
    exam = {"questions": {"mcq": [question]}}
    issue = {"validator": "answer_correctness", "failure_code": "answer_leakage",
             "fields_to_fix": ["options.C"], "dependent_fields_to_update": [],
             "reason": "Option reveals the key"}

    def repair(**kwargs):
        assert kwargs["agent"] == "options"
        payload = kwargs["payload"]
        assert payload["experimental_cognitive_rewrite"] is True
        assert payload["assigned_child_chunks"] == [{"chunk_id": "source", "content": "Plan comparison"}]
        assert "unrelated_history" not in payload["immutable_task_contract"]
        return ({"question_id": "q", "patch": {"options": options}}, None, {})

    monkeypatch.setattr(multi_repair, "_call_step", repair)
    result = multi_repair.repair_question_specialized(
        exam=exam, verdict={"question_id": "q", "action": "FIX_OPTIONS", "required_fixes": [issue]},
        qtype="mcq", plan_item={"slot_id": "s", "difficulty_policy": POLICY,
                               "unrelated_history": ["omitted"],
                               "difficulty_adaptation": {"policy": POLICY, "status": "rewritten"}},
        source_chunks={"source": "Plan comparison"}, domain="STEM", client_factory=lambda role: object(),
    )
    assert result["repaired_ids"] == ["q"]
    repaired = exam["questions"]["mcq"][0]
    assert repaired["options"] == options and repaired["correct_answer"] == "C"
    assert repaired["question"] == question["question"]


def test_eight_typed_schemas_and_original_order(monkeypatch):
    from threading import Event
    from app.llm.schemas import strict_json_schema

    sections = {
        "definition": {"term": "Supply", "reference_answer": "Amounts offered for sale."},
        "mcq": {"question": "Which option is correct?", "options": dict(zip("ABCD", ["One", "Two", "Three", "Four"])),
                "correct_answer": "A"},
        "true_false": {"statement": "A claim.", "answer": True},
        "fill_in_the_blank": {"question": "A term is ________.", "answers": ["supply"],
                              "distractors": ["price", "demand"]},
        "why": {"question": "Why does the result follow?", "reference_answer": "Because of the premise."},
        "equation": {"equation": "Solve x + 1 = 3.", "solution_steps": ["Subtract one."], "final_answer": "2"},
        "word_problem": {"question": "How many items remain?", "solution_steps": ["Subtract one."], "final_answer": "2"},
        "essay": {"question": "Explain the evidence.", "reference_answer": "A written argument.", "key_points": ["Evidence"]},
    }
    exam_models, plans = [], []
    for mn in (2, 1):
        items, assignments = {}, {}
        for qtype, shape in sections.items():
            count = 5 if mn == 2 and qtype == "definition" else 1
            slots = [f"m{mn}_{qtype}_{i}" for i in range(count)]
            questions = [{**shape, "question_id": f"q_{slot}", "slot_id": slot,
                          "provenance": "preserve me"} for slot in slots]
            items[qtype] = {"word_bank": ["price", "supply", "demand"], "items": questions} if (
                qtype == "fill_in_the_blank") else questions
            assignments[qtype] = [{"slot_id": slot, "source_chunk_id": "source"} for slot in slots]
        exam_models.append({"model_number": mn, "questions": items})
        plans.append({"model_number": mn, "items": assignments})

    later_batch_finished = Event()
    seen = []

    def provider(client, prompt, *, response_model, **kwargs):
        batch = json.loads(prompt)["items"]
        qtype = batch[0]["question_type"]
        seen.append((qtype, len(batch)))
        assert all(item["question_type"] == qtype for item in batch)
        assert 1 <= len(batch) <= 4
        assert response_model is BATCH_MODELS[qtype]
        assert strict_json_schema(response_model)["additionalProperties"] is False
        if qtype == "definition" and batch[0]["question_id"] == "q_m2_definition_0":
            assert later_batch_finished.wait(2)
        if qtype == "mcq":
            later_batch_finished.set()
        rows = []
        for item in reversed(batch):
            revised = dict(sections[qtype])
            if qtype == "fill_in_the_blank":
                revised = {"stem": "The name of the concept is ________."}
            else:
                field = next(iter(revised))
                revised[field] += " Revised."
                revised["solution_certificate"] = ({
                    "method": "Subtraction", "important_givens": ["Three and one"],
                    "calculation_steps": ["Subtract one."], "final_answer": "2",
                    "units": "", "matching_correct_option": None,
                    "verification_method": "Substitute the answer.",
                } if item["certificate_required"] else None)
            rows.append({"question_id": item["question_id"], "question_type": qtype,
                         "status": "revised", "reason": None, "revised": revised})
        return {"items": rows}

    monkeypatch.setattr(adjustment, "request_structured", provider)
    monkeypatch.setattr(adjustment, "create_difficulty_adjustment_client", lambda **kwargs: object())
    result = adjustment.adjust_generated_exams({
        **make_state(), "generated_exams": exam_models, "plans": plans,
    })
    updated = result["generated_exams"]
    assert set(qtype for qtype, _ in seen) == set(sections)
    assert sorted(size for qtype, size in seen if qtype == "definition") == [2, 4]
    assert [exam["model_number"] for exam in updated] == [2, 1]
    for before, after in zip(exam_models, updated, strict=True):
        assert list(before["questions"]) == list(after["questions"])
        for qtype, old in before["questions"].items():
            new = after["questions"][qtype]
            if qtype == "fill_in_the_blank":
                assert new["word_bank"] == old["word_bank"]
                assert new["items"][0]["answers"] == old["items"][0]["answers"]
                old, new = old["items"], new["items"]
            assert [q["question_id"] for q in old] == [q["question_id"] for q in new]
            assert all(q["provenance"] == "preserve me" for q in new)
    assert all(r["status"] == "rewritten" for r in result["difficulty_adaptation_records"].values())


def test_duplicate_missing_and_foreign_rows_do_not_replace_original(monkeypatch):
    state = make_state(3)

    def provider(client, prompt, **kwargs):
        items = json.loads(prompt)["items"]
        row = {"question_id": "q0", "question_type": "true_false", "status": "revised", "reason": None,
               "revised": {"statement": "New statement", "answer": False, "solution_certificate": None}}
        if len(items) == 3:
            return {"items": [row, row, {**row, "question_id": "q1"}, {**row, "question_id": "foreign"}]}
        return {"items": []}

    monkeypatch.setattr(adjustment, "request_structured", provider)
    monkeypatch.setattr(adjustment, "create_difficulty_adjustment_client", lambda **kwargs: object())
    result = adjustment.adjust_generated_exams(state)
    original = state["generated_exams"][0]["questions"]["true_false"]
    updated = result["generated_exams"][0]["questions"]["true_false"]
    assert updated[0] == original[0] and updated[2] == original[2]
    assert updated[1]["statement"] == "New statement"
    assert result["performance_telemetry"][0]["unexpected_id_count"] == 1
    assert result["performance_telemetry"][1]["question_ids"] == ["q0", "q2"]


def test_adjustment_admission_is_shared_between_simultaneous_exams(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import BoundedSemaphore, Event, Lock
    from app.online import question_adjustment_batches as batches

    assert batches.MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS <= 50
    monkeypatch.setattr(batches, "_ADMISSION", BoundedSemaphore(2))
    lock = Lock()
    two_active = Event()
    active = peak = 0

    def provider(client, prompt, **kwargs):
        nonlocal active, peak
        items = json.loads(prompt)["items"]
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                two_active.set()
        assert two_active.wait(2)
        with lock:
            active -= 1
        return {"items": [
            {"question_id": item["question_id"], "question_type": "true_false",
             "status": "unchanged", "reason": None, "revised": None}
            for item in items
        ]}

    monkeypatch.setattr(adjustment, "request_structured", provider)
    monkeypatch.setattr(adjustment, "create_difficulty_adjustment_client", lambda **kwargs: object())
    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(adjustment.adjust_generated_exams, make_state(9))
        b = executor.submit(adjustment.adjust_generated_exams, make_state(9))
        results = [a.result(), b.result()]
    assert peak == 2
    assert all(len(result["performance_telemetry"]) == 3 for result in results)
    assert all(record["status"] == "unchanged" for result in results
               for record in result["difficulty_adaptation_records"].values())
