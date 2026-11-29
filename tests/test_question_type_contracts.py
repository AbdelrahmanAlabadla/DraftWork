from __future__ import annotations

from app.online.prompts import build_prompt
from app.online.validator import _fitb_word_bank_valid, _local_verdict


def _why(question: str, answer: str = "A concise grounded reason.") -> dict:
    return {"question": question, "reference_answer": answer}


def _definition(term: str, answer: str = "A concise grounded definition.") -> dict:
    return {"term": term, "reference_answer": answer}


def test_why_rejects_retrieval_and_accepts_causal_reasoning():
    assert _local_verdict("why", _why("Why does friction slow a moving object?"), []) is None
    assert _local_verdict("why", _why("Explain the mechanism by which friction slows motion."), []) is None
    for prompt in ("List three types of force.", "Define friction.", "State the unit of force."):
        verdict = _local_verdict("why", _why(prompt), [])
        assert verdict["failure_code"] == "question_type_operation_mismatch"


def test_arabic_why_accepts_attached_conjunction_prefixes():
    assert _local_verdict("why", _why("ففسّر سبب تغيّر القدرة."), []) is None
    assert _local_verdict("why", _why("وعلّل النتيجة."), []) is None


def test_fitb_bank_rejects_article_only_duplicate_and_preserves_display_text():
    section = {
        "items": [{
            "question": "تُعد الرافعة من أنواع ________.",
            "answers": ["الآلة البسيطة"],
            "distractors": ["آلة بسيطة", "الطاقة"],
        }],
        "word_bank": ["الآلة البسيطة", "آلة بسيطة", "الطاقة"],
    }
    original = list(section["word_bank"])
    assert _fitb_word_bank_valid(section) is False
    assert section["word_bank"] == original


def test_definition_contract_uses_a_bare_term():
    item = _definition("linear equation", "An equation whose highest variable degree is one.")
    assert _local_verdict("definition", item, []) is None


def test_generator_prompts_preserve_why_and_definition_contracts():
    _system, why_prompt = build_prompt("why", 1, "source", planned_items=[{
        "slot_id": "m1_why_1", "task_operation": "explain_mechanism",
        "reasoning_mode": "conceptual_reasoning", "target": "a mechanism",
    }])
    _system, definition_prompt = build_prompt("definition", 1, "source")
    assert "Why / Give a Reason" in why_prompt
    assert "cause/effect reasoning" in why_prompt
    assert '\"term\": \"kinetic energy\"' in definition_prompt
    assert "only the source term or concept" in definition_prompt
