"""FITB generation from authoritative catalog-bank entries."""
from __future__ import annotations

import pytest

from app.online import exam_builder as eb
from app.online.word_bank import catalog_terms, select_bank, synchronize_section


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[str] = []

    def chat_json(self, user_prompt, **kwargs):
        self.calls.append(user_prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture()
def fake_llm(monkeypatch):
    def install(responses):
        llm = FakeLLM(responses)
        monkeypatch.setattr("app.llm.factory.create_llm_client", lambda: llm)
        return llm
    return install


def _plans(answers):
    return [
        {
            "slot_id": f"m1_fill_in_the_blank_{index}",
            "fitb_entry_id": f"fitb_{index}",
            "fitb_answer": answer,
            "clue_basis": f"clue for {answer}",
        }
        for index, answer in enumerate(answers, start=1)
    ]


def _generated(stems):
    return {"items": [
        {
            "slot_id": f"m1_fill_in_the_blank_{index}",
            "stem": stem,
        }
        for index, stem in enumerate(stems, start=1)
    ]}


def test_autofit_rejects_short_grounded_bank():
    assert eb._autofit_word_bank(["CPU", "RAM", "ROM", "GPU", "cache"], 4) == []


def test_autofit_trims_oversized_bank():
    terms = ["a1", "a2", "a3", "a4"]
    bank = eb._autofit_word_bank([*terms, "d1", "d2", "d3", "junk"], 4)
    assert bank[:4] == terms
    assert set(bank[4:]) == {"d3", "junk"}


def test_generator_returns_only_stem_and_python_assembles_bank(fake_llm):
    answers = ["processor", "memory"]
    llm = fake_llm([_generated([
        "The component that executes instructions is the ________.",
        "Temporary working data is held in ________.",
    ])])

    section, warnings = eb._generate_fitb_type(
        2, _plans(answers), "hardware evidence", "easy", 1, [], [],
        selection=select_bank(answers, ["controller", "register"])
    )

    assert warnings == []
    assert len(llm.calls) == 1
    assert "Complete shared Word Bank" in llm.calls[0]
    assert "distractor_1" not in llm.calls[0]
    assert [item["answers"] for item in section["items"]] == [["processor"], ["memory"]]
    assert [item["fitb_entry_id"] for item in section["items"]] == ["fitb_1", "fitb_2"]
    assert len(section["word_bank"]) == 4
    assert set(section["word_bank"]) == {
        "processor", "memory", "controller", "register"
    }
    assert all(item["distractors"] == ["controller", "register"] for item in section["items"])


def test_one_bad_fitb_slot_does_not_discard_four_valid_slots(fake_llm):
    plans = _plans(["alpha", "beta", "gamma", "delta", "epsilon"])
    valid_stems = [
        "First grounded clue ________.",
        "Second grounded clue ________.",
        "Third grounded clue ________.",
        "Fourth grounded clue ________.",
    ]
    first = _generated(
        [*valid_stems, "Broken numeric clue 123 ________."],
    )
    bad_retry = {"items": [{
        "slot_id": "m1_fill_in_the_blank_5",
        "stem": "Still broken 456 ________.",
    }]}
    fake_llm([first, bad_retry, bad_retry])

    section, warnings = eb._generate_fitb_type(
        5, plans, "grounded evidence", "easy", 1, [], [],
        selection=select_bank([plan["fitb_answer"] for plan in plans], ["zeta", "eta"])
    )

    assert [item["slot_id"] for item in section["items"]] == [
        f"m1_fill_in_the_blank_{index}" for index in range(1, 5)
    ]
    assert len(section["word_bank"]) == 7
    assert any("4/5 generated" in warning for warning in warnings)


@pytest.mark.parametrize("count", [1, 3, 5])
def test_shared_word_bank_is_always_n_plus_two(count):
    answer_terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    items = [
        {"answers": [answer_terms[index]], "distractors": ["theta", "lambda"]}
        for index in range(count)
    ]

    bank = eb._synchronize_fitb_shared_bank(items)

    assert len(bank) == count + 2
    assert all(item["distractors"] == ["theta", "lambda"] for item in items)


def test_retry_keeps_authoritative_answer_and_identical_bank(fake_llm):
    llm = fake_llm([
        _generated(["The processor is 123 ________."]),
        _generated(["The component that executes instructions is the ________."]),
    ])
    selection = select_bank(["processor"], ["controller", "register"])
    section, warnings = eb._generate_fitb_type(
        1, _plans(["processor"]), "hardware evidence", "easy", 1, [], [], selection=selection,
    )
    assert len(llm.calls) == 2
    assert all(all(term in call for term in selection["bank"]) for call in llm.calls)
    assert section["items"][0]["answers"] == ["processor"]
    assert section["_fitb_selection"] == selection
    assert any("invalid_structure" in warning for warning in warnings)


def test_alias_inventory_shortage_and_replacement_collision():
    reserve = catalog_terms({"fitb_bank": [
        {"answer": "The Processor", "alias_of_fitb_entry_id": "processor"},
        {"answer": "controller"}, {"answer": "Controller"}, {"answer": "register"},
    ]})
    assert set(reserve) == {"controller", "register"}
    assert select_bank(["processor", "register"], reserve) is None
    selection = select_bank(["processor"], ["controller", "register", "memory"])
    section = {"items": [{"answers": ["controller"]}], "_fitb_selection": selection}
    assert synchronize_section(section)
    assert set(section["word_bank"]) == {"controller", "register", "memory"}
    assert synchronize_section(section)
    assert set(section["items"][0]["distractors"]) == {"register", "memory"}


def test_invalid_catalog_answer_never_reaches_generator(fake_llm):
    llm = fake_llm([])
    section, warnings = eb._generate_fitb_type(
        1, _plans(["E = hv"]), "physics evidence", "easy", 1, [], []
    )
    assert section is None
    assert llm.calls == []
    assert any("insufficient eligible catalog terms" in warning for warning in warnings)


def test_repaired_distractor_rebuilds_shared_word_bank_without_stale_terms():
    from app.online.validation.questions import _rebuild_fitb_word_bank

    section = {
        "items": [
            {"question_id": "q1", "answers": ["الآلة البسيطة"],
             "distractors": ["آلة بسيطة", "رافعة"]},
            {"question_id": "q2", "answers": ["الشغل"],
             "distractors": ["آلة بسيطة", "رافعة"]},
        ],
        "word_bank": ["الآلة البسيطة", "الشغل", "آلة بسيطة", "رافعة"],
    }
    section["items"][0]["distractors"] = ["بكرة", "رافعة"]
    assert _rebuild_fitb_word_bank(section, preferred_question_ids={"q1"}) is True
    assert section["word_bank"] == ["الآلة البسيطة", "الشغل", "بكرة", "رافعة"]
    assert "آلة بسيطة" not in section["word_bank"]
    assert all(item["distractors"] == ["بكرة", "رافعة"] for item in section["items"])


def test_python_owned_bank_round_trips_and_preserves_display_order():
    import json
    from app.llm.schemas import fitb_items_response_model, strict_json_schema
    from app.online.validation.questions import _fitb_word_bank_valid

    answers = ["alpha", "beta", "gamma", "delta", "epsilon"]
    section = {
        "_fitb_selection": select_bank(answers, ["zeta", "eta"]),
        "items": [{"answers": [answer], "question": "A distinct clue ________."} for answer in answers],
    }
    assert synchronize_section(section)
    resumed = json.loads(json.dumps(section))
    assert synchronize_section(resumed)
    assert resumed == section
    assert _fitb_word_bank_valid(resumed)
    model = fitb_items_response_model(["slot"])
    properties = strict_json_schema(model)["properties"]["items"]["items"]["properties"]
    assert set(properties) == {"slot_id", "stem"}
