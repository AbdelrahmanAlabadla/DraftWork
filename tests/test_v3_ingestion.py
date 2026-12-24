import uuid

from app.offline import pipeline
from app.offline.processed_cache import materialize_for_document, processed_document_key
from app.offline.structure_store import build_structure_payload
from app.offline.v3.pipeline import to_structure
from app.online.validation.manifest import _put_question


def graph():
    return {
        "topics": [
            {"id": "root", "title": "Root", "parent_id": None, "start": 0, "end": 2},
            {"id": "nested", "title": "Nested", "parent_id": "root", "start": 1, "end": 2},
        ],
        "units": [{"id": "u1", "page": 1, "text": "Root"}, {"id": "u2", "page": 2, "text": "Nested"}],
        "chunks": [
            {"id": "one", "topic_id": "root", "pages": [1], "text": "Root",
             "source_spans": [{"unit_id": "u1", "start": 0, "end": 4}]},
            {"id": "two", "topic_id": "nested", "pages": [2], "text": "Nested",
             "source_spans": [{"unit_id": "u2", "start": 0, "end": 6}]},
        ],
    }


def test_ingestion_publishes_recursive_topics_with_direct_retrieval_ids(monkeypatch, tmp_path):
    from app.offline.v3 import pipeline as v3

    monkeypatch.setattr(pipeline.config, "V3_OFFLINE_ENABLED", True)
    monkeypatch.setattr(pipeline.config, "PROCESSED_DOCUMENT_CACHE_DIR", str(tmp_path / "cache"))
    class FakeParser:
        def parse(self, path):
            return [{"page": 1, "items": []}]

    monkeypatch.setattr(pipeline, "LlamaParser", FakeParser)
    monkeypatch.setattr(pipeline, "clean_pages", lambda pages, **kwargs: pages)
    monkeypatch.setattr(pipeline, "save_structure", lambda *a: tmp_path / "structure.json")
    monkeypatch.setattr(v3, "build_structure", lambda pages, did, **kw: to_structure(
        graph(), did, "en", {"subject": "economics", "domain_type": "non_stem"}))
    saved = []
    monkeypatch.setattr(pipeline.ChunkStore, "replace_document",
                        lambda self, structure, **kw: saved.append(structure) or 2)
    path = tmp_path / "file.pdf"
    path.write_bytes(b"fixture")
    did = str(uuid.uuid4())
    cold = pipeline.run_pipeline(path, did)
    warm = pipeline.run_pipeline(path, "restored")
    assert not cold["processed_cache_hit"] and warm["processed_cache_hit"]
    assert cold["processed_document_key"] == warm["processed_document_key"]
    restored = saved[1]
    assert restored == materialize_for_document(saved[0], "restored")
    payload = build_structure_payload("restored", restored)
    root, = payload["topics"]
    nested, = root["children"]
    assert root["child_ids"] == [restored["children"][0]["child_id"]]
    assert nested["child_ids"] == [restored["children"][1]["child_id"]]
    assert restored["children"][1]["source_items"][0]["text"] == "Nested"
    key = processed_document_key("test")
    monkeypatch.setattr(pipeline.config, "V3_OFFLINE_ENABLED", False)
    assert processed_document_key("test") != key


def test_recovery_sorts_numbered_slots_numerically():
    exam = {}
    for slot in ("m1_mcq_1", "m1_mcq_10", "m1_mcq_2"):
        _put_question(exam, "mcq", {"slot_id": slot})
    assert [item["slot_id"] for item in exam["questions"]["mcq"]] == [
        "m1_mcq_1", "m1_mcq_2", "m1_mcq_10",
    ]



def test_production_v3_runs_semantic_engine_and_packs_source(monkeypatch):
    from app.offline.v3 import pipeline as v3
    from app.offline.v3 import chunker

    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

    monkeypatch.setattr(v3.openrouter_embeddings, "_tokenizer", Tokenizer)
    monkeypatch.setattr(v3.openrouter_embeddings, "embed", lambda texts, **kw: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(v3, "make_title_client", object)
    monkeypatch.setattr(v3, "generate_family_batch_titles",
                        lambda *a, **kw: {"subject": "economics", "domain_type": "non_stem"})
    def name(graph, *args, **kwargs):
        for topic in graph["topics"]:
            topic["title"] = "Economics"
    monkeypatch.setattr(v3, "name_topics", name)
    monkeypatch.setattr(v3, "review_titles", lambda *a, **kw: {})
    pages = [{"page": 1, "items": [{"type": "text", "value": "Prices coordinate the choices of buyers and sellers."}]}]
    result = v3.build_structure(pages, "test", document_language="en", checkpoint=lambda *a: None)
    assert result["hierarchy_version"] == 3
    assert "Prices coordinate" in result["children"][0]["content"]
    assert result["children"][0]["source_items"][0]["v3_span"]["start"] == 0


def test_fitb_adjustment_rejects_numeric_stem_before_replacing_question():
    import pytest
    from app.online.question_adjustment_batches import apply_row

    job = {"qtype": "fill_in_the_blank", "certificate_required": False,
           "question": {"question_id": "q", "question": "The curve segment is an ________.",
                        "answers": ["arc"], "distractors": ["slope", "axis"]}}
    row = {"question_id": "q", "question_type": "fill_in_the_blank",
           "status": "revised", "reason": None,
           "revised": {"stem": "The segment between points one and two is an ________."}}
    revised, _ = apply_row(job, row)
    assert revised["answers"] == ["arc"]
    assert revised["distractors"] == ["slope", "axis"]
    row["revised"]["stem"] = "The segment from (1, 2) to (3, 4) is an ________."
    with pytest.raises(ValueError, match="pure text"):
        apply_row(job, row)


def test_generation_rejects_previous_checkpoint_version_before_graph(monkeypatch):
    import pytest
    from app.online import exam_builder

    def unexpected_graph():
        pytest.fail("An incompatible checkpoint reached the generation graph")

    monkeypatch.setattr(exam_builder, "get_exam_graph", unexpected_graph)
    with pytest.raises(RuntimeError, match="Checkpoint pipeline version is incompatible"):
        exam_builder.generate_exams(
            "fixture", [("mcq", 1)], 1,
            resume_state={"plan_schema_version": "plan-v13-graph-tri-state",
                          "difficulty_policy": "calibrated-compact-v5"},
        )
