from __future__ import annotations

from types import SimpleNamespace

import json
import pytest
from pydantic import ValidationError

from app.online import assessment_catalog as catalog


def _profile(chunk_id: str) -> dict:
    question_types = {}
    for qtype in (
        "mcq", "fill_in_the_blank", "true_false", "definition", "why", "why",
        "equation", "word_problem", "essay",
    ):
        question_types[qtype] = {
            "support": "supported",
            "task_operations": ["explain"],
            "form_guidance": "Use a grounded text task.",
            "evidence_chunk_ids": [chunk_id],
        }
    return {
        "subject": "Physics",
        "domain": "STEM",
        "domains": ["physics"],
        "educational_level": "secondary",
        "assessment_style": "grounded",
        "question_types": question_types,
        "unsupported_visual_tasks": [],
    }


def test_catalog_compiles_once_then_reuses_exact_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    calls = []
    fake_client = SimpleNamespace(last_usage={"input_tokens": 120, "output_tokens": 30})
    routed = []
    monkeypatch.setattr(
        catalog, "create_assessment_compiler_client",
        lambda *, domain_type: routed.append(domain_type) or fake_client,
    )

    def fake_request(_client, prompt, **_kwargs):
        calls.append(prompt)
        return {
            "assessment_profile": _profile("c1"),
            "tasks": [{
                "knowledge_anchor": "work equals force times displacement along force",
                "concept": "mechanical work",
                "relationship": "W = F d cos theta", "task_operation": "explain",
                "student_work_product": "explain the relationship", "target": "meaning of work",
                "reasoning_mode": "conceptual_reasoning",
                "allowed_question_types": ["why"],
                "evidence_chunk_ids": ["c1"], "required_givens": [],
                "allowed_variations": [], "variable_givens": [],
                "complexity_boundaries": [], "exact_source_instance": False,
                "scenario_family": None, "text_answerable": True,
                "native_difficulty": "medium", "prerequisites": [],
            }],
            "fitb_bank": [], "batch_complete": True,
        }

    monkeypatch.setattr(catalog, "request_structured", fake_request)
    state = {
        "processed_document_key": "processed-abc", "document_id": "doc-1",
        "retrieved_chunks": [{"child_id": "c1", "content": "Work is W = Fd cos theta."}],
        "planner_context": "[source_chunk_id=c1] Work is W = Fd cos theta.",
        "document_language": "en",
        "domain_type": "stem", "subject": "mathematics",
    }
    first = catalog.prepare_assessment_catalog(state)
    second = catalog.prepare_assessment_catalog(state)

    assert len(calls) == 1
    assert routed == ["stem"]
    assert first["assessment_catalog_cache_hit"] is False
    assert second["assessment_catalog_cache_hit"] is True
    assert second["planner_context"] == ""
    assert first["assessment_catalog"]["tasks"][0]["task_id"].startswith("task_")
    assert first["assessment_catalog"]["assessment_profile"]["domain"] == "STEM"
    assert "assessment_profile.subject: mathematics" in calls[0]
    assert "do not reclassify or override" in calls[0]
    assert first["assessment_catalog_key"] == second["assessment_catalog_key"]


def test_catalog_reuses_identical_content_with_different_chunk_uuids(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    calls = []
    fake_client = SimpleNamespace(last_usage={})
    monkeypatch.setattr(catalog, "create_assessment_compiler_client", lambda **_kw: fake_client)

    def fake_request(_client, _prompt, **_kwargs):
        calls.append(1)
        return {
            "assessment_profile": _profile("old-c1"),
            "tasks": [{
                "knowledge_anchor": "work equals force times displacement",
                "concept": "mechanical work", "relationship": "W = Fd",
                "task_operation": "explain", "student_work_product": "explanation",
                "target": "meaning of work", "reasoning_mode": "conceptual_reasoning",
                "allowed_question_types": ["why"], "evidence_chunk_ids": ["old-c1"],
                "required_givens": [], "allowed_variations": [], "variable_givens": [],
                "complexity_boundaries": [], "exact_source_instance": False,
                "scenario_family": None, "text_answerable": True,
                "native_difficulty": "medium", "prerequisites": [],
            }],
            "fitb_bank": [{
                "answer": "work", "evidence_chunk_id": "old-c1",
                "clue_basis": "force times displacement",
            }],
            "batch_complete": True,
        }

    monkeypatch.setattr(catalog, "request_structured", fake_request)
    base = {
        "processed_document_key": "same-processed-content",
        "document_language": "en", "domain_type": "stem", "subject": "mathematics",
    }
    old = catalog.prepare_assessment_catalog({**base, "document_id": "old-doc", "retrieved_chunks": [{
        "child_id": "old-c1", "parent_id": "old-p1", "child_order": 0,
        "page_number": 1, "content": "Work is force times displacement.",
    }]})
    new = catalog.prepare_assessment_catalog({**base, "document_id": "new-doc", "retrieved_chunks": [{
        "child_id": "new-c9", "parent_id": "new-p7", "child_order": 0,
        "page_number": 1, "content": "Work is force times displacement.",
    }]})

    assert calls == [1]
    assert old["assessment_catalog_cache_hit"] is False
    assert new["assessment_catalog_cache_hit"] is True
    payload = new["assessment_catalog"]
    assert payload["selected_chunk_ids"] == ["new-c9"]
    assert payload["tasks"][0]["evidence_chunk_ids"] == ["new-c9"]
    assert payload["fitb_bank"][0]["evidence_chunk_id"] == "new-c9"
    assert all(
        ids == ["new-c9"]
        for profile in payload["assessment_profile"]["question_types"].values()
        if (ids := profile.get("evidence_chunk_ids"))
    )


def test_catalog_remap_rejects_ambiguous_or_incomplete_source_manifest():
    payload = {
        "selected_chunk_ids": ["old"],
        "source_chunk_manifest": [
            {"chunk_id": "old", "fingerprint": "same", "ordinal": 0},
            {"chunk_id": "other", "fingerprint": "same", "ordinal": 1},
        ],
        "tasks": [], "fitb_bank": [],
    }
    current = [{"chunk_id": "new", "fingerprint": "same", "ordinal": 0}]
    assert catalog._remap_catalog_evidence(payload, current) is None
    payload["source_chunk_manifest"] = [
        {"chunk_id": "old", "fingerprint": "missing", "ordinal": 0}
    ]
    assert catalog._remap_catalog_evidence(payload, current) is None


def test_source_identity_ignores_uuid_and_retrieval_order_but_not_selection():
    old_chunks = [
        {"child_id": "a1", "parent_id": "p1", "section_path": ["Chapter 1"],
         "page_number": 1, "child_order": 0, "content": "First theorem."},
        {"child_id": "a2", "parent_id": "p1", "section_path": ["Chapter 1"],
         "page_number": 1, "child_order": 1, "content": "Second theorem."},
    ]
    new_chunks = [
        {**old_chunks[1], "child_id": "b2", "parent_id": "new-parent"},
        {**old_chunks[0], "child_id": "b1", "parent_id": "new-parent"},
    ]
    old_manifest = catalog._source_chunk_manifest(old_chunks, "pdf-sha256")
    new_manifest = catalog._source_chunk_manifest(new_chunks, "pdf-sha256")
    old_membership = sorted(f"chunkfp:{row['fingerprint']}" for row in old_manifest)
    new_membership = sorted(f"chunkfp:{row['fingerprint']}" for row in new_manifest)

    assert old_membership == new_membership
    assert catalog.catalog_cache_key("pdf-sha256", old_membership) == catalog.catalog_cache_key(
        "pdf-sha256", new_membership
    )
    assert catalog.compiler_cache_key("pdf-sha256", old_membership) == catalog.compiler_cache_key(
        "pdf-sha256", new_membership
    )
    assert catalog._manifest_id_mapping(old_manifest, new_manifest) == {"a1": "b1", "a2": "b2"}
    assert catalog.catalog_cache_key("pdf-sha256", old_membership[:1]) != catalog.catalog_cache_key(
        "pdf-sha256", old_membership
    )

@pytest.mark.parametrize("source_version", [
    catalog.config.ASSESSMENT_CATALOG_VERSION,
    "catalog-v12-grouped-type-variations",
    "catalog-v13-numerical-givens-contract",
    "catalog-v13-numerical-givens-contract-live-20261030",
])
def test_compatible_historical_catalog_is_migrated_without_provider_call(
    monkeypatch, tmp_path, source_version,
):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(
        catalog, "create_assessment_compiler_client",
        lambda **_kwargs: SimpleNamespace(last_usage={}),
    )
    monkeypatch.setattr(catalog, "request_structured", lambda *_args, **_kwargs: calls.append(1) or {
        "assessment_profile": _profile("c1"),
        "tasks": [{
            "knowledge_anchor": "work equals force times displacement along force",
            "concept": "mechanical work", "relationship": "W = F d cos theta",
            "task_operation": "explain", "student_work_product": "explanation",
            "target": "meaning of work", "reasoning_mode": "conceptual_reasoning",
            "allowed_question_types": ["why"], "evidence_chunk_ids": ["c1"],
            "required_givens": [], "allowed_variations": [], "variable_givens": [],
            "complexity_boundaries": [], "exact_source_instance": False,
            "scenario_family": None, "text_answerable": True,
            "native_difficulty": "medium", "prerequisites": [],
        }],
        "fitb_bank": [], "batch_complete": True,
    })
    state = {
        "processed_document_key": "processed-compatible", "document_id": "doc",
        "retrieved_chunks": [{
            "child_id": "c1", "parent_id": "p1", "child_order": 1,
            "content": "Work is W = Fd cos theta.",
        }],
        "document_language": "en", "domain_type": "stem", "subject": "mathematics",
    }
    first = catalog.prepare_assessment_catalog(state)
    exact_path = catalog._path_for(first["assessment_catalog_key"])
    legacy_path = tmp_path / "ff" / ("f" * 64 + ".json")
    legacy_path.parent.mkdir(parents=True)
    payload = json.loads(exact_path.read_text(encoding="utf-8"))
    payload["cache_key"] = "f" * 64
    payload["catalog_version"] = source_version
    payload.pop("source_document_hash", None)
    legacy_path.write_text(json.dumps(payload), encoding="utf-8")
    exact_path.unlink()
    for compiler_file in (tmp_path / "compiler").rglob("*.json"):
        compiler_file.unlink()

    monkeypatch.setattr(
        catalog, "request_structured",
        lambda *_args, **_kwargs: pytest.fail("compatible Catalog must not call a provider"),
    )
    migrated = catalog.prepare_assessment_catalog(state)

    assert calls == [1]
    assert migrated["assessment_catalog_cache_hit"] is True
    assert migrated["assessment_compiler_cache_hit"] is True
    assert migrated["assessment_catalog_compatibility_cache_hit"] is True
    assert migrated["assessment_catalog"]["compiler_usage"] == {
        "source": "compatible_finalized_catalog", "provider_calls": 0,
    }


def test_completed_empty_selection_returns_clear_insufficient_content(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        catalog, "create_assessment_compiler_client", lambda **_kwargs: SimpleNamespace(last_usage={})
    )
    monkeypatch.setattr(catalog, "request_structured", lambda *_args, **_kwargs: {
        "assessment_profile": _profile("c1"), "tasks": [], "fitb_bank": [],
        "batch_complete": True,
    })
    result = catalog.prepare_assessment_catalog({
        "processed_document_key": "empty-doc", "document_id": "doc-empty",
        "retrieved_chunks": [{"child_id": "c1", "content": "Decorative divider."}],
        "document_language": "en", "domain_type": "non_stem", "subject": "general",
    })
    assert result["assessment_catalog"] == {}
    assert result["assessment_catalog_insufficient_content"] is True
    assert result["assessment_catalog_failure_reason"] == "no_source_supported_assessment_tasks"


def test_catalog_key_changes_with_selection_processed_version_and_logic(monkeypatch):
    one = catalog.catalog_cache_key("processed-a", ["c2", "c1"])
    assert one == catalog.catalog_cache_key("processed-a", ["c1", "c2"])
    assert one != catalog.catalog_cache_key("processed-a", ["c1"])
    assert one != catalog.catalog_cache_key("processed-b", ["c1", "c2"])
    assert one != catalog.catalog_cache_key(
        "processed-a", ["c1", "c2"], {"model": "different-compiler"}
    )
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_VERSION", "catalog-next")
    assert one != catalog.catalog_cache_key("processed-a", ["c1", "c2"])


def test_source_fingerprint_changes_with_content_or_provenance():
    original = catalog._source_chunk_manifest([{
        "child_id": "a", "parent_id": "p", "child_order": 0,
        "page_number": 1, "content": "x + 1 = 2",
    }], "processed")
    changed_content = catalog._source_chunk_manifest([{
        "child_id": "b", "parent_id": "q", "child_order": 0,
        "page_number": 1, "content": "x + 2 = 3",
    }], "processed")
    changed_page = catalog._source_chunk_manifest([{
        "child_id": "c", "parent_id": "r", "child_order": 0,
        "page_number": 2, "content": "x + 1 = 2",
    }], "processed")
    assert original[0]["fingerprint"] != changed_content[0]["fingerprint"]
    assert original[0]["fingerprint"] != changed_page[0]["fingerprint"]


def test_catalog_remap_rejects_unmapped_nested_evidence_reference():
    payload = {
        "selected_chunk_ids": ["old"],
        "source_chunk_manifest": [{
            "chunk_id": "old", "fingerprint": "fp", "ordinal": 0,
        }],
        "tasks": [{
            "evidence_chunk_ids": ["old"],
            "allowed_variations": [{"evidence_chunk_ids": ["not-in-manifest"]}],
        }],
        "fitb_bank": [],
    }
    current = [{"chunk_id": "new", "fingerprint": "fp", "ordinal": 0}]
    assert catalog._remap_catalog_evidence(payload, current) is None


def test_finalizer_builds_separate_fitb_bank_and_allocates_entry_ids():
    entries = [
        {"answer": answer, "evidence_chunk_id": "c1", "clue_basis": clue}
        for answer, clue in (
            ("covalent bond", "bond formed by sharing electrons"),
            ("ionic bond", "bond formed by electron transfer"),
            ("catalyst", "substance that speeds a reaction"),
            ("reactant", "starting substance in a reaction"),
            ("product", "substance formed by a reaction"),
        )
    ]
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("c1"), "tasks": [], "fitb_bank": entries},
        key="catalog", processed_document_key="processed", selected_chunk_ids=["c1"],
        usage=None,
    )

    assert finalized["tasks"] == []
    assert len(finalized["fitb_bank"]) == 5
    plans, issues = catalog.allocate_catalog_plan(
        finalized, [("fill_in_the_blank", 5)], 1, "easy"
    )
    allocated = plans[0]["items"]["fill_in_the_blank"]
    assert issues == []
    assert len(allocated) == 5
    assert len({item["fitb_entry_id"] for item in allocated}) == 5
    assert all(item["task_id"] is None for item in allocated)


def test_finalizer_uses_fitb_bank_not_task_compatibility_for_profile_support():
    task = {
        "knowledge_anchor": "explain a broad theme", "topic": "history",
        "concept": "theme", "relationship": None, "task_operation": "explain_causes",
        "student_work_product": "write an explanation", "target": "several causes",
        "reasoning_mode": "conceptual_reasoning",
        "allowed_question_types": ["fill_in_the_blank"],
        "evidence_chunk_ids": ["c1"], "required_givens": [],
        "scenario_family": None, "text_answerable": True,
    }
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("c1"), "tasks": [task], "fitb_bank": [{
            "answer": "historical theme", "evidence_chunk_id": "c1",
            "clue_basis": "central idea repeated through a historical account",
        }]},
        key="catalog", processed_document_key="processed", selected_chunk_ids=["c1"],
        usage=None,
    )

    assert finalized["tasks"] == []
    profile = finalized["assessment_profile"]["question_types"]["fill_in_the_blank"]
    assert profile["support"] == "supported"
    assert profile["task_operations"] == ["identify_term_from_text_clue"]
    assert profile["evidence_chunk_ids"] == ["c1"]


def test_fitb_bank_ids_aliases_and_pure_text_rules_are_code_owned():
    raw = {
        "assessment_profile": _profile("c1"),
        "tasks": [],
        "fitb_bank": [
            {"answer": "catalyst", "evidence_chunk_id": "c1",
             "clue_basis": "substance that speeds a reaction"},
            {"answer": "Catalyst", "evidence_chunk_id": "c1",
             "clue_basis": "substance that increases reaction rate"},
            {"answer": "NaCl", "evidence_chunk_id": "c1",
             "clue_basis": "chemical formula for table salt"},
            {"answer": "twelve mol", "evidence_chunk_id": "c1",
             "clue_basis": "amount used in a calculation"},
        ],
    }
    finalized = catalog._finalize_catalog(
        raw, key="catalog", processed_document_key="processed",
        selected_chunk_ids=["c1"], usage=None,
    )

    assert len(finalized["fitb_bank"]) == 2
    first, alias = finalized["fitb_bank"]
    assert first["fitb_entry_id"].startswith("fitb_")
    assert first["normalized_answer"] == "catalyst"
    assert first["used"] is False and first["usage_count"] == 0
    assert alias["alias_of_fitb_entry_id"] == first["fitb_entry_id"]
    assert alias["duplicate_normalized_answer"] is True
    assert catalog.is_pure_text_fitb_value("The reaction helper is ________.", allow_blank=True)
    assert not catalog.is_pure_text_fitb_value("Use NaCl to fill ________.", allow_blank=True)
    assert not catalog.is_pure_text_fitb_value("The answer is 12 mol.", allow_blank=True)
    assert not catalog.is_pure_text_fitb_value("Calculate the ________.", allow_blank=True)
    assert not catalog.is_pure_text_fitb_value("Use the law to find ________.", allow_blank=True)


def test_catalog_prompt_defines_semantic_suitability_for_active_types():
    prompt = catalog._catalog_prompt(
        "source", "English", ["c1"], domain_type="stem", subject="Physics"
    )
    for phrase in (
        "one defensible best answer",
        "word, term, name, concept, or short phrase",
        "cause, reason, justification, mechanism, or relationship",
        "symbolic manipulation, derivation, balancing, solving",
        "grounded verbal quantitative scenario",
        "bounded multi-point synthesis",
    ):
        assert phrase in prompt
    assert "A task represents one\ncoherent educational objective or task family" in prompt
    assert "Identify all meaningful assessment opportunities before constructing task objects" in prompt
    assert "Keep independently taught methods, skills, and objectives\nseparate" in prompt
    assert "Do not target a fixed task count" in prompt


def test_catalog_prompt_defines_one_cognitive_difficulty_classification():
    prompt = catalog._catalog_prompt(
        "source", "English", ["c1"], domain_type="stem", subject="mathematics"
    )
    for phrase in (
        "Record that single grounded cognitive-difficulty classification in difficulty",
        "direct recall, recognition, straightforward substitution",
        "selecting or organizing a method, connecting dependent operations",
        "integrating relationships or constraints, evaluating alternatives",
        "wording length, numerical size, visible step count",
    ):
        assert phrase in prompt


def test_catalog_schema_rejects_removed_metadata_fields():
    payload = {
        "knowledge_anchor": "linear equations", "topic": "algebra",
        "concept": "linear equality", "relationship": "equal operations preserve equality",
        "task_operation": "solve_equation", "student_work_product": "solve for x",
        "target": "value of x", "reasoning_mode": "symbolic_manipulation",
        "allowed_question_types": ["equation"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "scenario_family": None, "text_answerable": True,
        "native_difficulty": "easy", "reasoning_depth": "medium",
        "reasoning_requirements": ["Apply inverse operations."],
        "prerequisites": ["Understand equality."],
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        catalog.CatalogTaskDraft.model_validate(payload)
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("c1"), "tasks": [payload]},
        key="catalog", processed_document_key="processed",
        selected_chunk_ids=["c1"], usage=None,
    )
    assert len(finalized["tasks"]) == 1
    assert not {"topic", "reasoning_depth", "reasoning_requirements"} & finalized["tasks"][0].keys()


def test_current_version_cache_rejects_inconsistent_difficulty_metadata(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    key = "b" * 64
    path = catalog._path_for(key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "cache_key": key,
        "catalog_version": catalog.config.ASSESSMENT_CATALOG_VERSION,
        "tasks": [{
            "native_difficulty": "easy", "reasoning_depth": "medium",
            "supported_difficulties": ["easy"],
            "reasoning_requirements": ["Recall a fact."], "prerequisites": [],
        }],
        "fitb_bank": [],
    }), encoding="utf-8")
    assert catalog._read_cache(key) is None


def test_finalizer_does_not_invent_mcq_or_semantic_types():
    task = {
        "knowledge_anchor": "causal explanation", "topic": "science",
        "concept": "mechanism", "relationship": "cause and effect",
        "task_operation": "explain_process", "student_work_product": "explain",
        "target": "mechanism", "reasoning_mode": "conceptual_reasoning",
        "allowed_question_types": ["why"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "scenario_family": None, "text_answerable": True,
    }
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("c1"), "tasks": [task]},
        key="catalog", processed_document_key="processed", selected_chunk_ids=["c1"],
        usage=None,
    )
    assert finalized["tasks"][0]["allowed_question_types"] == ["why"]


def test_task_family_identity_groups_targets_and_retains_them_as_variations():
    base = {
        "knowledge_anchor": "wavelength", "topic": "waves", "concept": "wavelength",
        "relationship": None, "task_operation": "assess_wavelength",
        "student_work_product": "term", "target": "identify wavelength",
        "reasoning_mode": "conceptual_recall", "allowed_question_types": ["mcq"],
        "evidence_chunk_ids": ["c1"], "required_givens": [], "scenario_family": None,
        "text_answerable": True,
    }
    raw = {"assessment_profile": _profile("c1"), "tasks": [
        base,
        {**base, "student_work_product": "definition", "target": "state wavelength meaning",
         "allowed_question_types": ["definition"]},
        {**base, "reasoning_mode": "conceptual_reasoning", "target": "explain wavelength relation",
         "student_work_product": "explanation", "allowed_question_types": ["why"]},
    ]}
    finalized = catalog._finalize_catalog(
        raw, key="catalog", processed_document_key="processed", selected_chunk_ids=["c1"],
        usage=None,
    )
    assert len(finalized["tasks"]) == 1
    task = finalized["tasks"][0]
    assert {variation["target"] for variation in task["allowed_variations"]} == {
        "state wavelength meaning", "explain wavelength relation",
    }
    assert set(task["allowed_question_types"]) == {"mcq", "definition", "why"}
    assert len({task["coverage_id"] for task in finalized["tasks"]}) == 1


def test_catalog_and_plan_semantics_share_the_same_canonical_identity():
    task = {
        "knowledge_anchor": "photon energy from a level transition",
        "topic": "quantum physics", "concept": "photon energy",
        "relationship": "E = h nu", "task_operation": "calculate_energy",
        "student_work_product": "calculate emitted photon energy",
        "target": "emitted photon energy", "reasoning_mode": "calculation",
        "allowed_question_types": ["word_problem"],
        "evidence_chunk_ids": ["c1"], "required_givens": ["frequency"],
        "scenario_family": "energy-level transition", "text_answerable": True,
    }
    catalog_identity = catalog.canonical_task_ids(task)
    plan_identity = catalog.canonical_task_ids({
        **task,
        "knowledge_focus": task["knowledge_anchor"],
        "knowledge_anchor": None,
    })

    assert catalog_identity is not None
    assert plan_identity == catalog_identity


def test_allocator_prefers_unused_concepts_before_second_operation_on_used_concept():
    def task(task_id, coverage, operation, qtypes):
        return {
            "task_id": task_id, "task_family_id": f"family_{task_id}",
            "coverage_id": coverage, "concept_id": coverage,
            "knowledge_anchor": coverage, "topic": "waves", "concept": coverage,
            "relationship": None, "task_operation": operation,
            "student_work_product": operation, "target": operation,
            "reasoning_mode": "conceptual_recall", "supported_difficulties": ["easy"],
            "allowed_question_types": qtypes, "evidence_chunk_ids": ["c1"],
            "required_givens": [], "scenario_family": None, "text_answerable": True,
        }
    tasks = [
        task("wave_identify", "wavelength", "identify_term", ["mcq"]),
        task("wave_define", "wavelength", "state_definition", ["definition"]),
        task("photon_define", "photon", "state_definition", ["definition"]),
    ]
    plans, issues = catalog.allocate_catalog_plan(
        {"tasks": tasks}, [("mcq", 1), ("definition", 1)], 1, "easy"
    )
    chosen = {
        qtype: [item["task_id"] for item in items]
        for qtype, items in plans[0]["items"].items()
    }
    assert issues == []
    assert chosen == {"mcq": ["wave_identify"], "definition": ["photon_define"]}


def test_catalog_cache_identity_changes_with_compiler_provider_model_and_version():
    base = {"provider": "openai", "model": "gpt-6-luna", "version": "compiler-v2"}
    key = catalog.catalog_cache_key("processed", ["c1"], base)
    compiler_key = catalog.compiler_cache_key("processed", ["c1"], base)
    for changed in (
        {**base, "provider": "deepseek"},
        {**base, "model": "gpt-6-luna-next"},
        {**base, "version": "compiler-v3"},
    ):
        assert key != catalog.catalog_cache_key("processed", ["c1"], changed)
        assert compiler_key != catalog.compiler_cache_key("processed", ["c1"], changed)


def test_stored_non_stem_metadata_routes_compiler_to_deepseek_path(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog.config, "ASSESSMENT_CATALOG_CACHE_DIR", str(tmp_path))
    routed = []
    fake_client = SimpleNamespace(last_usage={})
    monkeypatch.setattr(
        catalog, "create_assessment_compiler_client",
        lambda *, domain_type: routed.append(domain_type) or fake_client,
    )
    profile = _profile("c1")
    profile.update({"subject": "Wrong Model Guess", "domain": "STEM"})
    monkeypatch.setattr(catalog, "request_structured", lambda *_args, **_kwargs: {
        "assessment_profile": profile,
        "tasks": [{
                "knowledge_anchor": "causes of industrialization",
            "concept": "industrial revolution", "relationship": None,
            "task_operation": "explain_causes",
            "student_work_product": "explain historical causes", "target": "industrialization",
            "reasoning_mode": "conceptual_reasoning",
                "allowed_question_types": ["why"], "evidence_chunk_ids": ["c1"],
                "required_givens": [], "scenario_family": None, "text_answerable": True,
                "allowed_variations": [], "variable_givens": [],
                "complexity_boundaries": [], "exact_source_instance": False,
                "native_difficulty": "medium", "prerequisites": [],
            }],
            "fitb_bank": [], "batch_complete": True,
        })
    result = catalog.prepare_assessment_catalog({
        "processed_document_key": "processed-history",
        "retrieved_chunks": [{"child_id": "c1", "content": "Industrialization history."}],
        "planner_context": "[source_chunk_id=c1] Industrialization history.",
        "document_language": "en", "domain_type": "non_stem", "subject": "history",
    })
    assert routed == ["non_stem"]
    stored = result["assessment_catalog"]["assessment_profile"]
    assert stored["domain"] == "NON_STEM"
    assert stored["subject"] == "history"


def test_catalog_groups_semantically_equivalent_relationship_targets_as_variations():
    task = {
        "knowledge_anchor": "energy formula", "topic": "quantum", "concept": "energy",
        "task_operation": "apply_equation", "student_work_product": "write equation",
        "target": "energy", "reasoning_mode": "symbolic_manipulation",
        "allowed_question_types": ["mcq"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "scenario_family": None, "text_answerable": True,
    }
    finalized = catalog._finalize_catalog(
        {
            "assessment_profile": _profile("c1"),
            "tasks": [
                {**task, "relationship": "E_photon = hν", "target": "photon energy"},
                {**task, "relationship": "E_كم = hν", "target": "quantum energy"},
            ],
        },
        key="catalog", processed_document_key="processed", selected_chunk_ids=["c1"],
        usage=None,
    )

    assert len(finalized["tasks"]) == 1
    assert finalized["tasks"][0]["relationship_id"]
    assert [v["target"] for v in finalized["tasks"][0]["allowed_variations"]] == [
        "quantum energy"
    ]


def test_allocator_never_reuses_one_catalog_task_with_metadata_renaming():
    base = {
        "knowledge_anchor": "definition of work", "topic": "work", "concept": "work",
        "relationship": "W = Fd cos theta", "task_operation": "recall",
        "student_work_product": "state meaning", "target": "work", "reasoning_mode": "conceptual_recall",
        "supported_difficulties": ["easy"], "allowed_question_types": ["mcq", "definition"],
        "evidence_chunk_ids": ["c1"], "required_givens": [], "scenario_family": None,
        "text_answerable": True, "coverage_id": "knowledge_work", "relationship_id": "rel_work",
    }
    tasks = [
        {**base, "task_id": "task_work"},
        {**base, "task_id": "task_power", "coverage_id": "knowledge_power",
         "knowledge_anchor": "definition of power", "concept": "power", "target": "power"},
    ]
    plans, issues = catalog.allocate_catalog_plan(
        {"tasks": tasks}, [("mcq", 1), ("definition", 1)], 1, "easy"
    )
    chosen = [item["task_id"] for values in plans[0]["items"].values() for item in values]
    assert issues == []
    assert len(chosen) == len(set(chosen)) == 2


def test_planner_attaches_two_backups_and_activation_materializes_full_contract():
    base = {
        "knowledge_anchor": "solve linear equation", "concept": "linear equation",
        "relationship": "ax+b=c", "task_operation": "solve_equation",
        "student_work_product": "solve for x", "target": "value of x",
        "reasoning_mode": "symbolic_manipulation", "supported_difficulties": ["easy"],
        "allowed_question_types": ["mcq"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "scenario_family": None, "text_answerable": True,
        "coverage_id": "knowledge_equation", "relationship_id": "rel_equation",
    }
    tasks = [
        {**base, "task_id": f"task_{index}", "knowledge_anchor": f"equation {index}",
         "concept": f"equation {index}", "target": f"value {index}",
         "coverage_id": f"knowledge_{index}"}
        for index in range(3)
    ]
    plans, issues = catalog.allocate_catalog_plan(
        {"tasks": tasks}, [("mcq", 1)], 1, "easy"
    )
    assert issues == []
    item = plans[0]["items"]["mcq"][0]
    assert item["task_id"] and len(item["backups"]) == 2
    assert all(backup["variation_id"] for backup in item["backups"])
    assert {backup["task_id"] for backup in item["backups"]} != {item["task_id"]}

    activated = catalog.activate_backup_assignment(
        item, {"tasks": tasks}, slot_id=item["slot_id"], difficulty="easy",
    )
    assert activated is not None
    assert activated["task_id"] == item["backups"][0]["task_id"]
    assert activated["assignment_revision"] == 1
    assert len(activated["backups"]) == 1
    assert activated["permitted_variations"]
    assert activated["effective_givens"] == []


def test_generator_format_never_includes_unused_backups():
    from app.online.prompts import _format_planned_item
    rendered = _format_planned_item(1, {
        "slot_id": "m1_mcq_1", "task_id": "task_A", "concept": "linear equation",
        "target": "value of x", "task_operation": "solve_equation",
        "backups": [{"task_id": "task_B", "variation_id": "var_B"}],
    })
    assert "task_B" not in rendered
    assert "backups" not in rendered


def test_reusable_task_contract_separates_invariants_from_exercise_parameters():
    task = {
        "task_id": "task_systems", "task_family_id": "family_systems",
        "coverage_id": "knowledge_systems", "concept_id": "concept_systems",
        "relationship_id": "relationship_systems", "knowledge_anchor": "linear count systems",
        "topic": "systems", "concept": "two-variable linear systems",
        "relationship": "two totals determine two unknown counts",
        "task_operation": "apply_supported_system_method",
        "student_work_product": "a supported system result", "target": "one system result",
        "reasoning_mode": "calculation", "supported_difficulties": ["easy"],
        "allowed_question_types": ["equation", "word_problem"],
        "evidence_chunk_ids": ["c1"],
        "required_givens": ["counts must be nonnegative integers"],
        "variable_givens": ["the two totals", "which quantity is unknown"],
        "allowed_variations": ["solve", "construct", "verify", "new numerical instance"],
        "complexity_boundaries": ["do not introduce nonlinear systems"],
        "exact_source_instance": False, "scenario_family": "count contexts",
        "text_answerable": True,
    }

    item = catalog.materialize_plan_item(task, "m1_word_problem_1", "easy")

    assert item["required_givens"] == ["counts must be nonnegative integers"]
    assert item["variable_givens"] == ["the two totals", "which quantity is unknown"]
    assert item["allowed_variations"] == ["solve", "construct", "verify", "new numerical instance"]
    assert item["complexity_boundaries"] == ["do not introduce nonlinear systems"]
    assert item["exact_source_instance"] is False


def test_replacement_cannot_select_the_current_task_again():
    tasks = []
    for suffix in ("current", "unused"):
        tasks.append({
            "task_id": f"task_{suffix}",
            "task_family_id": f"family_{suffix}",
            "coverage_id": f"coverage_{suffix}",
            "knowledge_anchor": suffix,
            "topic": "physics",
            "concept": suffix,
            "relationship": suffix,
            "task_operation": "identify_formula",
            "student_work_product": "write a formula",
            "target": suffix,
            "reasoning_mode": "symbolic_manipulation",
            "supported_difficulties": ["medium"],
            "allowed_question_types": ["equation"],
            "evidence_chunk_ids": ["c1"],
            "required_givens": [],
            "scenario_family": None,
            "text_answerable": True,
        })
    current = catalog.materialize_plan_item(tasks[0], "m1_equation_1", "medium")
    plans = [{"model_number": 1, "items": {"equation": [current]}}]

    replacement = catalog.unused_catalog_replacement(
        {"tasks": tasks}, plans, "m1_equation_1", "equation", "medium"
    )

    assert replacement is not None
    assert replacement["task_id"] == "task_unused"
    assert replacement["task_family_id"] == "family_unused"


def test_replacement_uses_unused_operation_on_used_concept_before_task_reuse():
    base = {
        "concept_id": "concept_wave", "knowledge_anchor": "wave relation",
        "topic": "waves", "concept": "wave relation", "relationship": "c = lambda nu",
        "reasoning_mode": "symbolic_manipulation", "supported_difficulties": ["medium"],
        "allowed_question_types": ["equation"], "evidence_chunk_ids": ["c1"],
        "required_givens": [], "scenario_family": None, "text_answerable": True,
    }
    identify = {
        **base, "task_id": "identify", "task_family_id": "family_identify",
        "coverage_id": "coverage_wave", "task_operation": "identify_relationship",
        "student_work_product": "relationship", "target": "wave relation",
    }
    explain = {
        **base, "task_id": "explain", "task_family_id": "family_explain",
        "coverage_id": "coverage_wave",
    }
    explain.update({
        "task_operation": "explain_relationship",
        "student_work_product": "explanation",
        "target": "inverse relationship",
    })
    current = catalog.materialize_plan_item(identify, "s_current", "medium")
    plans = [{"model_number": 1, "items": {"equation": [current]}}]

    replacement = catalog.unused_catalog_replacement(
        {"tasks": [identify, explain]}, plans, "s_current", "equation", "medium"
    )

    assert replacement is not None
    assert replacement["task_id"] == "explain"


def _equation_task(task_id: str, family: str, coverage: str) -> dict:
    return {
        "task_id": task_id, "task_family_id": family, "coverage_id": coverage,
        "concept_id": f"concept_{task_id}", "knowledge_anchor": task_id,
        "topic": "algebra", "concept": task_id, "relationship": "linear model",
        "task_operation": "write_equation", "student_work_product": "equation",
        "target": task_id, "reasoning_mode": "symbolic_manipulation",
        "supported_difficulties": ["medium"], "allowed_question_types": ["equation"],
        "evidence_chunk_ids": ["c1"], "required_givens": [],
        "scenario_family": None, "text_answerable": True,
    }


def test_catalog_exhaustion_prefers_unused_task_even_when_family_is_used():
    current_task = _equation_task("current", "family_current", "coverage_current")
    occupied_task = _equation_task("occupied", "family_shared", "coverage_shared")
    unused_same_family = _equation_task("unused", "family_shared", "coverage_unused")
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current_task, "s_current", "medium"),
        catalog.materialize_plan_item(occupied_task, "s_occupied", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current_task, occupied_task, unused_same_family]},
        plans, "s_current", "equation", "medium",
    )

    assert replacement["task_id"] == "unused"
    assert replacement["catalog_replacement_stage"] == "shared_rank_unused_task"
    assert replacement.get("reused_due_to_catalog_exhaustion") is not True
    assert "s_occupied" not in replacement["forced_duplicate_slot_ids"]


def test_duplicate_replacement_ignores_concept_score_and_uses_deterministic_id_tie_break():
    current = _equation_task("current", "family_current", "coverage_current")
    current["concept_id"] = "concept_current"
    occupied = _equation_task("occupied", "family_occupied", "coverage_occupied")
    occupied["concept_id"] = "concept_used"
    unused_on_used_concept = _equation_task(
        "unused_used_concept", "family_new_operation", "coverage_new_operation"
    )
    unused_on_used_concept["concept_id"] = "concept_used"
    unused_concept = _equation_task(
        "unused_concept", "family_unused_concept", "coverage_unused_concept"
    )
    unused_concept["concept_id"] = "concept_unused"
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current, "s_replace", "medium"),
        catalog.materialize_plan_item(occupied, "s_existing", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, occupied, unused_on_used_concept, unused_concept]},
        plans, "s_replace", "equation", "medium",
    )

    assert replacement["task_id"] == "unused_concept"
    assert replacement["catalog_replacement_stage"] == "shared_rank_unused_task"


def test_duplicate_replacement_uses_task_id_tie_break_not_breadth():
    current = _equation_task("current", "family_current", "coverage_current")
    repeated = _equation_task("a_repeated", "family_repeated", "coverage_shared")
    broader = _equation_task("z_broader", "family_broader", "coverage_shared")
    repeated.update({
        "concept_id": "concept_shared", "task_operation": "repeated_operation",
        "target": "repeated_target", "reasoning_mode": "repeated_reasoning",
    })
    broader.update({
        "concept_id": "concept_shared", "task_operation": "unused_operation",
        "target": "unused_target", "reasoning_mode": "unused_reasoning",
    })
    active_overlap = _equation_task(
        "active_overlap", "family_overlap", "coverage_other"
    )
    active_overlap.update({
        "concept_id": "concept_other", "task_operation": "repeated_operation",
        "target": "repeated_target", "reasoning_mode": "repeated_reasoning",
    })
    removed_overlap = _equation_task(
        "removed_overlap", "family_removed", "coverage_other"
    )
    removed_overlap.update({
        "concept_id": "concept_other", "task_operation": "unused_operation",
        "target": "unused_target", "reasoning_mode": "unused_reasoning",
    })
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current, "s_replace", "medium"),
        catalog.materialize_plan_item(active_overlap, "s_active", "medium"),
        catalog.materialize_plan_item(removed_overlap, "s_removed", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, repeated, broader]}, plans,
        "s_replace", "equation", "medium",
        active_slot_ids={"s_replace", "s_active"},
    )

    assert replacement["task_id"] == "a_repeated"
    assert replacement["task_reused"] is False


def test_duplicate_replacement_uses_other_used_task_before_original_task():
    task_a = _equation_task("task_a", "family_a", "coverage_a")
    task_b = _equation_task("task_b", "family_b", "coverage_b")
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(task_a, "s_replace", "medium"),
        catalog.materialize_plan_item(task_b, "s_existing", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [task_a, task_b]}, plans, "s_replace", "equation", "medium",
        forced_duplicate_slot_ids=["s_conflict"],
        forced_duplicate_question_ids=["q_conflict"],
    )

    assert replacement["catalog_replacement_stage"] == "shared_rank_least_used_task"
    assert replacement["reused_due_to_catalog_exhaustion"] is True
    assert replacement["task_id"] == "task_a"
    assert replacement["reuse_reason"] == "no_unused_compatible_task"
    assert replacement["forced_duplicate_slot_ids"] == ["s_conflict"]
    assert replacement["forced_duplicate_question_ids"] == ["q_conflict"]
    inventory = replacement["task_inventory"]
    assert inventory["all_unused_compatible_count"] == 1
    assert inventory["eligible_unused_after_exclusions_count"] == 1
    assert inventory["remaining_unused_compatible_count"] == 0


def test_catalog_task_remains_reusable_after_three_prior_uses():
    current = _equation_task("current", "family_current", "coverage_current")
    reusable = _equation_task("reusable", "family_reusable", "coverage_reusable")
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current, "s_replace", "medium"),
        *[
            catalog.materialize_plan_item(reusable, f"s_used_{index}", "medium")
            for index in range(3)
        ],
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, reusable]}, plans, "s_replace", "equation", "medium",
    )

    assert replacement["task_id"] == "current"
    assert replacement["task_reused"] is True
    assert replacement["task_usage_count"] == 1
    assert replacement["reuse_mode"] == "intentional_practice_variation"
    assert replacement["source_evidence_ids"]


def test_duplicate_replacement_ranks_used_tasks_only_by_usage_then_id():
    current = _equation_task("current", "family_current", "coverage_current")
    crowded = _equation_task("a_crowded", "family_crowded", "coverage_crowded")
    sparse = _equation_task("z_sparse", "family_sparse", "coverage_sparse")
    active_overlap = _equation_task("active_overlap", "family_overlap", "coverage_crowded")
    removed_overlap = _equation_task("removed_overlap", "family_removed", "coverage_sparse")
    other_model_overlap = _equation_task("other_overlap", "family_other", "coverage_sparse")
    plans = [
        {"model_number": 1, "items": {"equation": [
            catalog.materialize_plan_item(current, "m1_replace", "medium"),
            catalog.materialize_plan_item(crowded, "m1_crowded", "medium"),
            catalog.materialize_plan_item(sparse, "m1_sparse", "medium"),
            catalog.materialize_plan_item(active_overlap, "m1_active_overlap", "medium"),
            catalog.materialize_plan_item(removed_overlap, "m1_removed", "medium"),
        ]}},
        {"model_number": 2, "items": {"equation": [
            catalog.materialize_plan_item(other_model_overlap, "m2_other", "medium"),
        ]}},
    ]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, crowded, sparse]}, plans,
        "m1_replace", "equation", "medium",
        active_slot_ids={"m1_replace", "m1_crowded", "m1_sparse", "m1_active_overlap"},
    )

    assert replacement["task_id"] == "a_crowded"
    assert replacement["catalog_replacement_stage"] == "shared_rank_least_used_task"
    inventory = replacement["task_inventory"]
    assert inventory["compatible_used_task_ids"] == ["a_crowded", "z_sparse"]
    assert inventory["compatible_unused_task_ids"] == ["current"]


def test_duplicate_replacement_uses_original_task_only_after_alternatives_excluded():
    current = _equation_task("current", "family_current", "coverage_current")
    alternative = _equation_task("alternative", "family_alternative", "coverage_alternative")
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current, "s_replace", "medium"),
        catalog.materialize_plan_item(alternative, "s_existing", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, alternative]}, plans,
        "s_replace", "equation", "medium",
        excluded_task_ids={"alternative"},
        forced_duplicate_slot_ids=["s_conflict"],
        forced_duplicate_question_ids=["q_conflict"],
    )

    assert replacement["task_id"] == "current"
    assert replacement["catalog_replacement_stage"] == "shared_rank_least_used_task"
    assert replacement["task_reused"] is True


def test_duplicate_replacement_does_not_rank_operation_target_or_reasoning_breadth():
    current = _equation_task("current", "family_current", "coverage_current")
    repeated = _equation_task("a_repeated", "family_repeated", "coverage_shared")
    broader = _equation_task("z_broader", "family_broader", "coverage_shared")
    repeated.update({
        "concept_id": "concept_shared", "task_operation": "repeat_operation",
        "target": "repeat_target", "reasoning_mode": "repeat_reasoning",
    })
    broader.update({
        "concept_id": "concept_shared", "task_operation": "broader_operation",
        "target": "broader_target", "reasoning_mode": "broader_reasoning",
    })
    overlap = _equation_task("overlap", "family_repeated", "coverage_other")
    overlap.update({
        "concept_id": "concept_other", "task_operation": "repeat_operation",
        "target": "repeat_target", "reasoning_mode": "repeat_reasoning",
    })
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(current, "s_replace", "medium"),
        catalog.materialize_plan_item(repeated, "s_repeated", "medium"),
        catalog.materialize_plan_item(broader, "s_broader", "medium"),
        catalog.materialize_plan_item(overlap, "s_overlap", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [current, repeated, broader]}, plans,
        "s_replace", "equation", "medium",
        active_slot_ids={"s_replace", "s_repeated", "s_broader", "s_overlap"},
    )

    assert replacement["task_id"] == "a_repeated"


def test_explicitly_excluded_original_task_falls_back_to_other_used_task():
    task_a = _equation_task("task_a", "family_a", "coverage_a")
    task_b = _equation_task("task_b", "family_b", "coverage_b")
    plans = [{"model_number": 1, "items": {"equation": [
        catalog.materialize_plan_item(task_a, "s_replace", "medium"),
        catalog.materialize_plan_item(task_b, "s_existing", "medium"),
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [task_a, task_b]}, plans, "s_replace", "equation", "medium",
        excluded_task_ids={"task_a"},
    )

    assert replacement["catalog_replacement_stage"] == "shared_rank_least_used_task"
    assert replacement["task_id"] == "task_b"
    inventory = replacement["task_inventory"]
    assert inventory["all_unused_compatible_count"] == 1
    assert inventory["eligible_unused_after_exclusions_count"] == 0
    assert inventory["excluded_compatible_task_ids"] == ["task_a"]


def test_fitb_replacement_prefers_unused_answer_separately_from_task_state():
    current = catalog.canonical_fitb_entry({
        "answer": "Lyman series", "evidence_chunk_id": "c1",
        "clue_basis": "hydrogen series ending at the ground level",
    }, {"c1"})
    unused_answer = catalog.canonical_fitb_entry({
        "answer": "Paschen series", "evidence_chunk_id": "c1",
        "clue_basis": "hydrogen series ending at the third level",
    }, {"c1"})
    plans = [{"model_number": 1, "items": {"fill_in_the_blank": [
        catalog.materialize_fitb_plan_item(current, "m1_fill_in_the_blank_1", "medium")
    ]}}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [], "fitb_bank": [current, unused_answer]}, plans,
        "m1_fill_in_the_blank_1", "fill_in_the_blank", "medium",
        used_fitb_answer_keys={"سلسلة ليمان", "Balmer series"},
    )

    assert replacement["fitb_entry_id"] == unused_answer["fitb_entry_id"]
    assert replacement["task_id"] is None
    assert replacement["fitb_entry_reused"] is False
    inventory = replacement["task_inventory"]
    # Replacing the current slot frees its former entry while reserving the new one.
    assert inventory["compatible_unused_count"] == 1
    assert catalog.normalize_fitb_answer_key("سلسلة ليمان") == "lyman"
    assert catalog.normalize_fitb_answer_key("Lyman series") == "lyman"


def test_fitb_replacement_reuses_least_used_entry_after_bank_exhaustion():
    current = catalog.canonical_fitb_entry({
        "answer": "Lyman series", "evidence_chunk_id": "c1",
        "clue_basis": "hydrogen series ending at the ground level",
    }, {"c1"})
    alternate = catalog.canonical_fitb_entry({
        "answer": "Paschen series", "evidence_chunk_id": "c1",
        "clue_basis": "hydrogen series ending at the third level",
    }, {"c1"})
    plans = [{"model_number": 1, "items": {
        "fill_in_the_blank": [
            catalog.materialize_fitb_plan_item(current, "m1_fill_in_the_blank_1", "medium"),
            catalog.materialize_fitb_plan_item(alternate, "m1_fill_in_the_blank_2", "medium"),
        ],
    }}]

    replacement = catalog.catalog_exhaustion_replacement(
        {"tasks": [], "fitb_bank": [current, alternate]}, plans,
        "m1_fill_in_the_blank_1", "fill_in_the_blank", "medium",
        used_fitb_answer_keys={"Lyman series", "Balmer series"},
    )

    assert replacement["fitb_entry_id"] == alternate["fitb_entry_id"]
    assert replacement["fitb_entry_reused"] is True
    assert replacement["catalog_replacement_stage"] == "reused_fitb_entry_after_bank_exhaustion"


def _family_task_with_variations() -> dict:
    return {
        "knowledge_anchor": "Linear account balance",
        "concept": "Model and analyze a linear balance",
        "relationship": "B(n) = B0 - 25n",
        "task_operation": "model_linear_balance",
        "student_work_product": "balance equation",
        "target": "balance equation",
        "reasoning_mode": "symbolic_manipulation",
        "allowed_question_types": ["equation"],
        "evidence_chunk_ids": ["chunk_12", "chunk_13"],
        "required_givens": ["deduction per meeting"],
        "allowed_variations": [
            {
                "target": "initial balance", "operation": "calculate",
                "givens": ["deduction", "meeting count", "remaining balance"],
                "question_types": ["word_problem", "mcq"],
                "evidence_chunk_ids": ["chunk_12"],
                "reasoning_mode": "calculation", "student_work_product": "initial balance",
            },
            {
                "target": "meeting count until zero balance", "operation": "calculate",
                "givens": ["initial balance", "deduction per meeting"],
                "question_types": ["word_problem"],
                "reasoning_mode": "calculation", "student_work_product": "meeting count",
            },
        ],
        "variable_givens": ["deduction", "meeting count", "remaining balance"],
        "complexity_boundaries": ["linear balances only"],
        "exact_source_instance": False,
        "scenario_family": "account balance",
        "text_answerable": True,
        "native_difficulty": "medium",
        "prerequisites": ["linear equations"],
    }


def test_variation_ids_evidence_inheritance_and_question_type_union():
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("chunk_12"), "tasks": [_family_task_with_variations()]},
        key="catalog", processed_document_key="processed",
        selected_chunk_ids=["chunk_12", "chunk_13"], usage=None,
    )
    task = finalized["tasks"][0]
    assert set(task["allowed_question_types"]) == {"equation", "word_problem", "mcq"}
    assert len({v["variation_id"] for v in task["allowed_variations"]}) == 3
    assert all(len(v["question_types"]) == 1 for v in task["allowed_variations"])
    grouped = {}
    for variation in task["allowed_variations"]:
        grouped.setdefault(variation["variation_group_id"], set()).update(
            variation["question_types"]
        )
    assert {"mcq", "word_problem"} in grouped.values()
    initial_balance = [
        value for value in task["allowed_variations"]
        if value["target"] == "initial balance"
    ]
    assert all(value["evidence_chunk_ids"] == ["chunk_12"] for value in initial_balance)
    inherited = next(
        value for value in catalog.permitted_task_variations(task, "word_problem")
        if value["target"] == "meeting count until zero balance"
    )
    assert inherited["evidence_chunk_ids"] is None
    assert inherited["target"] == "meeting count until zero balance"


def test_invalid_variation_evidence_is_dropped_without_rejecting_task():
    task = _family_task_with_variations()
    task["allowed_variations"][0]["evidence_chunk_ids"] = ["chunk_outside"]
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("chunk_12"), "tasks": [task]},
        key="catalog", processed_document_key="processed",
        selected_chunk_ids=["chunk_12", "chunk_13"], usage=None,
    )
    assert len(finalized["tasks"]) == 1
    assert [v["target"] for v in finalized["tasks"][0]["allowed_variations"]] == [
        "meeting count until zero balance"
    ]


def test_method_specific_objectives_do_not_collapse_and_ids_ignore_primary_angle():
    task = _family_task_with_variations()
    same_objective = {**task, "target": "starting balance", "student_work_product": "value"}
    elimination = {**task, "task_operation": "solve_by_elimination", "scenario_family": "linear systems"}
    substitution = {**task, "task_operation": "solve_by_substitution", "scenario_family": "linear systems"}
    assert catalog.canonical_task_ids(task)["task_id"] == catalog.canonical_task_ids(same_objective)["task_id"]
    assert catalog.canonical_task_ids(elimination)["task_id"] != catalog.canonical_task_ids(substitution)["task_id"]


def test_generator_binds_compatible_variation_and_effective_evidence():
    from app.online.exam_builder import _bind_selected_variation

    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("chunk_12"), "tasks": [_family_task_with_variations()]},
        key="catalog", processed_document_key="processed",
        selected_chunk_ids=["chunk_12", "chunk_13"], usage=None,
    )["tasks"][0]
    plan = catalog.materialize_plan_item(finalized, "m1_word_problem_1", "medium")
    chosen = next(v for v in plan["permitted_variations"] if v["target"] == "initial balance")
    question = {"selected_variation_id": chosen["variation_id"]}
    assert _bind_selected_variation(question, plan, "word_problem") is True
    assert question["effective_evidence_chunk_ids"] == ["chunk_12"]
    assert _bind_selected_variation(
        {"selected_variation_id": chosen["variation_id"]}, plan, "equation"
    ) is False
    other = next(
        v for v in plan["permitted_variations"]
        if v["variation_id"] != plan["selected_variation_id"]
    )
    assert _bind_selected_variation(
        {"selected_variation_id": other["variation_id"]}, plan, "word_problem"
    ) is False


def test_materialize_binds_self_contained_variation_when_primary_lacks_givens():
    task = {
        "task_id": "task_points", "task_family_id": "family_points",
        "coverage_id": "coverage_points", "concept_id": "concept_points",
        "knowledge_anchor": "distance between points",
        "concept": "coordinate geometry", "relationship": None,
        "task_operation": "derive_distance", "student_work_product": "distance",
        "target": "distance between two points",
        "reasoning_mode": "symbolic_manipulation",
        "allowed_question_types": ["mcq"], "primary_question_types": ["mcq"],
        "evidence_chunk_ids": ["c1"], "required_givens": [],
        "allowed_variations": [{
            "target": "distance between (3, 2) and (-3, 5)",
            "operation": "calculate_distance",
            "givens": ["points (3, 2) and (-3, 5)"],
            "question_types": ["mcq"],
            "reasoning_mode": "calculation",
            "student_work_product": "distance",
        }],
        "scenario_family": None, "text_answerable": True,
    }

    item = catalog.materialize_plan_item(task, "m1_mcq_1", "medium")

    assert item["selected_variation_id"] == next(
        value["variation_id"] for value in item["permitted_variations"]
        if value["target"] == "distance between (3, 2) and (-3, 5)"
    )
    assert item["target"] == "distance between (3, 2) and (-3, 5)"
    assert item["task_operation"] == "calculate_distance"
    assert item["given_conditions"] == ["points (3, 2) and (-3, 5)"]


def test_materialize_prefers_visual_variation_with_text_givens():
    task = {
        "task_id": "task_graph", "task_family_id": "family_graph",
        "coverage_id": "coverage_graph", "concept_id": "concept_graph",
        "knowledge_anchor": "linear equations from graphs",
        "concept": "linear equations", "relationship": None,
        "task_operation": "interpret_graph", "student_work_product": "equation",
        "target": "equation represented by the graph",
        "reasoning_mode": "representation_interpretation",
        "allowed_question_types": ["mcq"], "primary_question_types": ["mcq"],
        "evidence_chunk_ids": ["c1"], "required_givens": [],
        "allowed_variations": [{
            "target": "equation 2x - 6y = 12",
            "operation": "interpret_equation",
            "givens": ["the graph shows 2x - 6y = 12"],
            "question_types": ["mcq"],
            "reasoning_mode": "representation_interpretation",
            "student_work_product": "equation",
        }],
        "scenario_family": None, "text_answerable": True,
    }

    item = catalog.materialize_plan_item(task, "m1_mcq_1", "medium")

    assert item["selected_variation_id"] == next(
        value["variation_id"] for value in item["permitted_variations"]
        if value["target"] == "equation 2x - 6y = 12"
    )
    assert item["given_conditions"] == ["the graph shows 2x - 6y = 12"]


def test_arabic_variation_metadata_and_evidence_are_preserved():
    values = catalog._normalize_variations([{
        "target": "الزوج المرتب", "operation": "solve_by_elimination",
        "givens": ["نظام معادلتين"], "question_types": ["equation"],
        "evidence_chunk_ids": ["مقطع_١"], "reasoning_mode": "calculation",
    }])
    assert values[0]["target"] == "الزوج المرتب"
    assert values[0]["evidence_chunk_ids"] == ["مقطع_١"]
    assert values[0]["variation_id"].startswith("variation_")


def test_identity_is_stable_when_unordered_restriction_lists_are_reordered():
    task = _family_task_with_variations()
    task["required_givens"] = ["nonnegative balance", "fixed deduction"]
    task["complexity_boundaries"] = ["whole meetings", "linear balances only"]
    reordered = {
        **task,
        "required_givens": list(reversed(task["required_givens"])),
        "complexity_boundaries": list(reversed(task["complexity_boundaries"])),
    }
    assert catalog.canonical_task_ids(task)["task_id"] == catalog.canonical_task_ids(reordered)["task_id"]

    variation = task["allowed_variations"][0]
    reversed_givens = {**variation, "givens": list(reversed(variation["givens"]))}
    assert (
        catalog._normalize_variations([variation])[0]["variation_id"]
        == catalog._normalize_variations([reversed_givens])[0]["variation_id"]
    )


def test_profile_uses_effective_type_specific_variation_operation():
    task = _family_task_with_variations()
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("chunk_12"), "tasks": [task]},
        key="catalog", processed_document_key="processed",
        selected_chunk_ids=["chunk_12", "chunk_13"], usage=None,
    )
    profile = finalized["assessment_profile"]["question_types"]
    assert "calculate" in profile["word_problem"]["task_operations"]
    assert "calculate" in profile["mcq"]["task_operations"]
    assert "model_linear_balance" not in profile["word_problem"]["task_operations"]


def test_shared_rank_uses_usage_before_difficulty_and_ids_only_for_ties():
    variation_a = {"variation_id": "v-a", "question_types": ["equation"]}
    variation_b = {"variation_id": "v-b", "question_types": ["equation"]}
    easy_used = ({"task_id": "task-a"}, "easy", variation_a)
    medium_unused = ({"task_id": "task-b"}, "medium", variation_b)
    ranked = catalog.rank_task_variation_candidates(
        [easy_used, medium_unused], question_type="equation",
        requested_difficulty="easy", task_usage={"task-a": 1, "task-b": 0},
    )
    assert ranked == [medium_unused, easy_used]
    assert catalog._difficulty_distance("easy", "medium") == 1
    assert catalog._difficulty_distance("easy", "hard") == 2
    assert (
        catalog.normalize_planner_diversity_text("Solve linear equations")
        == catalog.normalize_planner_diversity_text("Solving linear equations")
    )
    assert (
        catalog.normalize_planner_diversity_text("حَلُّ المُعَادَلاتِ الخطية")
        == catalog.normalize_planner_diversity_text("حل المعادلات الخطية")
    )
    assert catalog.normalize_planner_diversity_text("x + 1") != catalog.normalize_planner_diversity_text("x - 1")


def test_variation_scoping_is_idempotent_for_reuse_counting():
    task = _family_task_with_variations()
    task.update(catalog.canonical_task_ids(task) or {})
    first = catalog.permitted_task_variations(task)
    second = catalog.permitted_task_variations({**task, "allowed_variations": first})
    assert [value["variation_group_id"] for value in first] == [
        value["variation_group_id"] for value in second
    ]
def test_structured_true_false_response_form_rejects_written_justification():
    incompatible = {
        "variation_id": "v-justify", "question_types": ["true_false"],
        "operation": "judge_and_justify", "target": "claim",
        "student_work_product": "judgment with explanation",
        "reasoning_mode": "logical_proof_reasoning", "givens": [],
        "evidence_chunk_ids": ["c1"], "numeric_values_may_change": False,
        "required_response_components": ["boolean_judgment", "written_justification"],
    }
    compatible = {
        **incompatible, "variation_id": "v-judge", "operation": "judge",
        "required_response_components": ["boolean_judgment"],
    }
    assert catalog.variation_response_form_compatible(
        incompatible, "true_false"
    ) is False
    assert catalog.variation_response_form_compatible(
        compatible, "true_false"
    ) is True
    task = {
        "task_id": "t1", "text_answerable": True,
        "task_operation": "judge", "target": "claim",
        "student_work_product": "judgment", "reasoning_mode": "logical_proof_reasoning",
        "evidence_chunk_ids": ["c1"], "allowed_question_types": ["true_false"],
        "permitted_variations": [incompatible, compatible],
    }
    assert [value["variation_id"] for value in catalog.eligible_task_variation_candidates(
        task, "true_false", variations=[incompatible, compatible],
    )] == ["v-judge"]

def test_explicit_why_variation_wins_over_identification_primary():
    task = {
        "task_id": "task_lever",
        "task_family_id": "family_lever",
        "coverage_id": "coverage_lever",
        "knowledge_anchor": "human lever components",
        "concept": "A human lever has a bone, muscle force, joint pivot, and resistance.",
        "relationship": "Bone is the rigid bar; muscle contraction is the effort; joint is the pivot; body weight is the resistance.",
        "task_operation": "identify_components_of_human_lever_system",
        "student_work_product": "identify the four parts and their roles",
        "target": "parts of the human lever system",
        "reasoning_mode": "conceptual_recall",
        "allowed_question_types": ["mcq", "why"],
        "evidence_chunk_ids": ["chunk-lever"],
        "required_givens": [],
        "allowed_variations": [
            {
                "target": "choose the components that make up the human lever",
                "operation": "recognize_human_lever_components",
                "question_types": ["mcq"],
                "student_work_product": "select the components",
                "required_response_components": ["selection"],
            },
            {
                "target": "explain the role of each human lever component",
                "operation": "explain_roles_of_lever_components",
                "question_types": ["why"],
                "student_work_product": "explain each part's role",
                "required_response_components": ["short_text", "written_justification"],
            },
        ],
        "variable_givens": [],
        "complexity_boundaries": [],
        "exact_source_instance": False,
        "scenario_family": "human lever",
        "text_answerable": True,
        "native_difficulty": "easy",
        "prerequisites": [],
        "allowed_transformations": [],
    }
    task.update(catalog.canonical_task_ids(task) or {})
    why_variations = catalog.permitted_task_variations(task, "why")
    assert len(why_variations) == 1
    assert why_variations[0]["operation"] == "explain_roles_of_lever_components"
    assert all(
        variation["operation"] != "identify_components_of_human_lever_system"
        for variation in why_variations
    )
    item = catalog.materialize_plan_item(task, "m1_why_3", "easy")
    assert item["selected_variation_id"] == why_variations[0]["variation_id"]
    assert item["task_operation"] == "explain_roles_of_lever_components"
    assert item["required_response_components"] == ["short_text", "written_justification"]


def test_ranking_rejects_variation_without_question_type_metadata():
    task = {"task_id": "task_empty", "task_operation": "explain_x"}
    variation = {"variation_id": "variation_empty", "question_types": []}
    assert catalog.rank_task_variation_candidates(
        [(task, "easy", variation)],
        question_type="why", requested_difficulty="mix", task_usage={},
    ) == []

def test_fitb_comparison_normalizes_arabic_articles_and_english_articles():
    from app.online.assessment_catalog import fitb_comparison_key
    assert fitb_comparison_key("الآلة البسيطة") == fitb_comparison_key("آلة بسيطة")
    assert fitb_comparison_key("Force") == fitb_comparison_key("A force")
    assert fitb_comparison_key("القوة") == fitb_comparison_key("قوة")
    assert fitb_comparison_key("الآلة البسيطة") != fitb_comparison_key("الطاقة الحركية")


def test_compiler_schema_carries_source_example_givens_end_to_end():
    payload = {
        "anchor": "power comparison",
        "concept": "Equal work completed in less time has greater power.",
        "relation": "P = W/t",
        "operation": "compare_power_for_equal_work",
        "work_product": "select the greater power",
        "target": "greater power",
        "mode": "comparison_prediction",
        "question_types": ["mcq"],
        "evidence_ids": ["c1"],
        "required_givens": ["the work is equal"],
        "example_givens": ["first forklift: 5 s", "second forklift: 10 s"],
        "variations": [],
        "scenario_family": None,
        "answerable": True,
        "difficulty": "easy",
    }
    parsed = catalog.CompactCatalogTask.model_validate(payload).model_dump()
    assert parsed["source_example_givens"] == [
        "first forklift: 5 s", "second forklift: 10 s",
    ]
    assert parsed["required_givens"] == ["the work is equal"]


def test_allocation_prefers_distinct_semantics_across_different_task_ids():
    def task(task_id: str, operation: str, target: str) -> dict:
        value = {
            "task_id": task_id,
            "knowledge_anchor": "energy",
            "concept": "Energy calculation" if operation == "calculate_energy" else "Power comparison",
            "relationship": "E = Pt" if operation == "calculate_energy" else "P = W/t",
            "task_operation": operation,
            "student_work_product": "numeric result",
            "target": target,
            "reasoning_mode": "calculation",
            "allowed_question_types": ["word_problem"],
            "evidence_chunk_ids": ["c1"],
            "required_givens": [], "variable_givens": [],
            "complexity_boundaries": [], "exact_source_instance": False,
            "text_answerable": True, "native_difficulty": "medium",
            "allowed_variations": [], "prerequisites": [], "allowed_transformations": [],
        }
        value.update(catalog.canonical_task_ids(value) or {})
        value["task_id"] = task_id
        return value

    first = task("task-a", "calculate_energy", "energy")
    duplicate = task("task-b", "calculate_energy", "energy")
    distinct = task("task-c", "compare_power", "greater power")
    plans, _issues = catalog.allocate_catalog_plan(
        {"tasks": [first, duplicate, distinct], "fitb_bank": []},
        [("word_problem", 2)], 1, "medium",
    )
    items = plans[0]["items"]["word_problem"]
    assert len(items) == 2
    assert {item["task_operation"] for item in items} == {
        "calculate_energy", "compare_power",
    }


def test_allocation_skips_stale_quantitative_fitb_clue():
    invalid = {
        "fitb_entry_id": "fitb-bad", "answer": "الآلة المثالية",
        "normalized_answer": "آلة مثالية", "evidence_chunk_id": "c1",
        "clue_basis": "كفاءتها 100%", "alias_of_fitb_entry_id": None,
    }
    valid = {
        "fitb_entry_id": "fitb-good", "answer": "الرافعة",
        "normalized_answer": "رافعة", "evidence_chunk_id": "c1",
        "clue_basis": "آلة بسيطة تدور حول نقطة ارتكاز",
        "alias_of_fitb_entry_id": None,
    }
    plans, _issues = catalog.allocate_catalog_plan(
        {"tasks": [], "fitb_bank": [invalid, valid]},
        [("fill_in_the_blank", 1)], 1, "easy",
    )
    assert plans[0]["items"]["fill_in_the_blank"][0]["fitb_entry_id"] == "fitb-good"


def test_formula_variation_retains_multi_chunk_relationship_evidence():
    task = {
        "knowledge_anchor": "constant-force work from a parallel component",
        "concept": "Work uses the force component parallel to displacement.",
        "relationship": "W = F_parallel d",
        "equation_structure": "W = F_parallel d",
        "variable_parameters": ["F_parallel", "d"],
        "validity_constraints": ["force is constant"],
        "task_operation": "calculate_work",
        "student_work_product": "calculation",
        "target": "work by the specified force",
        "reasoning_mode": "calculation",
        "allowed_question_types": ["mcq"],
        "evidence_chunk_ids": ["premise-work", "premise-component"],
        "required_givens": [], "source_example_givens": [],
        "variable_givens": [], "complexity_boundaries": [],
        "exact_source_instance": False, "scenario_family": None,
        "text_answerable": True, "native_difficulty": "medium",
        "prerequisites": [], "allowed_transformations": [{
            "transformation": "substitute_parallel_component",
            "evidence_chunk_ids": ["premise-work", "premise-component"],
            "support": "Work uses the parallel component and the component is defined from the angle.",
        }],
        "allowed_variations": [{
            "target": "work by an angled force", "operation": "select_work_relation",
            "concept": "Combine the supported work and component premises.",
            "equation_structure": "W = F_parallel*d; F_parallel = F*cos(theta)",
            "variables": ["F", "d", "theta"],
            "constraints": ["theta is between force and displacement"],
            "givens": ["W = F_parallel*d", "F_parallel = F*cos(theta)"],
            "question_types": ["mcq"],
            # Deliberately incomplete compiler narrowing: finalization restores
            # the other premise chunk for formula-bearing variations.
            "evidence_chunk_ids": ["premise-component"],
            "reasoning_mode": "representation_interpretation",
            "student_work_product": "select the supported relationship",
            "required_response_components": ["selection"],
        }],
    }
    finalized = catalog._finalize_catalog(
        {"assessment_profile": _profile("premise-work"), "tasks": [task], "fitb_bank": []},
        key="k", processed_document_key="p",
        selected_chunk_ids=["premise-work", "premise-component"], usage=None,
    )
    variations = catalog.eligible_task_variations(finalized["tasks"][0], "mcq")
    assert set(variations[0]["evidence_chunk_ids"]) == {
        "premise-work", "premise-component",
    }


def test_catalog_prompt_separates_explicit_derivable_and_example_specific_claims():
    prompt = catalog._catalog_prompt(
        "source", "English", ["c1", "c2"], domain_type="mixed", subject="History",
    )
    assert "Explicit relationship" in prompt
    assert "Derivable relationship" in prompt
    assert "Example-specific relationship" in prompt
    assert "essential" in prompt and "premise" in prompt
    assert "historical cause" in prompt
    assert "algorithm guarantee" in prompt
    assert "narrow" in prompt and "omit the variation" in prompt


def test_finalization_rejects_one_clue_mapped_to_multiple_fitb_answers():
    raw = {
        "assessment_profile": _profile("c1"), "tasks": [],
        "fitb_bank": [
            {"answer": "الآلات", "evidence_chunk_id": "c1",
             "clue_basis": "الاسم العام للأجهزة التي تسهل إنجاز المهام"},
            {"answer": "الروافع", "evidence_chunk_id": "c1",
             "clue_basis": "اسم عام لأجهزة التي تسهل إنجاز المهام"},
        ],
    }
    finalized = catalog._finalize_catalog(
        raw, key="k", processed_document_key="p", selected_chunk_ids=["c1"], usage=None,
    )
    assert finalized["fitb_bank"] == []
    assert sum(
        row.get("code") == "ambiguous_fitb_clue"
        for row in finalized["catalog_rejections"]
    ) == 2


def test_fitb_clue_normalization_preserves_display_and_folds_articles():
    first = "الاسم العام للأجهزة"
    second = "اسم عام لأجهزة"
    assert catalog.normalize_fitb_clue_key(first) == catalog.normalize_fitb_clue_key(second)
    assert first == "الاسم العام للأجهزة"


def test_catalog_fitb_prompt_requires_category_member_disambiguation():
    prompt = catalog._catalog_prompt(
        "source", "Arabic", ["c1"], domain_type="stem", subject="Physics",
    )
    assert "general category" in prompt
    assert "member or subtype" in prompt
    assert "الروافع" in prompt
    assert "الأسطح المائلة" in prompt


def test_prepared_recovery_pool_matches_repeated_selection_with_reuse_and_exclusions():
    from app.online.duplicate_pipeline import _candidate_pool

    tasks = [_equation_task(i, "shared", i) for i in ("b", "c", "a", "d")]
    data = {"tasks": tasks}
    for occupied in ("b", "c"):
        plans = [{"items": {"equation": [
            {"slot_id": "replace", "task_id": "a"},
            {"slot_id": "occupied", "task_id": occupied},
        ]}}]
        active = {"replace", "occupied"}
        excluded = {"d"}
        expected = []
        while True:
            item = catalog.catalog_exhaustion_replacement(
                data, plans, "replace", "equation", "mix",
                active_slot_ids=active, excluded_task_ids=excluded,
            )
            if item is None:
                break
            expected.append(item)
            excluded.add(item["task_id"])
        actual = _candidate_pool(data, plans, "replace", "equation", "mix", active, {"d"})
        assert expected
        assert actual == expected


def test_prepared_cloze_pool_preserves_unused_reused_and_original_tiers():
    from app.online.duplicate_pipeline import _candidate_pool

    ids = ("original", "used", "fresh", "alias")
    bank = [{"fitb_entry_id": i, "answer": i, "normalized_answer": i,
             "evidence_chunk_id": "c1", "clue_basis": f"clue for {i}"} for i in ids]
    bank[-1]["alias_of_fitb_entry_id"] = "fresh"
    data = {"fitb_bank": bank}
    plans = [{"items": {"fill_in_the_blank": [
        {"slot_id": "replace", "fitb_entry_id": "original"},
        {"slot_id": "occupied", "fitb_entry_id": "used"},
    ]}}]
    active = {"replace", "occupied"}
    expected = []
    seen = set()
    while True:
        item = catalog.catalog_exhaustion_replacement(
            data, plans, "replace", "fill_in_the_blank", "mix",
            active_slot_ids=active, excluded_task_ids=seen,
        )
        if item is None:
            break
        expected.append(item)
        seen.add(item["fitb_entry_id"])
    actual = _candidate_pool(data, plans, "replace", "fill_in_the_blank", "mix", active, set(), limit=10)
    assert [item["fitb_entry_id"] for item in actual] == ["fresh", "used", "original"]
    assert actual == expected
