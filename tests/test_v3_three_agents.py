"""Regression tests for the isolated three-agent controller."""
import json

import pytest

from app.offline.v3.three_agent_edits import execute
from app.offline.v3.three_agents import Finding, review_titles


def graph():
    texts = ["Example with an explanation.", "Feature label", "Exercise evidence.",
             "Another lesson with explanatory text."]
    units = [dict(id=str(i), paragraph_id=str(i), page=1, text=text, protected=False,
                  parser_heading=i==1, role="content") for i,text in enumerate(texts)]
    topics = [
        dict(id="parent", title="Overview", start=0, end=4, depth=1, parent_id=None),
        dict(id="left", title="Example", start=0, end=1, depth=2, parent_id="parent"),
        dict(id="source", title="Feature", start=1, end=3, depth=2, parent_id="parent"),
        dict(id="right", title="Another lesson", start=3, end=4, depth=2, parent_id="parent"),
    ]
    return dict(units=units, topics=topics), dict(owners=["left","source","source","right"],
                                                count=lambda s:len(s.split()), limit=800, fences=[False]*4)


def test_three_agents_route_only_suspicious_and_never_revalidate():
    result, cache = graph()
    calls = []

    def dispatch(_, payload, **kwargs):
        role = kwargs["operation"]
        rows = json.loads(payload)["nodes"]
        calls.append(role)
        if role == "title_screen":
            assert all(set(row)=={"node_id","title","level"} for row in rows)
            return dict(results=[dict(node_id=r["node_id"],
                                      status="suspicious" if r["node_id"] in {"source","parent"} else "accepted",
                                      reason="Unclear" if r["node_id"] in {"source","parent"} else None) for r in rows])
        if role == "verify_content":
            by_id = {r["node_id"]:r for r in rows}
            assert by_id["parent"]["child_titles"]==["Example","Feature","Another lesson"]
            assert "samples" not in by_id["parent"] and "sentences" not in by_id["parent"]
            assert by_id["source"]["sentences"]==["Exercise evidence."]
            return dict(results=[dict(node_id="parent", status="rename", reason="Aggregates the lessons",
                                      new_title="Selected Lessons"),
                                 dict(node_id="source", status="structural_repair", reason="Supporting exercise",
                                      new_title=None)])
        assert role == "structural_repair"
        assert [r["unit_id"] for r in rows[0]["node"]["content"]]==["1","2"]
        return dict(results=[dict(node_id="source", status="attach_to_parent", reason="Supporting exercise",
                                  destination_id="parent", unit_ids=[], new_title=None, destination_title=None)])

    audit = review_titles(result, "en", lambda _:object(), cache=cache, dispatch=dispatch)
    assert calls==["title_screen","verify_content","structural_repair"]
    assert audit["structural_repairs"]["source"]["status"]=="applied"
    assert result["topics"][0]["title"]=="Selected Lessons"
    assert cache["owners"]==["left","parent","parent","right"]


def test_detached_heading_routes_to_repair_without_six_sentence_retry():
    result, cache = graph()
    result["units"][2]["parser_heading"] = True
    calls = []

    def dispatch(_, payload, **kwargs):
        role = kwargs["operation"]
        calls.append(role)
        rows = json.loads(payload)["nodes"]
        if role=="title_screen":
            return dict(results=[dict(node_id=r["node_id"], status="suspicious" if r["node_id"]=="source" else
                                      "accepted", reason="Maybe detached" if r["node_id"]=="source" else None) for r in rows])
        if role=="verify_content":
            assert rows[0]["sentences"]==[]
            return dict(results=[dict(node_id="source", status="insufficient_context",
                                      reason="No explanation", new_title=None)])
        assert role=="structural_repair" and rows[0]["following"]["node_id"]=="right"
        return dict(results=[dict(node_id="source", status="merge_next", reason="Introduces next lesson",
                                  destination_id="right", unit_ids=[], new_title=None, destination_title=None)])

    audit = review_titles(result, "en", lambda _:object(), cache=cache, dispatch=dispatch)
    assert calls==["title_screen","verify_content","structural_repair"]
    assert audit["context_requests"]==[]
    assert audit["structural_repairs"]["source"]["status"]=="applied"


@pytest.mark.parametrize("protected", [False, True])
def test_partial_edge_reattachment_or_atomic_boundary_refusal(protected):
    result, cache = graph()
    cache["fences"][2] = protected
    plan = dict(status="split_and_reattach", destination_id="left", unit_ids=["1"], reason="Supports previous")
    outcome = execute(result, cache, result["topics"][2], plan, {"previous":"left"})
    if protected:
        assert outcome["reason"]=="split_cuts_protected_source_unit"
        assert cache["owners"]==["left","source","source","right"]
    else:
        assert outcome["status"]=="applied"
        assert cache["owners"]==["left","left","source","right"]
        assert result["topics"][2]["start"]==2


def test_first_pass_structural_finding_needs_no_destination():
    assert Finding(node_id="x", status="structural_repair", reason="Mixed topics", new_title=None).status=="structural_repair"


def test_content_retry_replaces_three_sentence_sample_with_six():
    result, cache = graph()
    result["units"][2]["text"] = " ".join(
        f"Sentence {i} explains a concept." for i in range(1, 8)
    )
    sample_lengths = []

    def dispatch(_, payload, **kwargs):
        rows = json.loads(payload)["nodes"]
        role = kwargs["operation"]
        if role == "title_screen":
            return dict(results=[
                dict(node_id=r["node_id"], status="suspicious" if r["node_id"]=="source" else "accepted",
                     reason="Vague" if r["node_id"]=="source" else None) for r in rows
            ])
        sample_lengths.append(len(rows[0]["sentences"]))
        if role == "verify_content":
            return dict(results=[dict(node_id="source", status="insufficient_context",
                                      reason="Need the explanation", new_title=None)])
        assert role == "verify_content_expanded" and "prior_finding" in rows[0]
        return dict(results=[dict(node_id="source", status="accepted", reason=None, new_title=None)])

    audit = review_titles(result, "en", lambda _:object(), cache=cache, dispatch=dispatch)
    assert sample_lengths==[3,6]
    assert audit["context_requests"]==["source"]
    assert audit["unresolved"]=={}


def test_exclusion_requires_noninstructional_attestation_and_preserves_atomic_units():
    from pydantic import ValidationError
    from app.offline.v3.three_agents import Plan

    fields = dict(node_id="source", status="exclude", reason="Publication metadata",
                  destination_id=None, unit_ids=[], new_title=None, destination_title=None)
    with pytest.raises(ValidationError, match="exclusion_kind"):
        Plan(**fields)
    confirmed = Plan(**fields, exclusion_kind="publication_notice").model_dump()
    result, cache = graph()
    result["units"][2]["protected"] = True
    outcome = execute(result, cache, result["topics"][2], confirmed, {})
    assert outcome["reason"]=="exclusion_would_remove_atomic_source_from_retrieval"
    assert "excluded_units" not in result


def test_hierarchy_review_threads_related_titles_through_the_existing_agents():
    result, cache = graph()
    calls = []

    def dispatch(_, payload, **kwargs):
        role = kwargs["operation"]
        calls.append(role)
        rows = json.loads(payload)["nodes"]
        if role == "title_screen":
            row = next(r for r in rows if r["node_id"] == "source")
            assert row["parent_id"] == "parent"
            assert {"parent", "left", "right"} <= {n["id"] for n in row["context"]}
            assert "content" not in row and all("text" not in n for n in row["context"])
            return dict(results=[
                dict(node_id=r["node_id"], status="suspicious" if r is row else "accepted",
                     reason="Possible overlap" if r is row else None,
                     related_node_ids=["right"] if r is row else [])
                for r in rows
            ])
        if role.startswith("verify_content"):
            assert rows[0]["related_titles"][0]["id"] == "right"
            if role == "verify_content":
                assert "related_samples" not in rows[0]
                return dict(results=[dict(node_id="source", status="insufficient_context",
                                          reason="Need evidence from the other topic", new_title=None)])
            assert rows[0]["related_samples"][0]["sentences"] == ["Another lesson with explanatory text."]
            return dict(results=[dict(node_id="source", status="structural_repair",
                                      reason="Check overlap", new_title=None)])
        assert role == "structural_repair"
        assert rows[0]["following"]["node_id"] == "right"
        return dict(results=[dict(node_id="source", status="retain", reason="Independent topics",
                                  destination_id=None, unit_ids=[], new_title=None, destination_title=None)])

    audit = review_titles(result, "en", lambda _:object(), cache=cache, dispatch=dispatch,
                          hierarchy_aware=True)
    assert calls == ["title_screen", "verify_content", "verify_content_expanded", "structural_repair"]
    assert audit["structural_repairs"]["source"]["status"] == "retained"


def test_identical_planned_scope_never_becomes_a_visible_subsection():
    from app.offline.v3.scope_edits import materialize_scopes
    from app.offline.v3.chunker import _pack

    result, cache = graph()
    parent = result["topics"][0]
    alias = dict(parent, id="alias", parent_id="parent", depth=2)
    nested_alias = dict(alias, id="nested", parent_id="alias", depth=3)
    topics, owners = materialize_scopes([parent, alias, nested_alias], ["nested"]*4)
    assert [n["id"] for n in topics] == ["parent"]
    chunks = _pack(result["units"], cache["fences"], owners, cache["count"], cache["limit"])
    assert chunks[0]["topic_id"] == "parent"
    assert set(chunks[0]["unit_ids"]) == {"0", "1", "2", "3"}
    meaningful = dict(result["topics"][1], parent_id="alias")
    topics, owners = materialize_scopes([parent, alias, meaningful], ["left","alias","alias","alias"])
    assert topics[1]["parent_id"] == "parent" and owners == ["left","parent","parent","parent"]


def test_reparent_preserves_descendants_and_direct_retrieval():
    from app.offline.v3.scope_edits import execute_flexible
    from app.offline.v3.chunker import _pack

    result, cache = graph()
    result["topics"].append(dict(id="detail", title="Detail", start=2, end=3, depth=3, parent_id="source"))
    cache["owners"][2] = "detail"
    result["chunks"] = _pack(result["units"], cache["fences"], cache["owners"], cache["count"], cache["limit"])
    chunks = result["chunks"]
    node = result["topics"][2]
    plan = dict(status="reparent", destination_id="right", unit_ids=[], reason="Move intact")
    assert execute_flexible(result, cache, node, dict(plan, destination_id="detail"))["reason"] == "hierarchy_cycle_or_missing_parent"
    assert execute_flexible(result, cache, node, plan)["status"] == "applied"
    by_id = {n["id"]:n for n in result["topics"]}
    assert by_id["source"]["parent_id"] == "right"
    assert by_id["detail"]["parent_id"] == "source" and by_id["detail"]["depth"] == 4
    assert by_id["source"]["title"] == "Feature"
    assert result["chunks"] is chunks
    assert execute_flexible(result, cache, by_id["source"], dict(plan, destination_id=None))["status"] == "applied"
    by_id = {n["id"]:n for n in result["topics"]}
    assert by_id["source"]["parent_id"] is None and by_id["detail"]["depth"] == 2
    assert by_id["parent"]["source_ranges"] == [[0,1],[3,4]]
    assert result["chunks"] is chunks


def test_cross_branch_attachment_and_recap_retention_plan():
    from app.offline.v3.scope_edits import execute_flexible
    from app.offline.v3.three_agents import FlexiblePlan, FLEXIBLE_REPAIR_PROMPT

    result, cache = graph()
    result["chunks"] = []
    plan = dict(node_id="source", status="merge_next", reason="Related lesson", destination_id="left",
                unit_ids=[], new_title=None, destination_title=None)
    assert execute_flexible(result, cache, result["topics"][2], plan)["status"] == "applied"
    assert cache["owners"] == ["left","left","left","right"]
    recap = FlexiblePlan(**dict(plan, status="retain", destination_id=None,
                                new_title="Machine Learning Chapter Summary"))
    assert recap.new_title == "Machine Learning Chapter Summary"
    assert "Never place a chapter-wide recap under a narrow topic" in FLEXIBLE_REPAIR_PROMPT


def test_source_edges_and_internal_heading_show_multiple_topics():
    from app.offline.v3.three_agents import _edge_sentences, _scope_evidence

    result, _ = graph()
    node = result["topics"][0]
    result["units"][0]["text"] = "Recap one. Recap two. Recap three."
    result["units"][1]["text"] = "Testing and Validating"
    result["units"][2]["text"] = "Testing one. Testing two. Testing three."
    result["units"][3]["text"] = "Testing four."
    evidence = _scope_evidence(result, node, expanded=True)
    assert evidence["sentences"] == ["Recap one.", "Recap two.", "Testing three.", "Testing four."]
    assert evidence["internal_headings"] == ["Testing and Validating"]
    assert evidence["additional_sentences"] == ["Recap three.", "Testing one."]
    assert _edge_sentences(result["units"][:1]) == ["Recap one.", "Recap two.", "Recap three."]


def test_matching_edges_do_not_establish_same_content():
    from app.offline.v3.duplicate_review import exact_match
    from app.offline.v3.three_agents import _edge_sentences

    first = [dict(id=str(i), text=f"Sentence {i}.", role="content") for i in range(7)]
    second = [*first[:3], dict(id="different", text="A distinct topic.", role="content"), *first[4:]]
    assert _edge_sentences(first) == _edge_sentences(second)
    assert not exact_match(first, second, _edge_sentences)


@pytest.mark.parametrize("decision", ["same_material", "different_material"])
def test_agent_compares_matching_titles_with_different_source_spans(decision):
    from app.offline.v3.duplicate_review import compare_duplicates
    from app.offline.v3.three_agents import _edge_sentences

    result, cache = graph()
    parent,child = result["topics"][0],result["topics"][2]
    child["title"] = " OVERVIEW "
    result["chunks"] = []
    audit = []
    def call(rows, role, *args):
        assert role == "verify_duplicate" and len(rows) == 1
        assert len(rows[0]["parent_content"]) == 4
        assert len(rows[0]["child_content"]) == 2
        different = decision == "different_material"
        return {"source":dict(status=decision, reason="Compared complete material",
                              parent_title="General Overview" if different else None,
                              child_title="Practice Exercise" if different else None)}
    compare_duplicates(result,cache,"en",_edge_sentences,call,
                       lambda node,title,reason:node.update(title=title),audit,set())
    assert audit[0]["method"] == "agent"
    if decision == "same_material":
        assert audit[0]["status"] == "applied"
        assert cache["owners"] == ["left","parent","parent","right"]
        assert {u for c in result["chunks"] for u in c["unit_ids"]} == {"0","1","2","3"}
    else:
        assert audit[0]["status"] == "retitled"
        assert (parent["title"],child["title"]) == ("General Overview","Practice Exercise")


def test_post_exclusion_exact_duplicate_collapses_without_agent():
    from app.offline.v3.duplicate_review import compare_duplicates
    from app.offline.v3.three_agents import _edge_sentences
    from app.offline.v3.scope_edits import execute_flexible

    result, cache = graph()
    parent, child = result["topics"][0], result["topics"][2]
    child["title"] = " OVERVIEW "
    result["chunks"] = []
    for i in ("left","right"):
        n = next(t for t in result["topics"] if t["id"] == i)
        assert execute_flexible(result,cache,n,dict(status="exclude",destination_id=None,
            unit_ids=[],reason="Running header"))["status"] == "applied"
    def call(rows, *args):
        assert not rows
        return {}
    audit = []
    compare_duplicates(result,cache,"en",_edge_sentences,call,
                       lambda *args:pytest.fail("No rename needed"),audit,set())
    assert audit[0]["status"] == "applied" and audit[0]["method"] == "exact"
    assert [n["id"] for n in result["topics"]] == ["parent"]
    assert cache["owners"] == [None,"parent","parent",None]
    assert {u for c in result["chunks"] for u in c["unit_ids"]} == {"1","2"}


def test_edge_sampling_mode_keeps_an_informative_title_when_agent_accepts():
    result, cache = graph()
    result["topics"][2]["title"] = "Out-of-Core Training, Learning Rate, and Monitoring"
    calls = []
    def dispatch(_, payload, **kwargs):
        rows = json.loads(payload)["nodes"]
        role = kwargs["operation"]
        calls.append(role)
        if role == "title_screen":
            return dict(results=[dict(node_id=r["node_id"],
                status="suspicious" if r["node_id"] == "source" else "accepted",
                reason="Check specificity" if r["node_id"] == "source" else None,
                related_node_ids=[]) for r in rows])
        assert role == "verify_content"
        assert "preserve its important educational concepts and specificity" in kwargs["system_prompt"]
        assert "multiple independent educational topics" in kwargs["system_prompt"]
        assert rows[0]["title"].endswith("Learning Rate, and Monitoring")
        return dict(results=[dict(node_id="source", status="accepted", reason=None, new_title=None)])
    audit = review_titles(result,"en",lambda _:object(),cache=cache,dispatch=dispatch,
                          hierarchy_aware=True,flexible=True,duplicate_sampling=True)
    assert calls == ["title_screen","verify_content"]
    assert audit["replacements"] == {}
