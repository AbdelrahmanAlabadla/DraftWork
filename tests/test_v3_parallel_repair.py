import json
from copy import deepcopy
from threading import Barrier

import pytest
from time import perf_counter

from app.offline.v3.grouped_repair import groups
from app.offline.v3.json_batches import batches
from app.offline.v3.scheduling import TRACE, _POOL
from tests.test_v3_three_agents import graph
from app.offline.v3.titles import Title, SubsectionTitles


def test_parallel_batches_keep_mapping_and_independent_audits():
    gate = Barrier(3, timeout=5)
    trace = {"origin":perf_counter()}
    token = TRACE.set(trace)
    def dispatch(client, text, **kwargs):
        i = json.loads(text)["nodes"][0]["node_id"]
        client.last_usage = {"input_tokens":int(i)}
        gate.wait()
        return {"titles":[{"node_id":i,"title":"Topic " + i}]}
    class Stub:
        pass
    try:
        audit = []
        rows = [{"node_id":str(i)} for i in range(3)]
        result = batches(Stub(),rows,1,SubsectionTitles,Title,"titles","prompt","test",audit,dispatch=dispatch)
    finally:
        TRACE.reset(token)
    assert list(result) == ["0","1","2"]
    assert [q["usage"]["input_tokens"] for q in audit] == [0,1,2]
    assert trace["peak_in_flight_dispatches"] == 3
    assert len(trace["scheduling"]) == 3
    assert all(q["queue_seconds"] >= 0 for q in trace["scheduling"])
    assert _POOL._max_workers == 50


def test_grouped_targets_share_root_without_duplicating_owned_source():
    result, cache = graph()
    targets = ["source","right"]
    findings = {i:dict(reason="inspect") for i in targets}
    inputs = {i:dict(context=[]) for i in targets}
    [(rows, payload)] = list(groups(result,cache["owners"],targets,findings,inputs,"en"))
    assert [r["node_id"] for r in rows] == targets
    tree = payload["root_hierarchy"]
    assert tree["id"] == "parent" and tree["owned_content"] == []
    assert [[u["id"] for u in n["owned_content"]] for n in tree["children"]] == [["0"],["1","2"],["3"]]


@pytest.mark.parametrize("mode", ["immediate", "deferred", "packing_failure", "coverage_failure"])
def test_reciprocal_grouped_plans_are_already_satisfied(mode, monkeypatch):
    from app.offline.v3.chunker import _pack
    from app.offline.v3.three_agents import review_titles

    result, cache = graph()
    result["chunks"] = _pack(result["units"],cache["fences"],cache["owners"],cache["count"],cache["limit"])
    before, owners_before = deepcopy(result), cache["owners"][:]
    if mode.endswith("failure"):
        from app.offline.v3 import three_agents

        pack = three_agents.pack_repaired

        def bad_pack(*args):
            if mode == "packing_failure":
                raise RuntimeError("test pack failure")
            return pack(*args)[:-1]

        monkeypatch.setattr(three_agents, "pack_repaired", bad_pack)
    token = TRACE.set({"origin":perf_counter(),"stages":[]})
    def dispatch(_,text,**kwargs):
        payload=json.loads(text)
        role=kwargs["operation"]
        if role=="title_screen":
            return {"results":[dict(node_id=i,status="suspicious" if i in {"left","source"} else "accepted",
                                   reason="Review two sides" if i in {"left","source"} else None,
                                   related_node_ids=[]) for i in ("parent","left","source","right")]}
        if role=="verify_content":
            return {"results":[dict(node_id=n["node_id"],status="structural_repair",
                                   reason="Same lesson",new_title=None) for n in payload["nodes"]]}
        assert payload["root_hierarchy"]["id"]=="parent"
        return {"results":[dict(node_id=i,status="merge_next" if i=="left" else "merge_previous",
                               reason="Merge section",destination_id="source" if i=="left" else "left",
                               unit_ids=[],new_title=None,destination_title=None)
                           for i in ("left","source")]}
    try:
        audit=review_titles(result,"en",lambda _:object(),cache=cache,dispatch=dispatch,
                            hierarchy_aware=True,flexible=True,defer_packing=mode != "immediate")
    finally:
        TRACE.reset(token)
    if mode.endswith("failure"):
        assert result == before and cache["owners"] == owners_before
        assert audit["retrieval_transaction"]["status"] == "rolled_back"
        assert audit["structural_repairs"]["left"]["status"] == "rolled_back"
        assert "left" in audit["unresolved"]
        return
    if mode == "deferred":
        assert audit["retrieval_transaction"] == dict(status="committed", repacked=True)
    assert audit["structural_repairs"]["left"]["status"]=="applied"
    assert audit["structural_repairs"]["source"]["status"]=="already_satisfied"
    assert not audit["unresolved"]
    assert {i for c in result["chunks"] for i in c["unit_ids"]}=={"0","1","2","3"}


def test_guided_reading_instruction_is_explicitly_protected_by_repair_prompt():
    from app.offline.v3.grouped_repair import COORDINATED, groups

    result, cache = graph()
    saved_activity = (
        "قراءة هادفة قبل القراءة، توقّع كيف يمكن تطبيق المعلومات التي تعلمها "
        "عن الأمراض في حياتك اليومية. ثم سجل أفكارك. وراجع القائمة أثناء دراستك للوحدة."
    )
    result["units"][1]["text"] = saved_activity
    [(rows, payload)] = list(groups(result, cache["owners"], ["source"],
                                   {"source":{"reason":"Guided reading without a standalone topic"}},
                                   {"source":{"context":[]}}, "ar"))
    assert rows[0]["node_id"] == "source"
    source = next(n for n in payload["root_hierarchy"]["children"] if n["id"] == "source")
    assert saved_activity in [u["text"] for u in source["owned_content"]]
    assert "Lacking an independent educational topic does not mean lacking educational value" in COORDINATED
    assert "guided-reading instruction" in COORDINATED
    assert "if no suitable destination exists" in COORDINATED
    assert "If uncertain, retain" in COORDINATED

def test_title_generators_send_complete_contract_on_first_request(monkeypatch):
    from app.offline.v3 import titles

    result, _ = graph()
    for node in result["topics"]:
        node["title_source"] = "evaluation_label"

    roles = []

    def generate(client, rows, size, envelope, model, field, prompt, role, audit, *, check):
        assert envelope.model_json_schema()["$defs"]["Title"]["required"] == ["node_id", "title"]
        assert "exactly one result for every" in prompt
        assert "Returning only node IDs" in prompt
        example = prompt.split("requested IDs: ", 1)[1].split(". Use the actual", 1)[0]
        assert len(envelope.model_validate_json(example).titles) == 2
        roles.append(role)
        return {row["node_id"]: {"node_id": row["node_id"], "title": "Educational Topic"} for row in rows}

    monkeypatch.setattr(titles, "batches", generate)
    audit = titles.name_topics(result, "en", lambda role: object())
    assert roles == ["subsection_titles", "section_titles"]
    assert audit["generated"] == len(result["topics"])

def test_deferred_pack_validation_rejects_reordered_spans_and_fabricated_overlap():
    from app.offline.v3.scope_edits import pack_repaired, validate_repaired_pack

    result, cache = graph()
    chunks = pack_repaired(result["units"], cache["owners"], cache)
    validate_repaired_pack(result["units"], cache["owners"], chunks, cache)
    reordered = [chunks[1], chunks[0], *chunks[2:]]
    with pytest.raises(ValueError, match="repack_lost_or_duplicated_source"):
        validate_repaired_pack(result["units"], cache["owners"], reordered, cache)
    invalid_overlap = deepcopy(chunks)
    invalid_overlap[1]["retrieval_text"] = "Unrelated text " + chunks[1]["text"]
    with pytest.raises(ValueError, match="repack_invalid_overlap"):
        validate_repaired_pack(result["units"], cache["owners"], invalid_overlap, cache)
