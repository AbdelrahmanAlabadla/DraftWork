from types import SimpleNamespace

from app.offline.v3.chunker import chunk, invalid_heading


def paragraphs(*items):
    return [{"page": 5, "items": [
        {"type": "text", "value": item} if isinstance(item, str) else item
        for item in items
    ]}]

def heading(text, level):
    return {"type": "heading", "value": text, "lvl": level}

def words(text):
    return len(text.split())

def _paragraph_coverage(output):
    reconstructed = {p["id"]: "" for p in output["paragraphs"]}
    for unit in output["units"]:
        key = unit["paragraph_id"]
        if len(reconstructed[key]) != unit["paragraph_start"]:
            return False
        reconstructed[key] += unit["text"]
    return all(p["text"] == reconstructed[p["id"]] for p in output["paragraphs"])

def verify_coverage(result):
    spans = iter(span for physical in result["chunks"] for span in physical["source_spans"])
    for unit in result["units"]:
        cursor = 0
        while cursor < len(unit["text"]):
            span = next(spans, None)
            if (span is None or span["unit_id"] != unit["id"] or span["start"] != cursor
                    or not cursor < span["end"] <= len(unit["text"])):
                return False
            cursor = span["end"]
    return next(spans, None) is None


def test_parent_and_child_centroids_and_coverage():
    pages = paragraphs(heading("1. Regression Models", 1),
                       "regression weights. regression fitting. residual diagnostics.",
                       "regression variables. regression predictions.",
                       "clustering metrics. clustering assignments.",
                       "clustering evaluation. clustering convergence.")
    def embed(texts):
        vectors = {"clustering": [0, 1, 0], "residual": [0, 0, 1]}
        return [vectors.get(t.split()[0], [1, 0, 0]) for t in texts]
    result = chunk(pages, embed, words, parent_threshold=.5, child_threshold=.5, production_sizing=False)
    assert sum(t["depth"]==1 for t in result["topics"]) == 2
    assert any(d["reason"]=="centroid_transition" for d in result["child_decisions"])
    assert any(d["accumulated_units"] > 1 for d in result["child_decisions"])
    assert _paragraph_coverage(result)
    for node in result["topics"]:
        if node["parent_id"]:
            parent = next(t for t in result["topics"] if t["id"] == node["parent_id"])
            assert parent["start"] <= node["start"] < node["end"] <= parent["end"]


def test_protected_content_and_heading_rules():
    data = paragraphs(heading("1. Inflation Causes", 1),
                      "The factors include:", "1. Demand rises.", "2. Input costs rise.",
                      heading("Review Quiz", 1), "Which cause is described above?")
    result = chunk(data, lambda ts: [[1,0]]*len(ts), words, max_tokens=4)
    assert result["invalid_headings"][0]["category"] == "review_or_activity"
    assert invalid_heading("Why?") == "generic_or_supplementary"
    assert invalid_heading("Why Do Interest Rates Affect Inflation?") is None
    assert invalid_heading("Figure 1-4: Activity") == "caption"
    assert invalid_heading("\u0627\u0644\u062a\u0641\u0643\u064a\u0631 \u0627\u0644\u0646\u0627\u0642\u062f") == "instruction"
    assert any("factors include" in c["text"] and "Input costs" in c["text"] for c in result["chunks"])






def test_example_steps_protected_until_unrelated_heading():
    data = paragraphs(heading("1. Linear Models", 1),
                      "Regression models can be fit using matrices.",
                      heading("Example 1-1. Model fitting", 2),
                      "The following code trains the model.",
                      heading("Load the data", 1), "rows = load_data(source)",
                      heading("Train the model", 1), "model.fit(rows)",
                      heading("2. Model Assessment", 1),
                      "Assess predictions with held-out data.")
    vectors = lambda texts: [[1, 0]] * len(texts)
    result = chunk(data, vectors, words, max_tokens=5)
    assert [t["title"] for t in result["topics"] if t["title_source"] == "source_heading"] == [
        "Linear Models", "Model Assessment"]
    assert result["worked_examples"][0]["end"] == 8
    assert _paragraph_coverage(result)




def test_chapter_cues_override_inconsistent_parser_depth():
    import numpy as np
    from app.offline.v3.structure import resolve_levels, repair_scope
    texts = ["The Machine Learning Landscape", "Why Use Machine Learning?",
             "Types of Machine Learning Systems", "Supervised/Unsupervised Learning",
             "Supervised learning", "Unsupervised learning",
             "34 | Chapter 1: The Machine Learning Landscape"]
    levels = [1, 1, 2, 2, 1, 2, None]
    units = [dict(text=t, page=i+1) for i,t in enumerate(texts)]
    headings = [("reliable" if d else "none", d, t) for t,d in zip(texts,levels)]
    decisions = resolve_levels(units, headings, np.asarray([[1.,0.]]*len(texts)))
    nodes = [dict(id=str(i), start=i, end=i+1, depth=1, parent_id=None, title_source="source_heading")
             for i in range(6)]
    repair_scope(nodes, decisions, units, list(range(7)))
    assert [node["parent_id"] for node in nodes] == [None, "0", "0", "0", "3", "3"]


def test_chapter_wide_heading_does_not_inherit_inferred_parent():
    import numpy as np
    from app.offline.v3.structure import resolve_levels, repair_scope
    titles = ["The Machine Learning Landscape", "Why Use Machine Learning?",
              "Types of Machine Learning Systems", "Inferred paragraph topic",
              "Main Challenges of Machine Learning", "Chapter 1: The Machine Learning Landscape"]
    units = [dict(text=t, page=i+1) for i,t in enumerate(titles)]
    heads = [("none" if i in (3,5) else "reliable", [1,1,2,None,2,None][i], t)
             for i,t in enumerate(titles)]
    choices = resolve_levels(units, heads, np.asarray([[1.,0.]]*len(units)))
    nodes = [dict(id=str(i), start=i, end=i+1, depth=1 if i < 4 else 2,
                  parent_id="3" if i == 4 else None,
                  title_source="evaluation_label" if i == 3 else "source_heading")
             for i in range(5)]
    repair_scope(nodes, choices, units, list(range(7)))
    assert nodes[4]["parent_id"] == "0"
    assert nodes[1]["parent_id"] == nodes[2]["parent_id"] == nodes[4]["parent_id"]
    assert next(row for row in choices if row["index"] == 4)["reason"] == "chapter_subject_section"


def test_production_floors_coalesce_semantic_fragments_only():
    from app.offline.v3.sizing import merge_short

    decisions = [
        {"reason": "start"},
        {"reason": "centroid_transition"},
        {"reason": "source_heading"},
        {"reason": "centroid_transition"},
    ]
    cuts = merge_short([0, 1, 2, 3], decisions, ["one", "two", "heading", "body"], child=True)
    assert cuts == [0, 2]
    assert [d["reason"] for d in decisions] == [
        "start", "small_group_merged", "source_heading", "small_group_merged",
    ]


def test_overlap_does_not_duplicate_canonical_source_or_cross_topic():
    from app.offline.v3.sizing import add_overlap

    rows = [
        dict(id="a", topic_id="same", text="First point. Last point.", pages=[1]),
        dict(id="b", topic_id="same", text="Supporting detail.", pages=[2]),
        dict(id="c", topic_id="other", text="Different topic.", pages=[2]),
    ]
    add_overlap(rows, 800, words)
    assert rows[1]["overlap"]["from_chunk_id"] == "a"
    assert rows[1]["retrieval_text"] == "Last point. Supporting detail."
    assert rows[1]["text"] == "Supporting detail."
    assert "overlap" not in rows[2]


def test_json_feedback_retries_only_invalid_row():
    import json
    from app.offline.v3.json_batches import batches
    from app.offline.v3.titles import Title, SectionTitles
    calls = []
    def fake(client, payload, **kwargs):
        data = json.loads(payload)
        calls.append(data)
        if len(calls) == 1:
            return {"titles": [{"node_id": "a", "title": "Energy"}, {"node_id": "b"}]}
        return {"titles": [{"node_id": "b", "title": "Work"}]}
    outcome = batches(object(), [{"node_id": "a"}, {"node_id": "b"}], 4, SectionTitles,
                      Title, "titles", "Return JSON", "test", [], dispatch=fake)
    assert set(outcome) == {"a", "b"}
    assert [r["node_id"] for r in calls[1]["nodes"]] == ["b"]
    assert "title" in calls[1]["validation_feedback"][0]["error"]
    assert calls[1]["previous_responses"][0]["titles"][1] == {"node_id": "b"}


def test_caption_logo_and_table_remain_retrievable_without_cut():
    import numpy as np
    data = paragraphs(heading("1. Animals", 1), "Birds live outdoors.", "Many birds have feathers.",
                      "Crows logo", "Table 1-2: Observations",
                      {"type": "table", "value": "| Animal | Trait |\n| --- | --- |\n| Crow | Feather |"},
                      "Birds have wings.")
    vectors = lambda texts: [[0., 1.] if any(t in text for t in ("logo", "Table", "|")) else [1., 0.]
                             for text in texts]
    result = chunk(data, vectors, words, production_sizing=False)
    media = set(result["media_units"])
    assert len(media) == 3
    assert not any(result["parent_decisions"][i]["reason"] in {"source_heading", "centroid_transition"}
                   for i, p in enumerate(result["paragraphs"]) if p["id"] in media)
    assert _paragraph_coverage(result)
    assert any("Crows logo" in item["text"] for item in result["chunks"])


def test_structural_repair_reuses_vectors_and_keeps_source():
    import numpy as np
    from app.offline.v3.structural_repair import apply_structure
    units = [dict(id=x, paragraph_id=x, text=t, protected=False, page=1)
             for x,t in [("a", "Work and force."), ("b", "Force transfers energy."),
                         ("c", "Publisher imprint.")]]
    nodes = [dict(id=x, title=x, title_source="source_heading", parent_id=None, depth=1, start=i, end=i+1)
             for i,x in enumerate(("a","b","c"))]
    result = dict(units=units, topics=nodes)
    cache = dict(owners=["a","b","c"], fences=[False]*3, vectors=np.array([[1.,0.]]*3),
                 count=words, limit=2, threshold=.63)
    report = apply_structure(result, cache, nodes[1], "merge_previous")
    assert report["status"] == "applied"
    assert result["topics"][0]["end"] == 2
    assert len([c for c in result["chunks"] if c["topic_id"]=="a"]) >= 2
    assert verify_coverage(result)
    report = apply_structure(result, cache, nodes[-1], "exclude_noneducational")
    assert report["status"] == "applied"
    assert result["units"][-1]["text"] == "Publisher imprint."
    assert all("Publisher" not in c["text"] for c in result["chunks"])


def test_parent_repair_can_create_distinct_child_and_transfer_existing_children():
    import numpy as np
    from app.offline.v3.structural_repair import apply_structure
    units = [dict(id=str(i), paragraph_id=str(i), text=t, protected=False, page=1)
             for i,t in enumerate(["Mechanics force.", "Energy and work. "*40, "Examples of power."])]
    def node(identifier, parent, depth, start, end):
        return dict(id=identifier, title=identifier, title_source="source_heading",
                    parent_id=parent, depth=depth, start=start, end=end)
    parent = node("mechanics", None, 1, 0, 1)
    last = node("force", "mechanics", 2, 0, 1)
    broken = node("broken", None, 1, 1, 3)
    existing = node("power", "broken", 2, 2, 3)
    result = dict(units=units, topics=[parent,last,broken,existing])
    cache = dict(owners=["force","broken","power"], fences=[False]*3,
                 vectors=np.asarray([[1.,0.],[.60,.80],[.60,.80]]), count=words, limit=800, threshold=.63)
    report = apply_structure(result, cache, broken, "merge_previous")
    assert report["status"] == "applied"
    assert report["new_child"] == "broken-recovered"
    assert existing["parent_id"] == "mechanics"
    assert last["end"] == 1 and parent["end"] == 3


def test_structural_repair_does_not_cross_unrelated_siblings():
    import numpy as np
    from app.offline.v3.structural_repair import apply_structure
    units = [dict(id=str(i), paragraph_id=str(i), text=t, protected=False, page=1)
             for i,t in enumerate(["Banking and interest.", "Insects and taxonomy."])]
    nodes = [dict(id=str(i), title=str(i), title_source="source_heading",
                  parent_id="parent", depth=2, start=i, end=i+1) for i in range(2)]
    result = dict(units=units, topics=nodes)
    cache = dict(owners=["0","1"], fences=[False]*2,
                 vectors=np.asarray([[1.,0.],[0.,1.]]), count=words, limit=800, threshold=.63)
    report = apply_structure(result, cache, nodes[1], "merge_previous")
    assert report["status"] == "unresolved"
    assert cache["owners"] == ["0","1"]


def test_feedback_recovers_partial_rows_from_provider_diagnostics():
    import json
    from types import SimpleNamespace
    from app.offline.v3.json_batches import batches
    from app.offline.v3.titles import Title, SectionTitles
    client = SimpleNamespace(last_structured_attempt_details=[])
    audit = []
    def dispatch(client, payload, **kwargs):
        rows = json.loads(payload)["nodes"]
        if len(rows) == 2:
            client.last_structured_attempt_details = [
                dict(provider_request_id="real", raw_response_excerpt=
                     '{"titles":[{"node_id":"a","title":"Energy"},{"node_id":"b"}]}'),
                dict(provider_request_id=None, error="provider request budget exhausted for __request__"),
            ]
            raise ValueError("structured output rejected")
        assert rows == [{"node_id":"b"}]
        client.last_structured_attempt_details = []
        return {"titles":[{"node_id":"b","title":"Work"}]}
    result = batches(client, [{"node_id":"a"},{"node_id":"b"}], 4, SectionTitles, Title,
                     "titles", "Return JSON", "test", audit, dispatch=dispatch)
    assert set(result) == {"a","b"}
    assert len(audit[0]["provider_attempts"]) == 1


def test_redesigned_review_replaces_by_id_without_another_agent():
    import json
    from app.offline.v3.redesign import review_titles
    node = dict(id="energy", title="Topic 2", title_source="source_heading",
                start=0, end=1, depth=2, parent_id=None)
    result = dict(topics=[node], units=[dict(text="Energy is the capacity to do work.", role="content")])
    roles = []
    def dispatch(client, payload, **kwargs):
        rows = json.loads(payload)["nodes"]
        roles.append(kwargs["operation"])
        if kwargs["operation"] == "validate":
            assert rows == [{"node_id":"energy","title":"Topic 2"}]
            return {"results":[dict(node_id="energy",status="suspicious",reason="Placeholder.")]}
        assert "content" not in rows[0] and "sentences" in rows[0]
        return {"results":[dict(node_id="energy",status="replace_title",
                                reason="The passage defines energy.",new_title="Energy")]}
    audit = review_titles(result,"en",lambda _:object(),dispatch=dispatch)
    assert roles == ["validate","verify"]
    assert node["title"] == "Energy"
    assert audit["replacements"]["energy"]["before"] == "Topic 2"


def test_redesigned_review_routes_structural_confirmation_and_rejects_stale_content():
    import json
    import numpy as np
    from app.offline.v3.redesign import review_titles, apply_decision, _snapshot
    def n(i,t,lo,hi):
        return dict(id=i,title=t,start=lo,end=hi,depth=1,parent_id=None,title_source="source_heading")
    a,b=n("a","Work",0,1),n("b","Copyright Information",1,2)
    units = [dict(id=str(i), paragraph_id=str(i), text=text, page=1, protected=False, role="content")
             for i,text in enumerate(("Work transfers energy.", "A force transfers energy through work."))]
    result=dict(units=units,topics=[a,b])
    cache=dict(owners=["a","b"],fences=[False]*2,vectors=np.asarray([[1.,0.]]*2),
               count=words,limit=800,threshold=.63)
    def dispatch(client,payload,**kwargs):
        role=kwargs["operation"]
        rows=json.loads(payload)["nodes"]
        if role=="validate":
            return {"results":[dict(node_id="a",status="accepted",reason=None),
                               dict(node_id="b",status="suspicious",reason="Misleading label.")]}
        if role=="verify":
            return {"results":[dict(node_id="b",status="needs_more_context",reason="Need preceding source.",
                                    new_title=None,context_request="structural_context")]}
        if role=="verify_expanded":
            assert rows[0]["preceding"]["title"] == "Work"
        return {"results":[dict(node_id="b",status="incorrect_chunk_boundary",
                                reason="This continues the preceding explanation.",new_title=None,
                                    attachment="backward",destination_id="a")]}
    audit=review_titles(result,"en",lambda _:object(),cache=cache,dispatch=dispatch)
    assert audit["context_requests"]==["b"]
    assert audit["structural_repairs"]["b"]["status"]=="applied"
    assert [t["id"] for t in result["topics"]]==["a"]
    stamp=_snapshot(result,a)
    units[0]["text"]+=" Additional source."
    assert apply_decision(result,cache,a,dict(node_id="a",status="accepted"),stamp,"en",
                          structural=True)["reason"]=="stale_or_unrequested_node"


def test_replacement_cannot_turn_caption_into_educational_heading():
    from app.offline.v3.redesign import apply_decision, _snapshot
    node = dict(id="caption", title="Training set", parent_id=None, start=0, end=1)
    graph = dict(topics=[node], units=[dict(text="The source is a figure caption.")])
    outcome = apply_decision(graph, None, node, dict(node_id="caption", status="replace_title",
        new_title="Figure 1-5: Labeled examples", reason="Figure caption"), _snapshot(graph,node),
        "en", structural=True)
    assert outcome["reason"]=="invalid_replacement_title"
    assert node["title"]=="Training set"


def test_targeted_context_modes_keep_evidence_distinct():
    from app.offline.v3.redesign import _expanded_row, unsuitable_replacement
    node=dict(id="a", title="Position of Line", depth=2, parent_id=None, start=0, end=1)
    heading=dict(text="Position of Line", role="content", parser_heading=True)
    body=[dict(text=f"Sentence {i} explains the vertical intercept.",role="content") for i in range(8)]
    following=dict(id="b",title="Intercepts",depth=2,parent_id=None,start=1,end=9)
    graph=dict(topics=[node,following],units=[heading,*body])
    row=_expanded_row(graph,node,dict(context_request="following_content"),"en")
    assert row["following"]["node_id"]=="b" and len(row["following"]["sentences"])==6
    row=_expanded_row(graph,following,dict(context_request="title_evidence"),"en")
    assert len(row["sentences"])==6 and "content" not in row and "following" not in row
    assert unsuitable_replacement("FIGURE A1.12 Graphing a Relationship")=="caption"
    assert unsuitable_replacement("Linear Regression") is None


def test_six_sentence_retry_requires_explicit_title_request():
    import json
    from app.offline.v3.redesign import review_titles, unsuitable_replacement
    units=[dict(text=f"Example sentence {i} explains a mathematical intercept.",role="content")
           for i in range(16)]
    topics=[dict(id="a",title="Position",title_source="source_heading",depth=2,
                 parent_id=None,start=0,end=8),
            dict(id="b",title="Figure 1",title_source="source_heading",depth=2,
                 parent_id=None,start=8,end=16)]
    seen=[]
    def dispatch(client,payload,**kwargs):
        rows=json.loads(payload)["nodes"]
        role=kwargs["operation"]
        seen.append((role,rows))
        if role=="validate":
            return {"results":[dict(node_id=r["node_id"],status="suspicious",reason="Check scope.") for r in rows]}
        if role=="verify":
            return {"results":[dict(node_id="a",status="needs_more_context",reason="Need more text.",
                                    context_request="title_evidence",new_title=None),
                               dict(node_id="b",status="supplementary_content",reason="Figure.",
                                    context_request=None,new_title=None)]}
        return {"results":[dict(node_id="a",status="replace_title",reason="Explains intercepts.",
                                new_title="Mathematical Intercepts",context_request=None)]}
    audit=review_titles(dict(units=units,topics=topics),"en",lambda _:object(),dispatch=dispatch,structural=False)
    assert audit["context_request_types"]=={"a":"title_evidence"}
    assert len(seen[-1][1][0]["sentences"])==6 and len(seen[-1][1])==1
    assert "content" not in seen[-1][1][0]
    assert topics[0]["title"]=="Mathematical Intercepts"
    assert unsuitable_title_for_test()


def unsuitable_title_for_test():
    from app.offline.v3.redesign import unsuitable_replacement
    return unsuitable_replacement("\u062a\u0639\u0644\u064a\u0645\u0627\u062a \u0627\u0644\u0646\u0634\u0627\u0637: \u0623\u0643\u0645\u0644 \u0627\u0644\u0645\u062e\u0637\u0637") == "exercise_directive"


def test_forward_and_parent_attachment_preserve_spans():
    from app.offline.v3.structural_repair import apply_structure
    for action, parent_id, dest, lo, hi in (
        ("attach_forward", None, "following", 1, 2),
        ("attach_parent", "following", "following", 0, 2),
    ):
        source=dict(id="label",depth=2,parent_id=parent_id,start=0,end=1,title="Feature")
        target=dict(id=dest,depth=1 if parent_id else 2,parent_id=None,start=lo,end=hi,title="Lesson")
        units=[dict(id=str(i),paragraph_id=str(i),text=t,protected=False,page=1)
               for i,t in enumerate(("Feature heading","Educational explanation."))]
        graph=dict(units=units,topics=[source,target])
        cache=dict(owners=["label",dest],fences=[False,False],count=words,limit=800)
        assert apply_structure(graph,cache,source,action,destination_id="wrong")["status"]=="unresolved"
        assert apply_structure(graph,cache,source,action,destination_id=dest)["status"]=="applied"
        assert graph["topics"]==[target] and target["start"]==0 and verify_coverage(graph)


def test_structural_screen_deduplicates_title_and_media_flags():
    import json
    from app.offline.v3.redesign import review_titles
    graph=dict(topics=[dict(id="a",title="Training set",title_source="source_heading",
                           depth=2,parent_id=None,start=0,end=1)],
               units=[dict(text="Training set",role="content",parser_heading=True)])
    for status in ("accepted","suspicious"):
        calls=[]
        def dispatch(client,payload,**kwargs):
            rows=json.loads(payload)["nodes"]; calls.append(rows)
            if kwargs["operation"]=="validate":
                return {"results":[dict(node_id="a",status=status,
                                        reason=None if status=="accepted" else "Check title.")]}
            return {"results":[dict(node_id="a",status="accepted",reason=None,new_title=None)]}
        audit=review_titles(graph,"en",lambda _:object(),dispatch=dispatch)
        assert "a" in audit["structural_screen"]
        assert len(calls)==2 and len(calls[1])==1


def test_structural_context_request_for_detached_heading_uses_following_owner():
    from app.offline.v3.redesign import _expanded_row

    heading = dict(text="Position of Line", role="content", parser_heading=True)
    explanation = dict(text="The slope determines the direction of the line.", role="content")
    detached = dict(id="position", title="Position of Line", start=0, end=1,
                    depth=2, parent_id=None)
    following = dict(id="slope", title="Slope", start=1, end=2, depth=2, parent_id=None)
    result = dict(units=[heading, explanation], topics=[detached, following])

    row = _expanded_row(result, detached, dict(context_request="structural_context"), "en")

    assert row["provided_context"] == "following_content"
    assert row["following"] == dict(node_id="slope", title="Slope",
                                    sentences=[explanation["text"]])
    assert "sentences" not in row


def test_valid_arabic_heading_with_explanation_does_not_trigger_structural_screen():
    from app.offline.v3.chunker import invalid_heading
    from app.offline.v3.redesign import structural_risks

    title = "\u0627\u0644\u062a\u0641\u0627\u0636\u0644"
    body = "\u062a\u0635\u0641 \u0627\u0644\u0645\u0634\u062a\u0642\u0629 \u0645\u0639\u062f\u0644 \u0627\u0644\u062a\u063a\u064a\u0631 \u0641\u064a \u0627\u0644\u062f\u0627\u0644\u0629."
    node = dict(id="differentiation", title=title, title_source="source_heading", parent_id=None, start=0, end=2)
    units = [dict(text=title, role="content", parser_heading=True),
             dict(text=body, role="content", parser_heading=False)]

    assert invalid_heading(title) is None
    assert structural_risks(dict(units=units, topics=[node]), node) == []


def test_forward_action_cannot_contradict_its_educational_finding():
    from app.offline.v3.redesign import _snapshot, apply_decision

    unit = dict(id="heading", text="Decrease in Demand and Supply")
    node = dict(id="heading", start=0, end=1, parent_id=None, title=unit["text"])
    result = dict(units=[unit], topics=[node])
    decision = dict(node_id="heading", status="incorrect_chunk_boundary",
                    attachment="forward", destination_id="next",
                    reason="The following content is a different section.")
    outcome = apply_decision(result, {}, node, decision, _snapshot(result, node), "en",
                             structural=True, authorized={"forward": "next"})

    assert outcome["reason"] == "forward_relationship_contradicts_verdict"
    assert result["topics"] == [node]


def test_contextual_heading_roles_use_exercise_and_navigation_evidence():
    from app.offline.v3.chunker import contextual_heading_role

    cover = dict(page=66, text="Unit Three", role="content", parser_heading=True)
    table = dict(page=66, text="| Lesson | Theme | Subject |", role="table")
    instruction = dict(page=53, text="Think and apply:", role="content", parser_heading=True)
    question = dict(page=53, text="How does this apply:", role="content", parser_heading=True)
    list_body = dict(page=53, text="1. What changes?\n2. What stays the same?", role="content")

    assert contextual_heading_role([cover, table], 0) == "unit_navigation_table"
    assert contextual_heading_role([instruction, question, list_body], 0) == "exercise_question_list"
    assert contextual_heading_role([instruction, question, list_body], 1) == "exercise_question_list"
    assert contextual_heading_role([cover, dict(table, page=67)], 0) is None
    assert contextual_heading_role([cover, dict(table, text="| Variable | Unit |")], 0) is None
