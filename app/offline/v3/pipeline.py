"""Production boundary for the versioned V3 offline engine."""
import re
import uuid
from time import perf_counter

from app import config
from app.offline import openrouter_embeddings
from app.offline.title_generator import generate_family_batch_titles, make_title_client
from app.llm.deepseek import DeepSeekClient

from .chunker import chunk
from .scheduling import TRACE, timed
from .titles import name_topics
from .three_agents import review_titles
from .scope_edits import validate_repaired_pack


def build_structure(pages, document_id, *, document_language, checkpoint):
    trace = {"origin": perf_counter()}
    token = TRACE.set(trace)
    try:
        result = _build_structure(pages, document_id, document_language=document_language,
                                  checkpoint=checkpoint)
        return {**result, "v3_timing": trace}
    finally:
        TRACE.reset(token)


def _build_structure(pages, document_id, *, document_language, checkpoint):
    with timed("tokenizer_initialization"):
        tokenizer = openrouter_embeddings._tokenizer()
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    def embed(texts):
        checkpoint()
        with timed("embedding_requests"):
            return openrouter_embeddings.embed(texts, batch_size=config.EMBEDDING_BATCH_SIZE)

    def factory(_):
        checkpoint()
        return DeepSeekClient(model="deepseek-flash")

    cache = {}
    graph = chunk(pages, embed, count, arabic_support=True, distinct_scopes=True,
                  parent_threshold=0.58, child_threshold=0.63, weighting="equal",
                  max_tokens=800, repair_cache=cache)
    language = document_language or "en"
    checkpoint("generating_titles")
    name_topics(graph, language, factory, scoped_titles=True, arabic_support=True)
    review = review_titles(graph, language, factory, cache=cache, defer_packing=True,
                           hierarchy_aware=True, flexible=True, duplicate_sampling=True,
                           compact_screen=True, arabic_support=True)
    validate_repaired_pack(graph["units"], cache["owners"], graph["chunks"], cache)
    checkpoint()
    entries = [("section", row["text"], None, language) for row in graph["chunks"]]
    if not entries:
        raise ValueError("V3 produced no selectable source content")
    labels = generate_family_batch_titles(entries[:1], client=make_title_client(),
                                          classification_entries=entries)
    metadata = {key: labels[key] for key in ("subject", "domain_type")}
    if metadata["domain_type"] not in {"stem", "non_stem"} or not re.fullmatch(
        r"[a-z][a-z0-9_]*", metadata["subject"]
    ):
        raise ValueError("V3 document classification returned invalid metadata")
    if not config.SENSITIVE_DIAGNOSTICS:
        review = {key: review[key] for key in (
            "structural_repairs", "unresolved", "retrieval_transaction", "duplicates"
        ) if key in review}
    return {**to_structure(graph, document_id, language, metadata), "v3_review": review}


def to_structure(graph, did, language, metadata):
    ns = uuid.uuid5(uuid.NAMESPACE_URL, str(did))
    topic_ids = {t["id"]: str(uuid.uuid5(ns, "topic:"+t["id"])) for t in graph["topics"]}
    chunk_ids = {c["id"]: str(uuid.uuid5(ns, "chunk:"+c["id"])) for c in graph["chunks"]}
    topics = {t["id"]: t for t in graph["topics"]}
    units = {u["id"]: u for u in graph["units"]}
    parents = []
    children = []
    for order, t in enumerate(graph["topics"]):
        indices = [i for a,b in t.get("source_ranges", [[t["start"],t["end"]]]) for i in range(a,b)]
        pages = [graph["units"][i]["page"] for i in indices if graph["units"][i]["page"] is not None]
        parents.append(dict(parent_id=topic_ids[t["id"]], document_id=did, title=t["title"],
                            parent_title=t["title"], parent_order=order, chunk_type="parent",
                            page_start=min(pages, default=None), page_end=max(pages, default=None),
                            content="\n\n".join(graph["units"][i]["text"] for i in indices),
                            v3_topic=t, hierarchy_parent_id=topic_ids.get(t["parent_id"])))
    for order, c in enumerate(graph["chunks"]):
        node = topics[c["topic_id"]]
        parent = topics.get(node["parent_id"])
        child_id = chunk_ids[c["id"]]
        spans = c["source_spans"]
        items = [dict(units[s["unit_id"]], v3_span=s,
                      text=units[s["unit_id"]]["text"][s["start"]:s["end"]]) for s in spans]
        children.append(dict(child_id=child_id, chunk_id=child_id, document_id=did,
                             parent_id=topic_ids[node["id"]], title=node["title"], chunk_title=node["title"],
                             parent_title=parent["title"] if parent else node["title"],
                             child_order=order, language=language, chunk_type="child",
                             page_start=min(c["pages"], default=None), page_end=max(c["pages"], default=None),
                             content=c["text"], source_items=items, v3_chunk=c,
                             source_reference=c["id"], v3_topic_id=node["id"]))
    return dict(parents=parents, children=children, **metadata, hierarchy_version=3,
                source_graph={key: graph[key] for key in ("topics", "units", "excluded_units", "removed_units")
                              if key in graph})
