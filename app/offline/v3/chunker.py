"""Experimental paragraph parents and sentence children."""

from collections import Counter
import hashlib
import re

import numpy as np

from app import config
from app.offline import semantic_chunker as production
from . import arabic_support as ar
from .scheduling import TRACE, timed
from time import perf_counter
from .sizing import add_overlap, merge_short
from .structure import protect_examples, resolve_levels, repair_scope

from . import paragraph_tools as v2


INVALID = {
    "review_or_activity": r"^(?:(?:chapter|unit|lesson)\s+\d+\s+)?(?:review (?:quiz|questions|exercises|vocabulary)|critical thinking|main idea|vocabulary review|check your understanding|quick check|practice exercises?|learning objectives?|think and discuss)\b",
    "caption": r"^(?:fig(?:ure)?\.?|table|\u0634\u0643\u0644|\u0627\u0644\u0634\u0643\u0644|\u062c\u062f\u0648\u0644|\u0627\u0644\u062c\u062f\u0648\u0644)\s*\(?\d+(?:[-.\u2013]\d+)*",
    "instruction": r"^(?:complete the (?:following )?(?:diagram|chart|table)|answer the following|\u0627\u0644\u062a\u0641\u0643\u064a\u0631 \u0627\u0644\u0646\u0627\u0642\u062f|\u0623\u062c\u0628 \u0628\u0645\u0641\u0631\u062f\u064a|\u0623\u0643\u0645\u0644 \u0627\u0644\u0645\u062e\u0637\u0637 \u0627\u0644\u0622\u062a\u064a|\u0627\u0644\u0641\u0643\u0631\u0629 \u0627\u0644\u0631\u0626\u064a\u0633\u064a\u0629|\u0645\u0641\u0631\u062f\u0627\u062a \u0644\u0644\u0645\u0631\u0627\u062c\u0639\u0629|\u0646\u0648\u0627\u062a\u062c \u0627\u0644\u062a\u0639\u0644\u0645|\u0645\u0624\u0634\u0631\u0627\u062a \u0627\u0644\u0623\u062f\u0627\u0621|\u0623\u062e\u062a\u0628\u0631 \u0646\u0641\u0633\u064a|\u0623\u0641\u0643\u0631 \u0648\u0623\u0646\u0627\u0642\u0634)(?:\b|$)",
    "placeholder": r"^(?:topic|group|section|subsection)\s+\d+\s*$",
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in INVALID.items()}
SENTENCE_END = re.compile(r"(?<=[.!?\u061f])\s+(?=[^\W\d_])")


GENERIC_SOURCE = re.compile(
    r"^(?:(?:section|unit|lesson|chapter|\u0627\u0644\u0642\u0633\u0645|\u0627\u0644\u0648\u062d\u062f\u0629|\u062f\u0631\u0633|\u0627\u0644\u062f\u0631\u0633)\s*\d*|"
    r"(?:new|academic)\s+vocabulary|\u0645\u0641\u0631\u062f\u0627\u062a\s+(?:\u062c\u062f\u064a\u062f\u0629|\u0623\u0643\u0627\u062f\u064a\u0645\u064a\u0629)|"
    r"\u0627\u0644\u0623\u0633\u0626\u0644\u0629 \u0627\u0644\u0631\u0626\u064a\u0633\u064a\u0629|\u0645\u0644\u062d\u0642 \u0627\u0644\u0637\u0627\u0644\u0628|\u0643\u062a\u0627\u0628 \u0627\u0644\u0637\u0627\u0644\u0628|key points|exercises)\s*[:.\-]?$", re.I
)
RUNNING_LABEL = re.compile(r"^(?:\d+\s*[|]\s*\S|.{4,120}\s+[|]\s*\d+)\s*")
EXERCISE_DIRECTIVE = re.compile(
    r"^(?:\s*\d+[.)]\s*)?(?:\u0627\u0633\u062a\u062e\u062f\u0645 (?:\u0627\u0644\u0635\u0648\u0631\u0629|\u0627\u0644\u0631\u0633\u0645|\u0627\u0644\u0645\u062e\u0637\u0637)|\u0623\u0643\u0645\u0644 \u0627\u0644\u0645\u062e\u0637\u0637|"
    r"\u0627\u062e\u062a\u0631 \u0627\u0644\u0625\u062c\u0627\u0628\u0629|\u0623\u062c\u0628 \u0628\u0645\u0641\u0631\u062f\u064a|use the (?:image|diagram) below to answer)\b", re.I
)


def invalid_heading(text):
    bare = re.sub(r"^[#*_\s]+|[#*_\s]+$", "", text.strip())
    numbered = v2.NUMBERED.match(bare)
    bare = numbered[2] if numbered else bare
    bare = re.sub(r"[\u064b-\u065f\u0640]", "", bare)
    if RUNNING_LABEL.match(bare):
        return "running_label"
    if GENERIC_SOURCE.fullmatch(bare):
        return "generic_source_label"
    if EXERCISE_DIRECTIVE.match(bare):
        return "exercise_directive"
    if v2.SUPPLEMENT.fullmatch(bare):
        return "generic_or_supplementary"
    if "\ufffd" in bare or re.search(r"(?:\u00c3.|\u00d8.|\u00d9.){2,}|\?{3,}|#{2,}", bare):
        return "ocr_or_markup"
    if not any(c.isalpha() for c in bare):
        return "empty_or_symbolic"
    for category, pattern in PATTERNS.items():
        if pattern.search(bare):
            return category
    return None



def contextual_heading_role(paragraphs, index):
    """Recognize navigation and exercise labels using the source units they introduce."""
    unit = paragraphs[index]
    same_page = []
    for following in paragraphs[index + 1:index + 3]:
        if following["page"] != unit["page"]:
            break
        same_page.append(following)
    if not same_page:
        return None
    title = unit["text"].strip("#*_ \t\n")
    first = same_page[0]
    if first.get("role") == "table" and re.fullmatch(
        r"(?:unit\s+|\u0627\u0644\u0648\u062d\u062f\u0629\s+)\S+", title, re.I
    ):
        header = first["text"].splitlines()[0]
        cells = {re.sub(r"[\u064b-\u065f]", "", cell.strip()).casefold() for cell in header.split("|")}
        if ({"lesson", "subject", "theme"} <= cells
                or {"\u0627\u0644\u062f\u0631\u0633", "\u0627\u0644\u0645\u062d\u0648\u0631", "\u0627\u0644\u0645\u062c\u0627\u0644"} <= cells):
            return "unit_navigation_table"
    for following in same_page:
        entries = re.findall(r"(?m)^\s*\d+[.)]\s*(.*[?\u061f])\s*$", following["text"])
        if len(entries) >= 2 and title.endswith((":", "\uff1a")):
            if following is first or (first.get("parser_heading") and
                                      first["text"].rstrip("*_ ").endswith(":")):
                return "exercise_question_list"
    return None


def _sentences(unit, locked, arabic_support=False):
    text = unit["text"]
    starts = [0]
    if not locked and arabic_support and ar.ARABIC.search(text):
        starts = ar.source_starts(text)
    elif not locked:
        for match in SENTENCE_END.finditer(text):
            prefix = text[:match.start()]
            if not re.search(r"\b(?:e\.g|i\.e|Dr|Mr|Fig|vs)\.$", prefix, re.I):
                starts.append(match.end())
    stops = [*starts[1:], len(text)]
    return [{**unit, "id": "sentence-" + hashlib.sha256(
        f"{unit['id']}:{start}:{end}".encode()).hexdigest()[:24],
        "paragraph_id": unit["id"], "paragraph_start": start, "paragraph_end": end,
        "text": text[start:end]} for start, end in zip(starts, stops)]


def _cut(vectors, texts, headings, fences, threshold, weighting, count_tokens, *, initialize):
    centroid = np.zeros(vectors.shape[1])
    support = 0
    cuts, log = [], []
    for i, (vec, text, heading, fence) in enumerate(zip(vectors, texts, headings, fences)):
        similarity = float(v2._normalized(centroid) @ vec) if support else None
        trusted = heading[0] == "reliable"
        reason = "start" if i == 0 else "continue"
        if i:
            if fence:
                reason = "protected_continuation"
            elif trusted:
                reason = "source_heading"
            elif support < initialize:
                reason = "topic_initialization"
            elif heading[0] == "none" and similarity is not None and similarity < threshold:
                reason = "centroid_transition"
        if reason in {"start", "source_heading", "centroid_transition"}:
            cuts.append(i)
            centroid.fill(0)
            support = 0
        log.append(dict(index=i, similarity=similarity, accumulated_units=support, reason=reason))
        if heading[0] == "none":
            centroid += vec * (max(1, count_tokens(text)) if weighting == "tokens" else 1)
            support += 1
    return cuts, log


def _pack(units, fences, owners, count_tokens, limit):
    chunks = []
    pending = []
    cap = max(1, int(config.CHILD_MAX_SIZE / config.WORDS_PER_TOKEN))

    def token_equivalent(text):
        words = production.count_words(text)
        return max(count_tokens(text), limit+1 if words > cap else 0)
    topic_id = None

    def body(spans):
        return "".join(
            ("\n\n" if i and start == 0 and
             spans[i-1][0]["paragraph_id"] != unit["paragraph_id"] else "") + unit["text"][start:end]
            for i, (unit, start, end) in enumerate(spans)
        )

    def flush():
        if not pending:
            return
        text = body(pending)
        tokens = count_tokens(text)
        source_spans = [{"unit_id": unit["id"], "start": start, "end": end}
                        for unit, start, end in pending]
        pages = [unit["page"] for unit, _, _ in pending if unit["page"] is not None]
        chunks.append({
            "id": f"retrieval-{len(chunks)+1}", "topic_id": topic_id, "text": text,
            "unit_ids": list(dict.fromkeys(span["unit_id"] for span in source_spans)),
            "source_spans": source_spans, "pages": list(dict.fromkeys(pages)),
            "tokens": tokens, "oversized": token_equivalent(text) > limit,
        })
        pending.clear()

    start = 0
    while start < len(units):
        end = start + 1
        while end < len(units) and fences[end]:
            end += 1
        if owners[start] != topic_id:
            flush()
            topic_id = owners[start]
        group = [(unit, 0, len(unit["text"])) for unit in units[start:end]]
        if len(group) == 1 and not units[start]["protected"]:
            unit = units[start]
            offset = 0
            for fragment in v2._fragments(unit["text"], token_equivalent, limit):
                span = (unit, offset, offset + len(fragment))
                if pending and token_equivalent(body([*pending, span])) > limit:
                    flush()
                pending.append(span)
                offset += len(fragment)
        else:
            if pending and token_equivalent(body([*pending, *group])) > limit:
                flush()
            pending.extend(group)
        start = end
    flush()
    add_overlap(chunks, limit, count_tokens)
    return chunks


def chunk(pages, embed, count_tokens, *, arabic_support=False, distinct_scopes=False, repair_cache=None, parent_threshold=config.SIMILARITY_THRESHOLD,
          child_threshold=config.SIMILARITY_THRESHOLD_CHILD,
          production_sizing=True, weighting="equal", max_tokens=config.CHILD_MAX_SIZE):
    if weighting not in {"equal", "tokens"} or max_tokens < 1 or not all(
        -1 <= threshold <= 1 for threshold in (parent_threshold, child_threshold)
    ):
        raise ValueError("Invalid V3 centroid configuration")
    with timed("paragraph_extraction"):
        paragraphs, removed = v2._filter_notices(v2._source_units(pages))
    if not paragraphs:
        return dict(units=[], paragraphs=[], topics=[], chunks=[], decisions=[], removed_units=removed,
                    invalid_headings=[], parent_decisions=[], child_decisions=[])
    stamp = perf_counter()
    def mark(stage):
        nonlocal stamp
        now = perf_counter()
        trace = TRACE.get()
        if trace is not None:
            trace["stages"].append(dict(stage=stage,seconds=now-stamp))
        stamp = now
    numbering = Counter(match[1].count(".") + 1 for u in paragraphs
                        if (match := v2.NUMBERED.match(u["text"].strip())))
    classifications = [v2._heading(u, numbering) for u in paragraphs]
    if arabic_support:
        classifications = [ar.structural_heading(paragraphs,i,h) for i,h in enumerate(classifications)]
    inventory = []
    untitled = set()
    for i, (unit, heading) in enumerate(zip(paragraphs, classifications)):
        if unit["parser_heading"] or heading[0] != "none":
            arabic_role = ar.heading_role(unit["text"]) if arabic_support else None
            educational_question = (
                arabic_support and ar.ARABIC.search(unit["text"]) and not arabic_role
                and heading[0] == "reliable" and unit["text"].rstrip(" *_#").endswith(("?", "?"))
            )
            category = arabic_role or invalid_heading(unit["text"])
            if not category and not educational_question:
                category = contextual_heading_role(paragraphs, i)
            if category:
                inventory.append(dict(unit_id=unit["id"], page=unit["page"],
                                      text=unit["text"], category=category))
                if (category == "ocr_or_markup" and heading[0] == "reliable"
                        and "explanatory_content_follows" in unit["heading_reasons"]):
                    untitled.add(unit["id"])
                else:
                    classifications[i] = ("supplementary", None, unit["text"])
    media = []
    for i, unit in enumerate(paragraphs):
        label = unit["text"].strip().strip("*_# ").strip()
        if (unit["role"] == "table" or PATTERNS["caption"].search(label) or (arabic_support and ar.heading_role(label) == "caption")
                or re.fullmatch(r".{1,65}\s+(?:logo|icon|illustration)[.!]?", label, re.I)
                or re.fullmatch(r"(?:\u0634\u0639\u0627\u0631|\u0623\u064a\u0642\u0648\u0646\u0629|\u0635\u0648\u0631\u0629)\s+.{1,65}", label)):
            classifications[i] = ("supplementary", None, label)
            unit["media"] = True
            media.append(i)
    continuation = v2._continuations(paragraphs, classifications)
    for i in media:
        if i and classifications[i-1][0] != "reliable":
            continuation[i] = continuation[i] or "media_context"
    examples = protect_examples(paragraphs, classifications, continuation)
    fences = [bool(reason) for reason in continuation]
    mark("heading_and_protection_preparation")
    sentence_units, sentence_starts, sentence_heading, sentence_fence = [], [], [], []
    for i, unit in enumerate(paragraphs):
        sentence_starts.append(len(sentence_units))
        protected = unit["protected"] or fences[i] or (
            i+1 < len(fences) and fences[i+1]) or classifications[i][0] != "none"
        parts = _sentences(unit, protected, arabic_support)
        sentence_units.extend(parts)
        sentence_heading.extend([classifications[i], *[("none", None, "")] * (len(parts)-1)])
        sentence_fence.extend([fences[i]] + [False] * (len(parts)-1))
    sentence_starts.append(len(sentence_units))
    mark("sentence_splitting")
    texts = list(dict.fromkeys(u["text"] for u in [*paragraphs, *sentence_units]))
    mark("embedding_preparation")
    embedded = np.asarray(embed(texts), dtype=float)
    stamp = perf_counter()
    if embedded.ndim != 2 or len(embedded) != len(texts) or not np.isfinite(embedded).all():
        raise ValueError("Expected one finite embedding per distinct source text")
    by_text = dict(zip(texts, v2._normalized(embedded), strict=True))
    parent_vectors = np.asarray([by_text[u["text"]] for u in paragraphs])
    sentence_vectors = np.asarray([by_text[u["text"]] for u in sentence_units])
    mark("embedding_index_preparation")
    hierarchy = resolve_levels(paragraphs, classifications, parent_vectors)
    mark("hierarchy_evidence")
    for i, heading in enumerate(classifications):
        sentence_heading[sentence_starts[i]] = heading
    # Lower-level headings are considered by the child pass.
    parent_heads = [h if h[1] is None or h[1] == 1 else ("supplementary", None, h[2])
                    for h in classifications]
    parents, parent_log = _cut(parent_vectors, [u["text"] for u in paragraphs], parent_heads,
                               fences, parent_threshold, weighting, count_tokens, initialize=2)
    if production_sizing:
        parents = merge_short(parents, parent_log, [u["text"] for u in paragraphs], child=False)
    owners = [None] * len(sentence_units)
    pack_fences = sentence_fence.copy()
    for i, reason in enumerate(continuation):
        if reason in {"worked_example", "worked_example_opening"}:
            pack_fences[sentence_starts[i]] = False
    topics, child_log = [], []

    def open_topic(start, end, depth, parent, heading):
        named = heading[0] == "reliable" and sentence_units[start]["paragraph_id"] not in untitled
        node = dict(id="v3-" + sentence_units[start]["id"], start=start, end=end, depth=depth,
                    parent_id=parent, title=re.sub(r"(?<!\w)([*_]{1,3})([^*_\n]+)\1(?!\w)", r"\2", heading[2]) if named else f"Topic {len(topics)+1}",
                    title_source="source_heading" if named else "evaluation_label",
                    heading_candidate=heading[2] if heading[0] == "uncertain" else None)
        if topics and node["id"] == topics[-1]["id"]:
            node["id"] += f"-{depth}"
        topics.append(node)
        owners[start:end] = [node["id"]] * (end-start)
        return node

    for lo, hi in zip(parents, [*parents[1:], len(paragraphs)]):
        start, end = sentence_starts[lo], sentence_starts[hi]
        parent = open_topic(start, end, 1, None, parent_heads[lo])
        heads = sentence_heading[start:end].copy()
        if parent_heads[lo][0] == "reliable":
            heads[0] = ("supplementary", None, heads[0][2])
        cuts, decisions = _cut(sentence_vectors[start:end], [u["text"] for u in sentence_units[start:end]],
                               heads, sentence_fence[start:end], child_threshold,
                               weighting, count_tokens, initialize=1)
        child_texts = [u["text"] for u in sentence_units[start:end]]
        if production_sizing and production._is_question_parent("\n".join(child_texts)):
            for j, row in enumerate(decisions[1:], 1):
                if row["reason"] == "centroid_transition":
                    row["reason"] = "question_parent_protection"
                if row["reason"] != "source_heading":
                    pack_fences[start+j] = True
            cuts = [i for i in cuts if decisions[i]["reason"] in {"start", "source_heading"}]
        if production_sizing:
            cuts = merge_short(cuts, decisions, child_texts, child=True)
        child_log.extend(dict(row, index=row["index"]+start, parent_id=parent["id"]) for row in decisions)
        if len(cuts) == 1:
            continue
        active_child = None
        for relative, stop in zip(cuts, [*cuts[1:], end-start]):
            left, right = start+relative, start+stop
            heading = heads[relative]
            if relative == 0 and parent_heads[lo][0] == "reliable":
                continue
            nested = heading[0] == "reliable" and (heading[1] or 0) >= 3 and active_child is not None
            node = open_topic(left, right, 3 if nested else 2,
                              active_child["id"] if nested else parent["id"], heading)
            if nested:
                active_child["end"] = right
            else:
                active_child = node

    for i in range(1, len(sentence_units)):
        if owners[i-1] == owners[i] and sentence_heading[i-1][0] == "reliable":
            pair = sentence_units[i-1]["text"] + "\n\n" + sentence_units[i]["text"]
            if count_tokens(pair) <= max_tokens:
                pack_fences[i] = True
    mark("semantic_chunking_and_initial_hierarchy")
    repair_scope(topics, hierarchy, sentence_units, sentence_starts)
    if distinct_scopes:
        from .scope_edits import materialize_scopes

        topics, owners = materialize_scopes(topics, owners)
    if repair_cache is not None:
        repair_cache.update(vectors=sentence_vectors, fences=pack_fences, owners=owners,
                            count=count_tokens, limit=max_tokens, threshold=child_threshold,
                            weighting=weighting)
    mark("hierarchy_finalization")
    with timed("initial_retrieval_packing"):
        chunks = _pack(sentence_units, pack_fences, owners, count_tokens, max_tokens)
    return dict(units=sentence_units, paragraphs=paragraphs, topics=topics,
                chunks=chunks,
                decisions=[], parent_decisions=parent_log, child_decisions=child_log,
                removed_units=removed, invalid_headings=inventory, distinct_embedding_inputs=len(texts),
                media_units=[paragraphs[i]["id"] for i in media], hierarchy_decisions=hierarchy, worked_examples=examples, continuation_reasons=continuation)
