"""Contextual structural evidence used by the experimental V3 chunker."""

import re

from . import paragraph_tools as v2


EXAMPLE = re.compile(r"^(?:worked\s+example|example|\u0645\u062b\u0627\u0644(?:\s+\u0645\u062d\u0644\u0648\u0644)?)\s*(?:\d+(?:[-.]\d+)*\b|[:.]|$)", re.I)
STEP = re.compile(r"^(?:step\s+\d+|solution\b|\u0627\u0644\u062d\u0644\b|\u0627\u0644\u062e\u0637\u0648\u0629\s+)", re.I)
INSTRUCTION = re.compile(r"^(?:load|prepare|visuali[sz]e|select|train|run|make|calculate|find|compute|draw|check|verify|plot|substitute|solve|install|import|set|print|\u0627\u062d\u0633\u0628|\u0623\u0648\u062c\u062f|\u0627\u0631\u0633\u0645)\b", re.I)
CODE = re.compile(r"(?:^```|[=\[\]().].*\n|^\\\[|^\$\$|\w+\([^)]*\))")


def _bare(text):
    return text.strip().strip("#*_ ").strip()


def protect_examples(units, headings, continuation):
    spans = []
    start = None
    for i, unit in enumerate(units):
        text = _bare(unit["text"])
        is_heading = unit["parser_heading"] or headings[i][0] == "reliable"
        opener = EXAMPLE.match(text) and (is_heading or len(text.split()) <= 20)
        if start is not None and is_heading and (opener or not (
            STEP.match(text) or (INSTRUCTION.match(text) and i+1 < len(units) and
            (CODE.search(units[i+1]["text"]) or units[i+1]["protected"] or
             units[i+1]["role"] == "table"))
        )):
            spans.append((start, i))
            start = None
        if opener:
            start = i
            if i and EXAMPLE.search(re.sub(r"^.*?(?=(?:example|\u0645\u062b\u0627\u0644)\s+\d)",
                                           "", units[i-1]["text"], flags=re.I)):
                start = i-1
    if start is not None:
        spans.append((start, len(units)))
    for lo, hi in spans:
        for i in range(lo, hi):
            headings[i] = ("supplementary", None, headings[i][2])
            if i > lo:
                continuation[i] = continuation[i] or "worked_example"
        # Attach the start to its enclosing topic when there is preceding material.
        if lo:
            continuation[lo] = continuation[lo] or "worked_example_opening"
    return [dict(start=lo, end=hi, unit_ids=[u["id"] for u in units[lo:hi]],
                 reason="example_label_and_contextual_steps") for lo, hi in spans]


CHAPTER_SECTION = re.compile(
    r"^(?:main\s+)?(?:challenges|applications|limitations|principles|types|overview)\s+of\s+(.+)$",
    re.I,
)


def _chapter_subject(label):
    label = re.sub(r"^(?:the|an?)\s+", "", label, flags=re.I)
    return re.sub(r"\s+(?:landscape|overview|fundamentals|basics)$", "", label, flags=re.I).strip()


def resolve_levels(units, headings, vectors):
    """Use repeated chapter labels and explicit paired-taxonomy cues."""
    evidence = []
    chapter = None
    taxonomy = None
    text = [_bare(unit["text"]).casefold() for unit in units]
    labels = {}
    for i, value in enumerate(text):
        match = re.search(r"\bchapter\s+(\d+)\s*[:.]\s*([^|]+)", value)
        if match:
            labels.setdefault(_bare(match[2]), set()).add(units[i]["page"])
    for i, (kind, proposed, label) in enumerate(headings):
        if kind != "reliable":
            continue
        normalized = _bare(label).casefold()
        numbered = v2.NUMBERED.match(text[i])
        source_level = proposed
        reason = "parser_level"
        taxonomy_anchor = False
        overlap = None
        chapter_subject = None
        if normalized in labels and any(p != units[i]["page"] for p in labels[normalized]):
            chapter, taxonomy = i, None
            proposed, reason = 1, "corroborated_chapter_heading"
        elif chapter is not None and not numbered:
            overlap = float(vectors[chapter] @ vectors[i])
            chapter_subject = _chapter_subject(_bare(headings[chapter][2]).casefold())
            scope = CHAPTER_SECTION.fullmatch(normalized)
            scoped_section = bool(scope and chapter_subject and re.search(
                rf"(?<!\w){re.escape(chapter_subject)}(?!\w)", scope[1]
            ))
            if scoped_section and overlap > 0:
                proposed, reason = 2, "chapter_subject_section"
                taxonomy = None
            elif re.match(r"^(?:what|why|how)\b", normalized) and overlap > 0:
                proposed, reason = 2, "chapter_scope_question_or_taxonomy"
                taxonomy = None
            if "/" in normalized and proposed == 2:
                parts = [_bare(part) for part in normalized.split("/")]
                if len(parts) == 2 and len(parts[1].split()) > 1:
                    suffix = parts[1].split()[-1]
                    taxonomy = {part if " " in part else f"{part} {suffix}" for part in parts}
                    taxonomy_anchor = True
            elif taxonomy and normalized in taxonomy:
                proposed, reason = 3, "explicit_paired_taxonomy_member"
            elif proposed == 1 and reason == "parser_level":
                taxonomy = None
        elif proposed == 1:
            chapter, taxonomy = None, None
        headings[i] = (kind, proposed, label)
        evidence.append(dict(index=i, source_depth=source_level, selected_depth=proposed,
                             reason=reason, chapter_similarity=overlap, taxonomy_anchor=taxonomy_anchor,
                             chapter_subject=chapter_subject,
                             chapter_last_page=max((p for p in labels.get(normalized, ()) if p is not None), default=None)
                             if reason == "corroborated_chapter_heading" else None))
    return evidence


def repair_scope(topics, decisions, units, sentence_starts):
    """Rebuild logical scopes while retaining every physical boundary and owner."""
    if not decisions:
        return
    choices = {sentence_starts[row["index"]]: row for row in decisions}
    chapters = [i for i, row in choices.items() if row["reason"] == "corroborated_chapter_heading"]
    if not chapters:
        return
    ordered = sorted(topics, key=lambda t: (t["start"], t["depth"]))
    pairs = {}
    anchor = None
    for i, row in sorted(choices.items()):
        if row.get("taxonomy_anchor"):
            anchor = i
        if row["reason"] == "explicit_paired_taxonomy_member" and anchor is not None:
            pairs[anchor] = i
    active = []
    chapter_end = None
    for node in ordered:
        start, depth = node["start"], node["depth"]
        choice = choices.get(start, {})
        if start in chapters and node["title_source"] == "source_heading":
            chapter_end = choice["chapter_last_page"]
        page = units[start]["page"]
        if (chapter_end is not None and (page is None or page <= chapter_end)
                and start not in chapters):
            depth = min(depth + 1, 3)
            if node["title_source"] == "source_heading" and choice.get("reason") in {
                "chapter_scope_question_or_taxonomy", "chapter_subject_section",
                "explicit_paired_taxonomy_member"
            }:
                depth = choice["selected_depth"]
            if any(lo < start <= hi for lo, hi in pairs.items()):
                depth = 3
            # A semantic fragment supplies content but cannot establish the
            # scope of a trustworthy source heading on its own.
            if (node["title_source"] == "source_heading" and depth > 2 and active
                    and active[-1]["depth"] == depth - 1
                    and active[-1]["title_source"] == "evaluation_label"
                    and choice.get("reason") != "explicit_paired_taxonomy_member"):
                depth -= 1
            if start in pairs and node["title_source"] == "source_heading":
                depth = 2
        while active and active[-1]["depth"] >= depth:
            prior = active.pop()
            prior["end"] = max(prior["start"] + 1, start)
        node["depth"] = min(depth, len(active)+1)
        node["parent_id"] = active[-1]["id"] if active else None
        active.append(node)
    for node in active:
        node["end"] = len(units)
