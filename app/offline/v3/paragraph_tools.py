"""Experimental structure and retrieval chunking. No persistence or provider calls."""

from collections import Counter
import hashlib
import re

import numpy as np


from app.offline.semantic_chunker import (
    _contains_protected_content,
    _looks_like_citation,
    extract_paragraphs,
)


NUMBERED = re.compile(r"^([\d]+(?:\.[\d]+)*)(?:[.)])?\s+([^\d].*)$")
EMPHASIZED = re.compile(r"^\s*(?:\*\*[^*]+\*\*|__[^_]+__|#{1,6}\s+\S.+)\s*$")
SUPPLEMENT = re.compile(
    r"^(?:why|how|questions?|think and discuss|did you know|example|exercise|"
    r"لماذا|كيف|أسئلة|أفكر وأناقش|أختبر نفسي|مثال|تمرين)"
    r"(?:\s+\d+)?[\s?!؟.:]*$",
    re.IGNORECASE,
)
MATH_FOLLOWUP = re.compile(r"^\s*(?:where\b|therefore\b|thus\b|حيث\b|وبالتالي\b|إذن\b)", re.I)


def _normalized(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def _source_units(pages):
    paragraphs = extract_paragraphs(pages)
    units = []
    for paragraph in paragraphs:
        text = paragraph.text
        digest = hashlib.sha256(f"{paragraph.page}:{paragraph.order}:{text}".encode()).hexdigest()
        protected = bool(
            paragraph.atomic_id or paragraph.role == "table"
            or paragraph.item_type == "table"
            or (paragraph.parser_item_type != "heading" and _contains_protected_content(text))
        )
        units.append({
            "id": f"unit-{digest[:24]}", "text": text, "page": paragraph.page,
            "protected": protected, "atomic_id": paragraph.atomic_id,
            "parser_heading": paragraph.parser_item_type == "heading",
            "heading_level": paragraph.heading_level, "heading_score": paragraph.heading_score,
            "heading_decision": paragraph.heading_decision, "heading_reasons": paragraph.heading_reasons,
            "role": paragraph.role,
        })
    return units


def _fences(units):
    """Adjacent source units that must stay together."""
    fences = [False]
    for left, right in zip(units, units[1:]):
        left_math = left["protected"] and left["role"] != "table"
        right_math = right["protected"] and right["role"] != "table"
        fences.append(bool(
            (right["atomic_id"] and right["atomic_id"] == left["atomic_id"])
            or (left_math and (MATH_FOLLOWUP.match(right["text"]) or _looks_like_citation(right["text"])))
            or (right_math and not left["parser_heading"] and left["text"].rstrip().endswith((":", "：")))
        ))
    return fences


LIST_ITEM = re.compile(r"^\s*(?:[-*\u2022]|\(?\d+[.)]|\([a-z\u0621-\u064a]\))\s+")
CAPTION = re.compile(r"^\s*(?:table|\u062c\u062f\u0648\u0644)\s*[\d:\uff1a]", re.I)
DISPLAY_MATH = re.compile(r"^\s*(?:\\\[|\$\$|[a-z]\s*=)", re.I)
FOLLOWUP = re.compile(r"^\s*(?:solution|answer|where|that is|in other words|\u0627\u0644\u062d\u0644|\u062d\u064a\u062b|\u0623\u064a \u0623\u0646)\b", re.I)
NOTICE = re.compile(
    r"^(?:all rights reserved[.!]?|copyright\s*(?:\u00a9|\(c\)|\d{4}).*|\u00a9\s*\d{4}.*|"
    r"isbn(?:[- ]1[03])?\s*[: ]\s*[0-9 Xx-]{10,}|"
    r"no part of this (?:publication|book) may be (?:reproduced|copied).*|"
    r"\u062c\u0645\u064a\u0639 \u062d\u0642\u0648\u0642 (?:\u0627\u0644\u0637\u0628\u0639 \u0648\u0627\u0644\u0646\u0634\u0631|\u0627\u0644\u0646\u0634\u0631) \u0645\u062d\u0641\u0648\u0638\u0629[.\u060c]?|"
    r"\u062d\u0642\u0648\u0642 (?:\u0627\u0644\u0637\u0628\u0639|\u0627\u0644\u0637\u0628\u0627\u0639\u0629|\u0627\u0644\u0646\u0634\u0631)\s*\u00a9.*|\u0644\u0627 \u064a\u062c\u0648\u0632 \u0625\u0639\u0627\u062f\u0629 \u0646\u0634\u0631 \u0647\u0630\u0627 \u0627\u0644\u0643\u062a\u0627\u0628 \u062f\u0648\u0646 \u0625\u0630\u0646.*)$",
    re.I,
)


def _filter_notices(units):
    retained, removed = [], []
    for unit in units:
        if not unit["atomic_id"] and unit["role"] != "table" and NOTICE.fullmatch(unit["text"].strip()):
            removed.append({**unit, "reason": "standalone_publication_notice"})
        else:
            retained.append(unit)
    return retained, removed


def _continuations(units, headings):
    fences = _fences(units)
    reasons = ["source_atomic_unit" if fence else None for fence in fences]
    for i, (left, right) in enumerate(zip(units, units[1:]), 1):
        before, after = left["text"].strip(), right["text"].strip()
        if headings[i][0] == "reliable" or reasons[i]:
            continue
        if LIST_ITEM.match(after) and (LIST_ITEM.match(before) or before.endswith((":", "\uff1a", "\u061f", "?"))):
            reasons[i] = "list_or_subquestion"
        elif (CAPTION.match(before) and right["role"] == "table") or (
                left["role"] == "table" and CAPTION.match(after)):
            reasons[i] = "table_caption"
        elif (DISPLAY_MATH.match(after) and before.endswith((":", "\uff1a"))) or (
                DISPLAY_MATH.match(before) and FOLLOWUP.match(after)):
            reasons[i] = "equation_context"
        elif before.endswith((":", "\uff1a")) and after.startswith(('"', '\u201c', '\u00ab', '>')):
            reasons[i] = "quotation_introduction"
        elif FOLLOWUP.match(after) and headings[i][0] == "none":
            reasons[i] = "explicit_explanation"
    return reasons


def _heading(unit, numbered_styles):
    text = unit["text"].strip()
    bare = text.strip("#*_ ").strip()
    numbered = NUMBERED.match(bare)
    if numbered:
        bare = numbered[2].strip()
    if SUPPLEMENT.fullmatch(bare) or unit["role"] == "supplementary":
        return "supplementary", None, bare
    if unit["protected"]:
        return "none", None, bare
    depth = numbered[1].count(".") + 1 if numbered else unit["heading_level"]
    if numbered and unit["parser_heading"] and unit["heading_level"] == depth:
        return "reliable", depth, bare
    if unit["parser_heading"] and unit["heading_decision"] in {"parent_heading", "subsection_heading"}:
        return "reliable", depth or (1 if unit["heading_decision"] == "parent_heading" else 2), bare
    if numbered and depth and numbered[1].count(".") and len(bare.split()) <= 12:
        if unit["parser_heading"] or numbered_styles[depth] > 1:
            return "uncertain", depth, bare
    if unit["parser_heading"] or EMPHASIZED.fullmatch(text):
        return "uncertain", depth, bare
    return "none", None, bare


def _fragments(text, count_tokens, limit):
    if count_tokens(text) <= limit or len(text) < 2:
        return [text]
    midpoint = len(text) // 2
    cuts = [match.end() for match in re.finditer(r"\s+", text)]
    cut = min(cuts, key=lambda i: abs(i - midpoint), default=midpoint)
    if not 0 < cut < len(text):
        cut = midpoint
    return _fragments(text[:cut], count_tokens, limit) + _fragments(text[cut:], count_tokens, limit)
