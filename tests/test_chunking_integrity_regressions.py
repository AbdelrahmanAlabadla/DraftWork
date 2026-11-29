from __future__ import annotations

import gzip
import json
from dataclasses import asdict

import pytest

from app.offline.cleaner import clean_pages, clean_text
from app.offline.parser_items import item_text
from app.offline import processed_cache
from app.offline.semantic_chunker import (
    Paragraph,
    ParentChunk,
    _integrity_text,
    _recover_source_units,
    _word_overlap,
    build_parents,
    build_children,
    split_sentences,
    strip_list_markers,
    verify_chunk_invariants,
)


@pytest.mark.parametrize("order,first,duplicate", [
    (31, "Two Big Economic Questions", "**Two Big Economic Questions**"),
    (244, "**FIGURE A1.2** Two Graphs of Economic Data", "FIGURE A1.2 Two Graphs of Economic Data"),
    (296, "**FIGURE A1.5** Positive (Direct) Relationships", "FIGURE A1.5 Positive (Direct) Relationships"),
    (315, "**FIGURE A1.6** Negative (Inverse) Relationships", "FIGURE A1.6 Negative (Inverse) Relationships"),
])
def test_adjacent_markdown_duplicate_satisfies_source_integrity(order, first, duplicate):
    parent = _parent(first)
    parent.source_items = [
        Paragraph(first, page=1, order=order - 1),
        Paragraph(duplicate, page=1, order=order, item_type="heading" if order == 31 else "text"),
    ]
    children = build_children(parent, sentence_vecs=[[1.0, 0.0]])
    assert [child.content for child in children] == [first]
    assert verify_chunk_invariants({
        "parents": [asdict(parent)],
        "children": [asdict(child) for child in children],
    }) == []


@pytest.mark.parametrize("source,alternative", [
    ("FIGURE A1.5 Positive (Direct) Relationships", "FIGURE A1.6 Positive (Direct) Relationships"),
    ("Check the relationship x < 5.", "Check the relationship x > 5."),
    ("Keep the original value 24.", "Keep the original value 25."),
    ("Use capital X.", "Use capital x."),
    (r"Use $x^{2} - 1$.", r"Use $x^{2} + 1$."),
])
def test_source_integrity_still_rejects_changed_or_missing_content(source, alternative):
    parent = _parent(source)
    child = {"parent_id": parent.parent_id, "content": alternative}
    warnings = verify_chunk_invariants({"parents": [asdict(parent)], "children": [child]})
    assert len(warnings) == 1 and warnings[0].startswith("FATAL ")


def test_reconstruction_restores_missing_prose_before_final_integrity_check():
    parent = _parent("Starting text.")
    parent.source_items.append(Paragraph("Required statement: 24 units.", page=1, order=1))
    # A valid sibling remains unchanged while the affected parent's contents are restored.
    other = _parent("Other section.")
    other.parent_id = "other"
    other_children = build_children(other, sentence_vecs=[[1.0, 0.0]])
    children = build_children(_parent("Starting text."), sentence_vecs=[[1.0, 0.0]]) + other_children
    diagnostics = _recover_source_units([parent, other], children)
    assert [entry["source_orders"] for entry in diagnostics] == [[1]]
    assert children[-1] is other_children[0]
    assert "Required statement: 24 units." in children[0].content
    assert verify_chunk_invariants({
        "parents": [asdict(parent), asdict(other)],
        "children": [asdict(child) for child in children],
    }) == []


def test_exact_source_survives_a_dollar_in_an_earlier_block():
    parent = _parent("**Marginal cost** is measured per unit.")
    child = {"parent_id": parent.parent_id, "content": "$5 per item.\n\n" + parent.content}
    assert verify_chunk_invariants({"parents": [asdict(parent)], "children": [child]}) == []


@pytest.mark.parametrize("source,children", [
    ("**Why are prices higher? One** reason is drought. Ethanol demand also increased.",
     ["**Why are prices higher? One** reason is drought.", "Ethanol demand also increased."]),
    ("The *opportunity cost* is the alternative forgone. It can be measured in *units*.",
     ["This is a $3 billion market. The *opportunity cost* is the alternative forgone.",
      "It can be measured in *units*. "]),
])
def test_split_source_units_pass_without_reconstruction(source, children):
    parent = _parent(source)
    chunks = [{"parent_id": parent.parent_id, "content": body} for body in children]
    assert verify_chunk_invariants({"parents": [asdict(parent)], "children": chunks}) == []


def test_currency_and_unbalanced_markup_do_not_hide_later_emphasis():
    value = r"$3 billion and $5 per item. **Cost** and $a *b* c$; $unfinished *term*."
    assert _integrity_text(value) == r"$3 billion and $5 per item. Cost and $a *b* c$; $unfinished term."


@pytest.mark.parametrize("delimiter", ["|", r"\|"])
def test_overlap_ignores_delimiter_only_match(delimiter):
    assert _word_overlap(f"10 {delimiter}", f"{delimiter} 20") == 0
    assert _word_overlap(f"10 {delimiter}", f"10 {delimiter} 20") == 2


def test_cleaning_removes_only_unlocated_copies_of_the_same_chart():
    table = {"type": "table", "md": "| Quantity | Supply |\n| --- | --- |\n| 5 | 2.50 |",
             "parseConcerns": [{"type": "layout_lvm_disagreement"}]}
    located = {**table, "bBox": {"x": 20, "y": 40, "w": 100, "h": 100, "label": "chart"}}
    other = {**located, "bBox": {**located["bBox"], "y": 200}}
    pages = clean_pages([
        {"page": 73, "items": [table, located, table]},
        {"page": 74, "items": [located, other]},
        {"page": 75, "items": [table, table]},
    ])
    assert [len(page["items"]) for page in pages] == [1, 2, 2]
    assert pages[0]["items"][0]["bBox"] == located["bBox"]


def _parent(text: str, *, kind: str = "text", atomic_id: str | None = None) -> ParentChunk:
    item = Paragraph(
        text=text, page=1, item_type=kind, parser_item_type=kind,
        order=0, atomic_id=atomic_id,
    )
    return ParentChunk(
        parent_id="parent", document_id="doc", title=None, page_start=1,
        page_end=1, content=text, source_items=[item],
    )


def test_line_aware_marker_cleanup_never_deletes_math_operators():
    value = "4y - 6x ≥ -32\nx − y = 2\n-3 ≤ x < 8\n• First item\n  - Nested prose"
    cleaned = strip_list_markers(value)
    assert "4y - 6x ≥ -32" in cleaned
    assert "x − y = 2" in cleaned
    assert "-3 ≤ x < 8" in cleaned
    assert "•" not in cleaned
    assert "Nested prose" in cleaned


def test_equation_and_malformed_math_are_atomic_and_exact():
    system = "Intro.\n$$\n\\begin{cases}\nx-y=2 \\\\\nx+y=8\n\\end{cases}\n$$\nExplain."
    pieces = split_sentences(system)
    math = next(piece for piece in pieces if piece.startswith("$$"))
    assert math == "$$\n\\begin{cases}\nx-y=2 \\\\\nx+y=8\n\\end{cases}\n$$"
    assert split_sentences("Before. $$ x - y = 4")[-1] == "$$ x - y = 4"


def test_oversized_table_is_one_child_and_is_not_truncated():
    table = "| A | B |\n|---|---|\n" + "\n".join(
        f"| row {index} | {index} - 1 |" for index in range(1200)
    )
    children = build_children(_parent(table, kind="table"), sentence_vecs=[[1.0, 0.0]])
    assert len(children) == 1
    assert children[0].content == table
    parents = build_parents([[Paragraph(
        table, page=1, item_type="table", parser_item_type="table", order=0,
        role="table", atomic_id="table-0",
    )]], "doc")
    assert len(parents) == 1
    assert parents[0].content == table


def test_complete_oversized_exercise_remains_atomic():
    exercise = "7. A tank contains 120 liters.\nIt loses 8 liters per minute.\n" + "\n".join(
        f"{letter}) Explain consequence {letter} with all relevant givens."
        for letter in "abcdefghijklmnopqrstuvwxyz"
    )
    children = build_children(_parent(exercise, atomic_id="exercise-7"))
    assert len(children) == 1
    assert "7. A tank" in children[0].content
    assert "z) Explain" in children[0].content


def test_table_canonical_content_fallbacks_and_cleaner_preserves_original_fields():
    markdown = {"type": "table", "value": None, "md": "| س | ص |\n|---|---|\n| 4 | x - 2 |"}
    assert item_text(markdown) == markdown["md"]
    csv_item = {"type": "table", "value": None, "csv": 'name,value\n"a,b",2'}
    assert item_text(csv_item) == csv_item["csv"]
    rows = {"type": "table", "value": None, "rows": [["A", "B"], ["x | y", "4"]]}
    assert r"x \| y" in item_text(rows)
    cleaned = clean_pages([{"page": 1, "items": [markdown]}])[0]["items"][0]
    assert cleaned["value"] == markdown["md"]
    assert cleaned["md"] == markdown["md"]


def test_known_html_is_unwrapped_without_damaging_comparison_operators():
    assert clean_text("Find <u>x</u> when x < 7.<br>Explain.") == "Find x when x < 7.\nExplain."


def test_multipart_exercise_is_not_removed_as_mcq_choices():
    exercise = (
        "75. Explore the system.\n"
        "$$\\begin{aligned}x+y&=3 \\\\ x-y&=1\\end{aligned}$$\n"
        "a. Make a table.\nb. Explain the intersection.\n"
        "c. Graph the equations.\nd. State when no solution exists."
    )
    cleaned = clean_pages([{"page": 1, "items": [{"type": "text", "value": exercise}]}])
    value = item_text(cleaned[0]["items"][0])
    assert value.startswith("75. Explore")
    assert "\\begin{aligned}" in value
    assert "d. State when no solution exists." in value


def test_explicit_cache_key_rejects_obsolete_processing_versions(monkeypatch, tmp_path):
    monkeypatch.setattr(processed_cache.config, "PROCESSED_DOCUMENT_CACHE_DIR", str(tmp_path))
    sha = "d" * 64
    processed_cache.save_processed_document(
        sha, structure={"parents": [], "children": []}, metadata={}
    )
    key = processed_cache.processed_document_key(sha)
    path = tmp_path / key[:2] / f"{key}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    payload["processing_versions"]["chunker"] = "obsolete"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream)
    assert processed_cache.load_processed_document_by_key(key) is None
    assert processed_cache.load_processed_document_by_key(
        key, require_current_versions=False
    ) is not None
