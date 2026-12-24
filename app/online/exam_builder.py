from __future__ import annotations

import random
import re
import time
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from copy import deepcopy
from typing import Any, Callable

from app.config import (
    GENERATOR_EQUATION_MAX_TOKENS,
    GENERATOR_MCQ_MAX_TOKENS,
    GENERATOR_OTHER_MAX_TOKENS,
    GENERATOR_PROVIDER_MAX_OUTPUT_TOKENS,
    GENERATOR_TRUE_FALSE_MAX_TOKENS,
    GENERATOR_WORD_PROBLEM_MAX_TOKENS,
    MAX_PARALLEL_GENERATION_CALLS,
)
from app.llm.client import request_structured
from app.llm.schemas import (
    fitb_items_response_model,
    generation_response_model,
    objective_bundle_response_model,
)
from app.logging_conf import get_logger
from app.online.assessment_catalog import (
    catalog_exhaustion_replacement,
    fitb_comparison_key,
    is_pure_text_fitb_value,
    normalize_fitb_answer_key,
    selected_variation,
    validate_plan_catalog_bindings,
)
from app.online.eval_stats import (
    create_pipeline_eval,
    finalize_pipeline_eval,
    public_eval,
    record_generation_rejection,
    record_initial_generation,
    record_slot_accepted,
    record_shortfall_result,
)
from app.online.graph import get_exam_graph
from app.online.word_bank import select_bank, select_for_plan, synchronize_section
from app.online.models import (
    TYPE_ORDER,
    authoritative_givens,
    contains_forbidden_phrase,
    normalize_fitb_item,
    normalize_text,
    parse_questions_obj,
    question_text,
    render_markdown,
    split_valid_invalid,
)

PLAN_SCHEMA_VERSION = "plan-v14-typed-checkpoint"


def _dispatch_generation_jobs(
    jobs: list[Any], worker: Callable[[Any], Any], *, max_workers: int | None = None,
) -> dict[int, Any]:
    """Run a bounded work-conserving slot queue and retain submission identity."""
    if not jobs:
        return {}
    limit = min(int(max_workers or MAX_PARALLEL_GENERATION_CALLS), len(jobs), 50)
    completed: dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=limit) as executor:
        futures = {
            executor.submit(copy_context().run, worker, job): index
            for index, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            completed[futures[future]] = future.result()
    return completed


def immutable_exam_request(
    *, job_id: str | None, document_id: str, tasks: list[tuple[str, int]],
    num_models: int, selected_child_ids: list[str] | None, difficulty: str,
    processed_document_key: str | None, domain_type: str | None, subject: str | None,
    document_language: str | None = None,
) -> dict[str, Any]:
    """Return the generation-affecting identity for one job retry."""
    from app import config
    return {
        "job_id": str(job_id or ""),
        "document_id": str(document_id),
        "processed_document_key": str(processed_document_key or ""),
        "selected_child_ids": list(dict.fromkeys(map(str, selected_child_ids or []))),
        "tasks": [[str(qtype), int(count)] for qtype, count in tasks],
        "num_models": int(num_models),
        "difficulty": str(difficulty),
        "domain_type": str(domain_type or ""),
        "subject": str(subject or ""),
        "document_language": str(document_language or ""),
        "generation_pipeline_version": config.GENERATION_PIPELINE_VERSION,
        "validation_pipeline_version": config.VALIDATION_PIPELINE_VERSION,
        "duplicate_pipeline_version": config.DUPLICATE_PIPELINE_VERSION,
    }


def request_fingerprint(request: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        request, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
from app.online.prompts import (
    DEFINITION_SCHEMA,
    EQUATION_SCHEMA,
    ESSAY_SCHEMA,
    MCQ_SCHEMA,
    WHY_SCHEMA,
    TRUE_FALSE_SCHEMA,
    WORD_PROBLEM_SCHEMA,
    build_validation_repair_prompt,
)

logger = get_logger("EXAM_BUILDER")


class UnsupportedExamRequestError(RuntimeError):
    """The reviewed Catalog provides no supported slots for this request."""

_MAX_ATTEMPTS = 3

# Upper bound on a single generation request's max_output_tokens. Keeps combined
# prompt + output within the model's context window even for large per-type counts.
_MAX_TOKENS = GENERATOR_PROVIDER_MAX_OUTPUT_TOKENS
_GENERATION_OUTPUT_TOKEN_CEILINGS = {
    "true_false": GENERATOR_TRUE_FALSE_MAX_TOKENS,
    "mcq": GENERATOR_MCQ_MAX_TOKENS,
    "equation": GENERATOR_EQUATION_MAX_TOKENS,
    "word_problem": GENERATOR_WORD_PROBLEM_MAX_TOKENS,
    "fill_in_the_blank": GENERATOR_OTHER_MAX_TOKENS,
    "definition": min(2048, GENERATOR_OTHER_MAX_TOKENS),
    "why": GENERATOR_OTHER_MAX_TOKENS,
    "essay": GENERATOR_OTHER_MAX_TOKENS,
}


def _generation_output_budget(
    question_counts: dict[str, int], *, provider_limit: int | None = None,
) -> int:
    """Compute a schema-aware maximum for a single generation response."""
    active = {
        qtype: int(count) for qtype, count in question_counts.items()
        if int(count) > 0
    }
    if not active:
        budget = 2048
    elif len(active) == 1:
        qtype = next(iter(active))
        budget = _GENERATION_OUTPUT_TOKEN_CEILINGS.get(qtype, 4096)
    else:
        budget = max(2048, sum(
            min(_GENERATION_OUTPUT_TOKEN_CEILINGS.get(qtype, 4096), count * 768)
            for qtype, count in active.items()
        ))
    return min(int(provider_limit or _MAX_TOKENS), _MAX_TOKENS, budget)


def _deepseek_transport_exhausted(exc: Exception) -> bool:
    """True after one DeepSeek call has already used its two network retries.

    Generation attempts are for schema/content recovery. They must not multiply
    the transport client's initial request plus two bounded retries into three
    fresh generation attempts.
    """
    from app.llm.deepseek import (
        DeepSeekNetworkError,
        DeepSeekRateLimitError,
        DeepSeekServerError,
        DeepSeekTimeoutError,
    )

    return isinstance(exc, (
        DeepSeekNetworkError,
        DeepSeekRateLimitError,
        DeepSeekServerError,
        DeepSeekTimeoutError,
    ))

# Words that carry little topical signal and would otherwise inflate the
# similarity of unrelated questions.
_STOPWORDS = frozenset(
    (
        "a an and are as at be been but by can could did do does for from had has have he her "
        "his how i if in into is it its may me more most my no not of on or our out over she "
        "should so some such than that the their them then there these they this those to under "
        "up was we were what when where which who why will with would you your following "
        "best describes describe explain defines define list give giving name"
    ).split()
)

# Jaccard token-overlap above which questions inside one model are treated as
# near-duplicates. Cross-model variants share concepts by design and are checked
# separately for exact wording only.
_NEAR_DUP_THRESHOLD = 0.60

# Stable internal question IDs are stamped by the code in the form
# `model{N}_{type}_{seq}` and never requested from the LLM. They uniquely
# identify the exam model, the question type, and the individual question.
_TYPE_ID_SLUGS = {
    "mcq": "mcq",
    "true_false": "true_false",
    "fill_in_the_blank": "fill_in_the_blank",
    "definition": "definition",
    "why": "why",
    "equation": "equation",
    "word_problem": "word_problem",
    "essay": "essay",
}


def _reassign_supported_variation(
    item: dict[str, Any], qtype: str,
) -> dict[str, Any] | None:
    """Swap a visual-only planned angle for a supported one.

    Returns ``None`` when the task has no eligible alternative, so the caller
    can fall back to the existing bounded recovery path instead of inventing a
    graph.
    """
    from app.online.assessment_catalog import (
        _apply_effective_variation,
        permitted_task_variations,
        requires_unsupported_supplied_graph,
    )
    variations = permitted_task_variations(item, qtype)
    selected_id = str(item.get("selected_variation_id") or "")
    selected = next(
        (value for value in variations if str(value.get("variation_id") or "") == selected_id),
        None,
    )
    if selected is None:
        selected = next(
            (value for value in variations
             if str(value.get("target") or "") == str(item.get("target") or "")
             and str(value.get("operation") or "") == str(item.get("task_operation") or "")),
            item,
        )
    if not requires_unsupported_supplied_graph(item, selected):
        return item
    alternative = next(
        (value for value in variations if not requires_unsupported_supplied_graph(item, value)),
        None,
    )
    if alternative is None:
        return None
    updated = deepcopy(item)
    # Keep the bound set and the selected ID in the same scoped ID space.
    updated["permitted_variations"] = variations
    _apply_effective_variation(updated, updated, alternative)
    return updated


def _slot_ids(items: list[dict[str, Any]], model_number: int, qtype: str) -> list[str]:
    return [
        str(item.get("slot_id") or f"m{model_number}_{qtype}_{index}")
        for index, item in enumerate(items, start=1)
    ]


def _record_invalid_candidates(
    eval_stats: dict[str, Any] | None,
    model_number: int,
    qtype: str,
    invalid_items: list[Any],
) -> None:
    """Record structural rejection against its slot whenever the ID survived."""
    for item in invalid_items:
        sid = str(item.get("slot_id") or "") if isinstance(item, dict) else ""
        record_generation_rejection(
            eval_stats,
            model_number,
            qtype,
            "invalid_structure",
            slot_id=sid or None,
        )


def _context_for_items(
    items: list[dict[str, Any]], chunks: list[dict[str, Any]], fallback: str
) -> str:
    """Render each unique source chunk referenced by the requested slots once."""
    wanted = {
        str(chunk_id)
        for item in items
        for chunk_id in [item.get("source_chunk_id"), *(item.get("support_chunk_ids") or [])]
        if chunk_id
    }
    if not wanted:
        return fallback
    selected = [c for c in chunks if str(c.get("child_id")) in wanted]
    if not selected:
        return fallback
    return "\n\n".join(
        "\n".join(
            part
            for part in (
                f"[source_chunk_id={chunk.get('child_id')}]",
                f"## {chunk.get('parent_title') or 'Untitled'}",
                f"### {chunk.get('chunk_title')}" if chunk.get("chunk_title") else "",
                str(chunk.get("content") or ""),
            )
            if part
        )
        for chunk in selected
    )


def _generation_plan_items(
    items: list[dict[str, Any]],
    qtype: str,
    chunks: list[dict[str, Any]],
    assessment_profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach only each slot's evidence and its relevant profile slice."""
    source_by_id = {
        str(chunk.get("child_id")): str(chunk.get("content") or "")
        for chunk in chunks
        if chunk.get("child_id")
    }
    type_profile = (
        (assessment_profile.get("question_types") or {}).get(qtype) or {}
    )
    guidance = {
        "domains": assessment_profile.get("domains") or [],
        "educational_level": assessment_profile.get("educational_level") or "unspecified",
        "assessment_style": assessment_profile.get("assessment_style") or "",
        "question_type": qtype,
        "support": type_profile.get("support") or "supported",
        "task_operations": type_profile.get("task_operations") or [],
        "form_guidance": type_profile.get("form_guidance") or "",
        "unsupported_visual_tasks": assessment_profile.get("unsupported_visual_tasks") or [],
    }
    enriched: list[dict[str, Any]] = []
    for item in items:
        source_ids = list(dict.fromkeys([
            str(item.get("source_chunk_id") or ""),
            *(str(value) for value in item.get("support_chunk_ids") or []),
        ]))
        enriched.append({
            **item,
            "assessment_guidance": guidance,
            "assigned_sources": {
                source_id: source_by_id[source_id]
                for source_id in source_ids
                if source_id and source_by_id.get(source_id)
            },
        })
    return enriched


def _attach_reuse_context(
    plan_items: dict[str, list[dict[str, Any]]],
    reference_plan_items: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Attach compact prior-slot plans without creating another task identity."""
    by_slot = {
        str(item.get("slot_id") or ""): item
        for values in plan_items.values()
        for item in values
        if item.get("slot_id")
    }
    reference_by_slot = {**(reference_plan_items or {}), **by_slot}
    for item in by_slot.values():
        references = []
        for slot_id in item.get("forced_duplicate_slot_ids") or []:
            prior = reference_by_slot.get(str(slot_id))
            if prior is None:
                continue
            references.append({
                "slot_id": prior.get("slot_id"),
                "task_id": prior.get("task_id"),
                "fitb_entry_id": prior.get("fitb_entry_id"),
                "concept": prior.get("concept"),
                "task_operation": prior.get("task_operation"),
                "target": prior.get("target"),
                "reasoning_mode": prior.get("reasoning_mode"),
                "student_work_product": prior.get("student_work_product"),
            })
        if references:
            item["previous_task_plan_items"] = references
            if item.get("task_reused") or item.get("fitb_entry_reused"):
                existing_questions = list(item.get("previous_task_questions") or [])
                represented_slots = {
                    str(value.get("slot_id") or "")
                    for value in existing_questions if isinstance(value, dict)
                }
                planned_placeholders = [
                    {
                        **reference,
                        "question_id": None,
                        "question": None,
                        "context_role": "previous_planned_task_instance",
                        "assessment_angle": (
                            f"{reference.get('task_operation')} -> {reference.get('target')}"
                        ),
                    }
                    for reference in references
                    if (
                        (
                            item.get("task_id")
                            and reference.get("task_id") == item.get("task_id")
                        ) or (
                            item.get("fitb_entry_id")
                            and reference.get("fitb_entry_id") == item.get("fitb_entry_id")
                        )
                    ) and str(reference.get("slot_id") or "") not in represented_slots
                ]
                item["previous_task_questions"] = [
                    *existing_questions, *planned_placeholders,
                ]
    return plan_items


def _isolated_item_context(item: dict[str, Any]) -> str:
    sources = item.get("assigned_sources") or {}
    return "\n\n".join(
        f"[source_chunk_id={chunk_id}]\n{content}"
        for chunk_id, content in sources.items()
    )


def _bind_selected_variation(
    question: dict[str, Any], plan_item: dict[str, Any], question_type: str,
) -> bool:
    """Verify the Generator's choice and attach its effective evidence contract."""
    if question_type == "fill_in_the_blank" or not plan_item.get("task_id"):
        return True
    if not plan_item.get("permitted_variations"):
        return False
    compatible = [
        variation for variation in plan_item.get("permitted_variations") or []
        if question_type in (variation.get("question_types") or [])
    ]
    planned_id = str(plan_item.get("selected_variation_id") or "")
    selected_id = str(question.get("selected_variation_id") or "")
    if planned_id:
        if selected_id and selected_id != planned_id:
            return False
        selected_id = planned_id
        question["selected_variation_id"] = selected_id
    elif not selected_id and len(compatible) == 1:
        selected_id = str(compatible[0].get("variation_id") or "")
        question["selected_variation_id"] = selected_id
    variation = selected_variation(plan_item, selected_id, question_type)
    if variation is None:
        return False
    effective_variation = deepcopy(variation)
    if plan_item.get("effective_instance_id"):
        effective_variation["givens"] = list(authoritative_givens(plan_item)["givens"])
        effective_variation["base_variation_id"] = selected_id
        effective_variation["effective_instance_id"] = plan_item.get("effective_instance_id")
    inherited = [
        value for value in [
            plan_item.get("source_chunk_id"),
            *(plan_item.get("support_chunk_ids") or []),
        ] if value
    ]
    effective_ids = variation.get("evidence_chunk_ids")
    question["base_selected_variation"] = variation
    question["selected_variation"] = effective_variation
    question["selected_variation_group_id"] = plan_item.get("selected_variation_group_id")
    question["effective_instance_id"] = plan_item.get("effective_instance_id")
    question["effective_evidence_chunk_ids"] = list(dict.fromkeys(map(
        str, effective_ids if effective_ids is not None else inherited
    )))
    # Catalog identity is code-owned. Never trust (or require) the model to
    # reproduce these fields; attach authoritative values after binding.
    for key in (
        "task_id", "task_family_id", "concept_id", "coverage_id",
        "relationship_id", "task_operation", "target", "reasoning_mode",
        "difficulty", "required_givens", "variable_givens",
    ):
        if key in plan_item:
            question[key] = deepcopy(plan_item.get(key))
    return True


def _section_items(section: Any) -> list[dict[str, Any]]:
    """Return the flat question list of a section (FITB unwraps its items)."""
    if isinstance(section, dict):
        return list(section.get("items") or [])
    return list(section or [])


_MCQ_POSITION_SEQUENCE = ("B", "D", "A", "C", "C", "A", "D", "B")

_OPTION_REFERENCE_RE = re.compile(
    r"(?ix)"
    r"(?P<prefix>\b(?:option|choice|answer)\s*(?:label\s*)?[:#-]?\s*|"
    r"(?:الخيار|الاختيار|الإجابة)\s*(?:رقم\s*)?[:#-]?\s*)"
    r"(?P<open>[\(\[]?)(?P<label>[ABCD])(?P<close>[\)\]]?)(?![A-Za-z0-9_])"
)
_BARE_FINAL_ANSWER_LABEL_RE = re.compile(
    r"^(?P<leading>\s*)(?P<label>[ABCD])(?P<separator>\s*[:.)-]\s+)",
    re.IGNORECASE,
)


def _certificate_option_references(value: Any) -> set[str]:
    """Return explicit prose option labels without treating variables as labels."""
    if isinstance(value, str):
        return {
            match.group("label").upper()
            for match in _OPTION_REFERENCE_RE.finditer(value)
        }
    if isinstance(value, dict):
        return set().union(*(
            _certificate_option_references(item) for item in value.values()
        ), set())
    if isinstance(value, list):
        return set().union(*(
            _certificate_option_references(item) for item in value
        ), set())
    return set()


def _remap_certificate_option_reference(value: Any, source: str, target: str) -> Any:
    """Remap only explicit English/Arabic option-label phrases recursively."""
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            label = match.group("label").upper()
            replacement = target if label == source else label
            return (
                f"{match.group('prefix')}{match.group('open')}"
                f"{replacement}{match.group('close')}"
            )
        return _OPTION_REFERENCE_RE.sub(replace, value)
    if isinstance(value, dict):
        return {
            key: _remap_certificate_option_reference(item, source, target)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _remap_certificate_option_reference(item, source, target)
            for item in value
        ]
    return deepcopy(value)


def _remap_structured_certificate(
    certificate: dict[str, Any], source: str, target: str,
) -> dict[str, Any] | None:
    """Remap only option references whose meaning is structurally unambiguous.

    New certificates are required to keep their mathematical explanation
    independent of display letters.  Older checkpoints may start the dedicated
    ``final_answer`` field with ``A:``; that one anchored label is safe to move.
    Bare labels elsewhere are ambiguous mathematical prose and make balancing
    ineligible rather than inviting a string-level rewrite.
    """
    references = _certificate_option_references(certificate)
    if references - {source}:
        return None
    for key, value in certificate.items():
        if key == "final_answer":
            continue
        values = value if isinstance(value, list) else [value]
        if any(
            isinstance(entry, str) and _BARE_FINAL_ANSWER_LABEL_RE.match(entry)
            for entry in values
        ):
            return None
    remapped = _remap_certificate_option_reference(certificate, source, target)
    final_answer = remapped.get("final_answer")
    if isinstance(final_answer, str):
        match = _BARE_FINAL_ANSWER_LABEL_RE.match(final_answer)
        if match:
            if match.group("label").upper() != source:
                return None
            remapped["final_answer"] = _BARE_FINAL_ANSWER_LABEL_RE.sub(
                lambda found: (
                    f"{found.group('leading')}{target}{found.group('separator')}"
                ),
                final_answer,
                count=1,
            )
    remapped["matching_correct_option"] = target
    if source in _certificate_option_references(remapped):
        return None
    return remapped


def _balanced_mcq_candidate(
    item: dict[str, Any], source: str, target: str,
) -> dict[str, Any] | None:
    """Build and verify one atomic MCQ label swap, or decline it safely."""
    candidate = deepcopy(item)
    options = candidate.get("options")
    if not isinstance(options, dict) or source not in options or target not in options:
        return None
    correct_content = deepcopy(options[source])
    certificate = candidate.get("solution_certificate")
    if isinstance(certificate, dict):
        certificate = _remap_structured_certificate(certificate, source, target)
        if certificate is None:
            return None
        candidate["solution_certificate"] = certificate
    options[source], options[target] = options[target], options[source]
    candidate["correct_answer"] = target
    if options.get(target) != correct_content:
        return None
    if isinstance(candidate.get("solution_certificate"), dict) and (
        candidate["solution_certificate"].get("matching_correct_option") != target
    ):
        return None
    return candidate


def balance_mcq_answer_positions(
    questions: dict[str, Any], model_number: int = 1
) -> list[str]:
    """Rebalance concentrated MCQ answer positions deterministically.

    Only option positions and the stored answer letter change; option content is
    preserved exactly. Any certificate option mapping is recomputed at the same
    time so validation never receives content paired with stale metadata. A
    section is left untouched while every answer position is below 50%.
    """
    mcqs = questions.get("mcq") or []
    labels = ("A", "B", "C", "D")
    eligible: list[tuple[int, dict[str, Any]]] = []
    counts = {label: 0 for label in labels}
    for index, item in enumerate(mcqs):
        options = item.get("options")
        current = str(item.get("correct_answer") or "")
        if not isinstance(options, dict) or current not in labels or any(
            label not in options for label in labels
        ):
            continue
        eligible.append((index, item))
        counts[current] += 1

    total = len(eligible)
    if total <= 1 or not any(count * 2 >= total for count in counts.values()):
        return []

    changed_ids: list[str] = []
    offset = max(0, int(model_number) - 1) % len(_MCQ_POSITION_SEQUENCE)
    while max(counts.values()) - min(counts.values()) > 1:
        source = next(label for label in labels if counts[label] == max(counts.values()))
        target = next(label for label in labels if counts[label] == min(counts.values()))
        matching = [
            (index, item) for index, item in eligible
            if item.get("correct_answer") == source
            and _MCQ_POSITION_SEQUENCE[(index + offset) % len(_MCQ_POSITION_SEQUENCE)] == target
        ]
        candidates = matching or [
            pair for pair in eligible if pair[1].get("correct_answer") == source
        ]
        if not candidates:
            break
        index, item = candidates[0]
        balanced = _balanced_mcq_candidate(item, source, target)
        if balanced is None:
            # Correctness is more important than answer-position balance.
            eligible = [pair for pair in eligible if pair[1] is not item]
            if not eligible:
                break
            continue
        item.clear()
        item.update(balanced)
        if item.get("question_id"):
            changed_ids.append(str(item["question_id"]))
        counts[source] -= 1
        counts[target] += 1
    return changed_ids


def _assign_ids(model_number: int, qtype: str, section: Any) -> None:
    """Stamp the planner-derived stable ``question_id`` on every question.

    Independent generation returns one section per slot, so section-local
    counters restart at one and are unsafe.  The Planner slot is the durable
    identity used by validation, repair, checkpoints, and duplicate review;
    derive the public ID from it instead of generation completion order.
    """
    slug = _TYPE_ID_SLUGS.get(qtype, qtype)
    prefix = f"model{model_number}_{slug}_"
    for q in _section_items(section):
        slot_id = str(q.get("slot_id") or "")
        match = re.fullmatch(rf"m{model_number}_{re.escape(qtype)}_(\d+)", slot_id)
        if not match:
            raise ValueError(
                f"Cannot assign a stable question ID: invalid {qtype} slot {slot_id!r}"
            )
        q["question_id"] = f"{prefix}{match.group(1)}"


def _assert_unique_question_ids(questions: dict[str, Any]) -> None:
    """Reject identity corruption before any validator receives the exam."""
    owners: dict[str, str] = {}
    for qtype, section in questions.items():
        for item in _section_items(section):
            qid = str(item.get("question_id") or "")
            slot_id = str(item.get("slot_id") or "")
            if not qid:
                raise ValueError(f"Generated slot {slot_id!r} is missing question_id")
            previous = owners.get(qid)
            if previous is not None:
                raise ValueError(
                    f"Duplicate question_id {qid!r} belongs to slots "
                    f"{previous!r} and {slot_id!r}"
                )
            owners[qid] = slot_id


def _is_duplicate(qtype: str, question: dict[str, Any], seen: set[tuple[str, str]]) -> bool:
    key = (qtype, " ".join(normalize_text(question_text(qtype, question))))
    return key in seen


def _remember_question(
    qtype: str, question: dict[str, Any], seen: set[tuple[str, str]]
) -> None:
    key = (qtype, " ".join(normalize_text(question_text(qtype, question))))
    seen.add(key)


def _content_tokens(qtype: str, question: dict[str, Any]) -> set[str]:
    """Meaningful tokens of a question, for near-duplicate checks.

    MCQ distractors are excluded because they often inflate unrelated overlap,
    but the correct option text is part of the assessed content and is included.
    For reasoning questions the reference answer is a strong signal too.
    """
    actual_type = _infer_question_type(question, qtype)
    parts = [question_text(actual_type, question)]
    if actual_type == "mcq":
        options = question.get("options") or {}
        parts.append(str(options.get(str(question.get("correct_answer") or "")) or ""))
    elif actual_type in {"definition", "why"}:
        parts.append(str(question.get("reference_answer") or ""))
    elif actual_type in {"equation", "word_problem"}:
        parts.extend(str(step) for step in (question.get("solution_steps") or []))
        parts.append(str(question.get("final_answer") or ""))
    elif actual_type == "essay":
        parts.append(str(question.get("reference_answer") or ""))
        parts.extend(str(kp) for kp in (question.get("key_points") or []))
    elif actual_type == "fill_in_the_blank":
        parts.extend(str(a) for a in (question.get("answers") or []))
    tokens: list[str] = []
    for part in parts:
        tokens.extend(normalize_text(part))
    return {tok for tok in tokens if tok not in _STOPWORDS}


def _infer_question_type(question: dict[str, Any], fallback: str = "") -> str:
    """Keep cross-type comparison tied to the item's actual canonical shape."""
    if "options" in question and "correct_answer" in question:
        return "mcq"
    if "statement" in question:
        return "true_false"
    if "term" in question:
        return "definition"
    if "equation" in question:
        return "equation"
    if "final_answer" in question and "solution_steps" in question:
        return "word_problem"
    if "key_points" in question:
        return "essay"
    if "answers" in question:
        return "fill_in_the_blank"
    if "reference_answer" in question:
        return "why"
    return fallback


def _token_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _is_near_duplicate(
    qtype: str, question: dict[str, Any], accepted: list[dict[str, Any]]
) -> bool:
    """True if the question overlaps enough with an already-accepted one."""
    tokens = _content_tokens(qtype, question)
    for other in accepted:
        if _token_overlap(
            tokens, _content_tokens(_infer_question_type(other, qtype), other)
        ) >= _NEAR_DUP_THRESHOLD:
            return True
    return False


def _is_semantic_plan_duplicate(
    slot_id: str,
    plan_by_slot: dict[str, dict[str, Any]],
    accepted: list[dict[str, Any]],
) -> bool:
    """Task identity alone never makes two realized questions duplicates.

    Exact text, content overlap, same-batch comparisons, and the final Duplicate
    Judge evaluate actual question instances. Reusing catalog identity therefore
    cannot create a missing slot by itself.
    """
    return False


# Expected JSON schema per question type, used by structural validation repair.
_SCHEMAS = {
    "mcq": MCQ_SCHEMA,
    "true_false": TRUE_FALSE_SCHEMA,
    "definition": DEFINITION_SCHEMA,
    "why": WHY_SCHEMA,
    "equation": EQUATION_SCHEMA,
    "word_problem": WORD_PROBLEM_SCHEMA,
    "essay": ESSAY_SCHEMA,
}


def _repair_invalid_items(
    qtype: str,
    invalid_raw: list[dict[str, Any]],
    context: str,
    difficulty: str,
    model_number: int,
    language: str = "en",
    max_attempts: int = 2,
    request_budget=None,
    difficulty_policy: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Send rejected raw items + the expected schema back for targeted repair.

    The model fixes ONLY the invalid fields/type/structure; it must not invent a
    new question or alter valid content. Returns the newly-valid normalized items.
    """
    from app.llm.factory import create_generation_client

    if not invalid_raw:
        return [], []
    warnings: list[str] = []
    client = create_generation_client(question_type=qtype)
    if request_budget is None:
        from app.config import GENERATION_PROVIDER_REQUESTS_PER_SLOT
        from app.llm.client import ProviderRequestBudget
        request_budget = ProviderRequestBudget(GENERATION_PROVIDER_REQUESTS_PER_SLOT)
    schema = _SCHEMAS.get(qtype, "")
    items = list(invalid_raw)
    for attempt in range(1, max_attempts + 1):
        system_prompt, user_prompt = build_validation_repair_prompt(
            qtype, items, schema, context, difficulty=difficulty, model_number=model_number,
            language=language,
        )
        from app.online import difficulty_policy as policy
        if difficulty_policy == policy.POLICY:
            system_prompt += policy.AUTHOR_LEAKAGE
        try:
            repair_slot_ids = [
                str(item.get("slot_id"))
                for item in items
                if isinstance(item, dict) and item.get("slot_id")
            ]
            from app.logging_conf import set_llm_attribution
            set_llm_attribution(
                model_number=model_number, stage="generation",
                slot_ids=repair_slot_ids,
                question_ids=[str(item.get("question_id") or "") for item in items if item.get("question_id")],
                task_ids=[str(item.get("task_id") or "") for item in items if item.get("task_id")],
                variation_ids=[str(item.get("selected_variation_id") or "") for item in items if item.get("selected_variation_id")],
                generation_attempt=attempt, operation="structural_generation_repair",
                strategy="repair_invalid_generated_structure",
            )
            raw = request_structured(
                client,
                user_prompt,
                response_model=generation_response_model(qtype, repair_slot_ids),
                schema_name=f"{qtype}_generation_repair",
                agent="generator",
                item_count=len(items),
                expected_ids=repair_slot_ids or None,
                expected_id_field="slot_id" if repair_slot_ids else None,
                local_json=True,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=_generation_output_budget({qtype: len(items)}),
                request_budget=request_budget,
            )
        except Exception as exc:
            logger.exception(
                "Question structure repair failed | type=%s | attempt=%d | slots=%s",
                qtype, attempt, repair_slot_ids,
            )
            warnings.append(f"{qtype} repair attempt {attempt}: {exc}")
            if _deepseek_transport_exhausted(exc):
                break
            continue
        valid, still_invalid = split_valid_invalid(qtype, raw)
        if valid:
            return valid, warnings
        items = still_invalid or items
    warnings.append(f"{qtype}: could not repair {len(items)} invalid item(s)")
    return [], warnings


# --------------------------------------------------------------------------
# Generation (plan-driven, one call per model x question type)
# --------------------------------------------------------------------------
def _generate_type_from_plan(
    qtype: str,
    planned_items: list[dict[str, Any]],
    context: str,
    difficulty: str,
    model_number: int,
    seen: set[tuple[str, str]],
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
    language: str = "en",
    eval_stats: dict[str, Any] | None = None,
    global_plan_by_slot: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate and retry exact stable slots instead of inferring gaps by count."""
    from app.llm.factory import create_generation_client
    from app.online.prompts import build_prompt

    ordered_ids = _slot_ids(planned_items, model_number, qtype)
    normalized_plan: list[dict[str, Any]] = []
    warnings: list[str] = []
    from app.online.assessment_catalog import requires_unsupported_supplied_graph
    for sid, item in zip(ordered_ids, planned_items):
        normalized = {**item, "slot_id": sid}
        resolved = _reassign_supported_variation(normalized, qtype)
        if resolved is None:
            warnings.append(
                f"{qtype}: skipped unsupported supplied-graph assignment for slot {sid} "
                "(no supported alternative)"
            )
            continue
        normalized = {**resolved, "slot_id": sid}
        normalized_plan.append(normalized)
    pending = {item["slot_id"]: item for item in normalized_plan}
    accepted_by_slot: dict[str, dict[str, Any]] = {}
    client = create_generation_client(question_type=qtype)
    from app.config import GENERATION_PROVIDER_REQUESTS_PER_SLOT
    from app.llm.client import ProviderRequestBudget
    request_budget = ProviderRequestBudget(GENERATION_PROVIDER_REQUESTS_PER_SLOT)

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        exhausted_ids = [
            sid for sid in pending if request_budget.remaining(sid) == 0
        ]
        for sid in exhausted_ids:
            warnings.append(
                f"{qtype}: provider request budget exhausted for slot {sid}"
            )
            pending.pop(sid, None)
        remaining_plan = list(pending.values())
        if not remaining_plan:
            break

        system_prompt, user_prompt = build_prompt(
            qtype,
            len(remaining_plan),
            context,
            difficulty=difficulty,
            model_number=model_number,
            planned_items=remaining_plan,
            language=language,
        )

        feedback = _build_feedback(
            qtype, list(accepted_by_slot.values()), seen, within_model, []
        )
        if feedback:
            user_prompt += (
                "\n\n## Context from earlier attempts\n"
                "Below are questions already accepted that you must NOT repeat or "
                "reword. Produce the planned questions that are still missing only.\n"
                f"{feedback}"
            )

        try:
            remaining_ids = list(pending)
            from app.logging_conf import set_llm_attribution
            set_llm_attribution(
                model_number=model_number, stage="generation",
                slot_ids=remaining_ids,
                task_ids=[str(item.get("task_id") or "") for item in remaining_plan],
                variation_ids=[str(item.get("selected_variation_id") or "") for item in remaining_plan],
                generation_attempt=attempt, operation="initial_generation",
                strategy="generate_planned_slots",
            )
            raw_obj = request_structured(
                client,
                user_prompt,
                response_model=generation_response_model(qtype, remaining_ids),
                schema_name=f"{qtype}_questions",
                agent="generator",
                item_count=len(remaining_plan),
                expected_ids=remaining_ids,
                expected_id_field="slot_id",
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=_generation_output_budget({qtype: len(remaining_plan)}),
                request_budget=request_budget,
            )
        except Exception as exc:
            logger.exception(
                "Question generation failed | type=%s | model=%d | attempt=%d | slots=%s",
                qtype, model_number, attempt, remaining_ids,
            )
            warnings.append(
                f"{qtype} attempt {attempt}: LLM returned no valid questions ({exc})"
            )
            if _deepseek_transport_exhausted(exc):
                break
            continue

        # Split valid vs structurally-invalid raw items.
        candidates, invalid_raw = split_valid_invalid(qtype, raw_obj)
        _record_invalid_candidates(eval_stats, model_number, qtype, invalid_raw)
        # Structural fix FIRST: send rejected output + schema back, repair only
        # the broken fields (never regenerate a fresh random question).
        if invalid_raw and len(candidates) < len(remaining_plan):
            plan_by_slot = {item["slot_id"]: item for item in remaining_plan}
            for index, invalid in enumerate(i for i in invalid_raw if isinstance(i, dict)):
                sid = str(invalid.get("slot_id") or "")
                plan_item = plan_by_slot.get(sid) or (
                    remaining_plan[index] if index < len(remaining_plan) else {}
                )
                repaired, repair_warnings = _repair_invalid_items(
                    qtype,
                    [invalid],
                    _isolated_item_context(plan_item),
                    difficulty,
                    model_number,
                    language=language,
                    request_budget=request_budget,
                    **({"difficulty_policy": plan_item["difficulty_policy"]}
                       if plan_item.get("difficulty_policy") else {}),
                )
                warnings.extend(repair_warnings)
                candidates.extend(repaired)

        # Legacy/test clients may omit slot_id; positional assignment is safe only
        # for those unconstrained responses. Production schemas require the IDs.
        for index, q in enumerate(candidates[: len(remaining_plan)]):
            if not q.get("slot_id") and index < len(remaining_plan):
                q["slot_id"] = remaining_plan[index]["slot_id"]

        for q in candidates[: len(remaining_plan)]:
            sid = str(q.get("slot_id") or "")
            if sid not in pending or sid in accepted_by_slot:
                warnings.append(f"{qtype} attempt {attempt}: unknown or repeated slot_id {sid!r}")
                continue
            if not _bind_selected_variation(q, pending[sid], qtype):
                warnings.append(
                    f"{qtype} attempt {attempt}: invalid or incompatible selected variation for slot {sid}"
                )
                record_generation_rejection(
                    eval_stats, model_number, qtype, "invalid_variation", slot_id=sid
                )
                continue
            text = question_text(qtype, q)
            if contains_forbidden_phrase(text, language):
                logger.warning("Rejected (forbidden phrase) | type=%s | text=%r", qtype, text[:120])
                record_generation_rejection(
                    eval_stats, model_number, qtype, "forbidden_content", slot_id=sid
                )
                continue
            if _is_duplicate(qtype, q, seen):
                logger.warning("Rejected (duplicate) | type=%s | text=%r", qtype, text[:120])
                record_generation_rejection(
                    eval_stats, model_number, qtype, "duplicate", slot_id=sid
                )
                continue
            if _is_semantic_plan_duplicate(
                sid, global_plan_by_slot or {},
                [*accepted_by_slot.values(), *within_model],
            ):
                warnings.append(
                    f"{qtype} attempt {attempt}: semantic plan duplicate for slot {sid}"
                )
                record_generation_rejection(
                    eval_stats, model_number, qtype, "semantic_duplicate", slot_id=sid
                )
                continue
            if _is_near_duplicate(
                qtype, q, [*accepted_by_slot.values(), *within_model]
            ):
                logger.warning("Rejected (near-duplicate) | type=%s | text=%r", qtype, text[:120])
                record_generation_rejection(
                    eval_stats, model_number, qtype, "near_duplicate", slot_id=sid
                )
                continue
            _remember_question(qtype, q, seen)
            accepted_by_slot[sid] = q
            record_slot_accepted(eval_stats, model_number, qtype, sid)
            pending.pop(sid, None)
        logger.info(
            "Plan type attempt | type=%s | model=%d | attempt=%d/%d | slots=%d | accepted=%d/%d | pending=%s",
            qtype,
            model_number,
            attempt,
            _MAX_ATTEMPTS,
            len(ordered_ids),
            len(accepted_by_slot),
            len(ordered_ids),
            list(pending),
        )

    if pending:
        warnings.append(
            f"{qtype}: {len(accepted_by_slot)}/{len(ordered_ids)} generated after attempts; "
            f"missing slot IDs: {', '.join(pending)}"
        )
        logger.warning(
            "Plan type incomplete | type=%s | accepted=%d/%d | missing_slots=%s",
            qtype,
            len(accepted_by_slot),
            len(ordered_ids),
            list(pending),
        )
    return [accepted_by_slot[sid] for sid in ordered_ids if sid in accepted_by_slot], warnings


def _clean_fitb_terms(raw: object) -> list[str]:
    """Collect distinct vocabulary answers; reject formulas and numeric results."""
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    terms: list[str] = []
    for t in raw:
        s = str(t).strip()
        key = fitb_comparison_key(s)
        is_formula = bool(
            not is_pure_text_fitb_value(s)
            or len(s) > 80
            or len(s.split()) > 8
            or re.fullmatch(
                r"\s*[+\-]?\d+(?:\.\d+)?(?:\s*[+\-*/^×÷]\s*\d+(?:\.\d+)?)+\s*",
                s,
            )
            or re.fullmatch(
                r"[+\-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*[×x*]\s*10[⁻−\-]?\d+)?(?:\s*\S+)?",
                s,
            )
        )
        if s and not is_formula and key not in seen:
            seen.add(key)
            terms.append(s)
    return terms


def _autofit_word_bank(bank: list[str], count: int) -> list[str]:
    """Deterministically repair a stage-1 term list to exactly count+2 entries.

    Stage-1 output only has to name terms; this fixes size/duplication in code
    so the LLM does not need to be perfect:
    1. de-duplicate (case-insensitive on normalized tokens);
    2. if oversized, keep the first ``count`` terms plus the LAST 2 entries as
       distractors;
    3. if undersized, pad with generic-but-grounded fallback distractors.
    Returns the fixed bank or an empty list when it cannot reach count terms.
    """
    seen: set[tuple[str, ...]] = set()
    unique: list[str] = []
    for term in bank:
        key = tuple(normalize_text(term))
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(term.strip())

    terms = unique[:count]
    rest = unique[count:]
    if len(terms) < count:
        return []
    # Keep exactly two grounded distractors from the model's own extras.
    distractors = rest[-2:]
    return terms + distractors if len(distractors) == 2 else []


def _fitb_errors(
    section: dict[str, Any],
    count: int,
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
    language: str = "en",
) -> list[str]:
    """Validate a generated FITB section against every required invariant."""
    errors: list[str] = []
    word_bank = [str(w).strip() for w in (section.get("word_bank") or []) if str(w).strip()]
    bank_tokens = {fitb_comparison_key(w) for w in word_bank if fitb_comparison_key(w)}
    items = section.get("items") or []
    accepted = list(within_model)

    if len(items) != count:
        errors.append(f"FITB item count {len(items)} != requested {count}")

    used: set[tuple[str, ...]] = set()
    for idx, item in enumerate(items):
        question = str(item.get("question") or "").strip()
        if not question:
            errors.append(f"FITB item {idx + 1}: missing question")
            continue
        answers = [str(a).strip() for a in (item.get("answers") or []) if str(a).strip()]
        if len(answers) != 1:
            errors.append(f"FITB item {idx + 1}: has {len(answers)} answers (must be 1)")
        for a in answers:
            atok = fitb_comparison_key(a)
            if not atok:
                errors.append(f"FITB item {idx + 1}: empty answer")
                continue
            if atok not in bank_tokens:
                errors.append(f"FITB item {idx + 1}: answer '{a}' not in Word Bank")
            used.add(atok)
        if contains_forbidden_phrase(question, language):
            errors.append(f"FITB item {idx + 1}: contains a forbidden phrase")
        if not is_pure_text_fitb_value(question, allow_blank=True):
            errors.append(f"FITB item {idx + 1}: question is not a pure-text single blank")
        item_distractors = _clean_fitb_terms(item.get("distractors"))
        if len(item_distractors) != 2:
            errors.append(f"FITB item {idx + 1}: must have exactly 2 pure-text distractors")
        elif any(fitb_comparison_key(value) in used for value in item_distractors):
            errors.append(f"FITB item {idx + 1}: distractor duplicates an answer")
        for other in accepted:
            if _token_overlap(
                _content_tokens("fill_in_the_blank", item),
                _content_tokens("fill_in_the_blank", other),
            ) >= _NEAR_DUP_THRESHOLD:
                errors.append(f"FITB item {idx + 1}: near-duplicate of an accepted question")
                break

    expected_bank = {
        fitb_comparison_key(value)
        for item in items
        for value in [*(item.get("answers") or []), *(item.get("distractors") or [])]
        if fitb_comparison_key(value)
    }
    if bank_tokens != expected_bank or len(word_bank) != len(items) + 2:
        errors.append("Word Bank must contain every final answer plus exactly two shared distractors")
    return errors


def _synchronize_fitb_shared_bank(items: list[dict[str, Any]]) -> list[str]:
    """Build the student bank from active answers and two shared distractors only."""
    answers = _clean_fitb_terms([
        answer for item in items for answer in (item.get("answers") or [])
    ])
    answer_keys = {fitb_comparison_key(value) for value in answers}
    shared: list[str] = []
    shared_keys: set[str] = set()
    for item in items:
        for value in _clean_fitb_terms(item.get("distractors")):
            key = fitb_comparison_key(value)
            if not key or key in answer_keys or key in shared_keys:
                continue
            shared.append(value)
            shared_keys.add(key)
            if len(shared) == 2:
                break
        if len(shared) == 2:
            break
    if len(answers) != len(items) or len(shared) != 2:
        return []
    # The same two options are section-level metadata. Keeping them on each
    # item preserves the repair/validator wire shape without creating 2N terms.
    for item in items:
        item["distractors"] = list(shared)
    return [*answers, *shared]


def _generate_fitb_items(
    count: int,
    planned_items: list[dict[str, Any]],
    answer_by_slot: dict[str, str],
    context: str,
    selection: dict[str, Any],
    difficulty: str,
    model_number: int,
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
    language: str = "en",
    eval_stats: dict[str, Any] | None = None,
    global_plan_by_slot: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Stage 2: write every blank around its prevalidated per-slot answer."""
    from app.llm.factory import create_generation_client
    from app.online.prompts import build_fitb_items_prompt

    warnings: list[str] = []
    client = create_generation_client(question_type="fill_in_the_blank")
    from app.config import GENERATION_PROVIDER_REQUESTS_PER_SLOT
    from app.llm.client import ProviderRequestBudget
    request_budget = ProviderRequestBudget(GENERATION_PROVIDER_REQUESTS_PER_SLOT)
    ids = _slot_ids(planned_items, model_number, "fill_in_the_blank")
    normalized_plan = [
        {**item, "slot_id": sid} for sid, item in zip(ids, planned_items)
    ]
    pending = {item["slot_id"]: item for item in normalized_plan}
    accepted: dict[str, dict[str, Any]] = {}

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        for sid in [value for value in pending if request_budget.remaining(value) == 0]:
            warnings.append(f"fill_in_the_blank: provider request budget exhausted for slot {sid}")
            pending.pop(sid, None)
        if not pending:
            break
        remaining_plan = list(pending.values())
        system_prompt, user_prompt = build_fitb_items_prompt(
            len(remaining_plan),
            {item["slot_id"]: answer_by_slot[item["slot_id"]] for item in remaining_plan},
            context, difficulty=difficulty,
            model_number=model_number, planned_items=remaining_plan, language=language,
            word_bank=selection["bank"],
        )
        try:
            from app.logging_conf import set_llm_attribution
            set_llm_attribution(
                model_number=model_number, stage="generation",
                slot_ids=list(pending),
                task_ids=[str(item.get("task_id") or "") for item in remaining_plan],
                variation_ids=[str(item.get("selected_variation_id") or "") for item in remaining_plan],
                generation_attempt=attempt, operation="fitb_items",
                strategy="generate_planned_slots",
            )
            raw = request_structured(
                client,
                user_prompt,
                response_model=fitb_items_response_model(list(pending)),
                schema_name="fill_in_the_blank_items",
                agent="generator",
                item_count=len(remaining_plan),
                operation="fitb_items",
                expected_ids=list(pending),
                expected_id_field="slot_id",
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=_generation_output_budget({
                    "fill_in_the_blank": len(remaining_plan)
                }),
                request_budget=request_budget,
            )
        except Exception as exc:
            logger.exception(
                "FITB item generation failed | model=%d | attempt=%d | slots=%s",
                model_number, attempt, list(pending),
            )
            warnings.append(f"fill_in_the_blank items attempt {attempt}: {exc}")
            if _deepseek_transport_exhausted(exc):
                break
            continue
        items_raw = raw.get("items") if isinstance(raw, dict) else None
        items_raw = items_raw if isinstance(items_raw, list) else []
        assembled = []
        for value in items_raw:
            if not isinstance(value, dict):
                continue
            sid = str(value.get("slot_id") or "")
            if sid not in pending:
                continue
            plan = pending[sid]
            assembled.append({
                "slot_id": sid,
                "fitb_entry_id": plan.get("fitb_entry_id"),
                "question": value.get("stem"),
                "answers": [answer_by_slot.get(sid)],
                "distractors": list(selection["distractors"]),
            })
        items = [normalize_fitb_item(i) for i in assembled]
        items = [i for i in items if i is not None]
        rejected_count = len(items_raw) - len(items)
        if rejected_count:
            invalid_fitb = [
                item for item in assembled if normalize_fitb_item(item) is None
            ]
            _record_invalid_candidates(
                eval_stats, model_number, "fill_in_the_blank", invalid_fitb
            )

        for item in items[: len(remaining_plan)]:
            sid = str(item.get("slot_id") or "")
            if sid not in pending:
                warnings.append(
                    f"fill_in_the_blank attempt {attempt}: unknown or repeated slot_id {sid!r}"
                )
                continue
            expected_answer = answer_by_slot.get(sid)
            if _is_semantic_plan_duplicate(
                sid, global_plan_by_slot or {}, [*within_model, *accepted.values()]
            ):
                warnings.append(
                    f"fill_in_the_blank attempt {attempt}: semantic plan duplicate for slot {sid}"
                )
                record_generation_rejection(
                    eval_stats, model_number, "fill_in_the_blank", "semantic_duplicate",
                    slot_id=sid,
                )
                continue
            # Candidate validation is slot-local. The complete shared bank is
            # assembled and checked after every accepted item is available.
            word_bank = [expected_answer, *selection["distractors"]]
            errors = _fitb_errors(
                {"word_bank": list(word_bank), "items": [item]},
                1,
                [*within_model, *accepted.values()],
                [],
                language=language,
            )
            content_errors = [
                error for error in errors
                if "count" not in error and "distractors" not in error
            ]
            if content_errors:
                detail = " ".join(content_errors)
                reason = (
                    "forbidden_content" if "forbidden phrase" in detail
                    else "near_duplicate" if "near-duplicate" in detail
                    else "invalid_structure"
                )
                record_generation_rejection(
                    eval_stats, model_number, "fill_in_the_blank", reason,
                    slot_id=sid,
                )
                warnings.append(
                    f"fill_in_the_blank attempt {attempt}: slot {sid} rejected ({reason})"
                )
                continue
            accepted[sid] = item
            pending.pop(sid, None)
            record_slot_accepted(
                eval_stats, model_number, "fill_in_the_blank", sid
            )

    if pending:
        warnings.append(
            "fill_in_the_blank: "
            f"{len(accepted)}/{len(ids)} generated after attempts; missing slot IDs: "
            f"{', '.join(pending)}"
        )
    return [accepted[sid] for sid in ids if sid in accepted], warnings


def _generate_fitb_type(
    count: int,
    planned_items: list[dict[str, Any]],
    context: str,
    difficulty: str,
    model_number: int,
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
    language: str = "en",
    eval_stats: dict[str, Any] | None = None,
    global_plan_by_slot: dict[str, dict[str, Any]] | None = None,
    selection: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Generate stems around authoritative catalog-bank answers."""
    if not selection:
        return None, ["fill_in_the_blank: insufficient eligible catalog terms for the shared Word Bank"]
    normalized_plan = [
        {**item, "slot_id": sid}
        for sid, item in zip(
            _slot_ids(planned_items, model_number, "fill_in_the_blank"), planned_items
        )
    ]
    warnings: list[str] = []
    answer_by_slot = {
        str(item["slot_id"]): str(item.get("fitb_answer") or "").strip()
        for item in normalized_plan
        if str(item.get("fitb_answer") or "").strip()
        and item.get("fitb_entry_id")
    }
    valid_answers = _clean_fitb_terms(list(answer_by_slot.values()))
    if len(valid_answers) != len(normalized_plan) or len({
        fitb_comparison_key(value) for value in valid_answers
    }) != len(valid_answers):
        warnings.append("fill_in_the_blank: selected catalog entries have invalid or duplicate answers")
        return None, warnings

    answer_plans = [
        item for item in normalized_plan
        if str(item.get("slot_id") or "") in answer_by_slot
    ]
    bank_keys = {fitb_comparison_key(term) for term in selection["bank"]}
    if any(fitb_comparison_key(answer) not in bank_keys for answer in valid_answers):
        return None, ["fill_in_the_blank: assigned answer is missing from the shared Word Bank"]
    items, item_warnings = _generate_fitb_items(
        len(answer_plans), answer_plans, answer_by_slot, context, selection, difficulty,
        model_number, within_model, previous_exams,
        language=language, eval_stats=eval_stats,
        global_plan_by_slot=global_plan_by_slot,
    )
    warnings.extend(item_warnings)
    if not items:
        warnings.append("fill_in_the_blank: no valid items generated")
        return {"word_bank": [], "items": []}, warnings
    return {"word_bank": selection["bank"], "items": items, "_fitb_selection": selection}, warnings


def _generate_obj_bundle(
    planned: dict[str, list[dict[str, Any]]],
    context: str,
    difficulty: str,
    model_number: int,
    within_model: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    previous_exams: list[dict[str, Any]],
    language: str = "en",
    eval_stats: dict[str, Any] | None = None,
    global_plan_by_slot: dict[str, dict[str, Any]] | None = None,
    mcq_task_replacer: Callable[[str, dict[str, Any], str], dict[str, Any] | None] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Generate MCQ and True/False together while tracking exact pending slots."""
    from app.llm.factory import create_generation_client
    from app.online.prompts import build_obj_bundled_prompt

    warnings: list[str] = []
    # Both members of this shared provider lane are explicitly Luna-routed.
    client = create_generation_client(question_type="mcq")
    from app.config import GENERATION_PROVIDER_REQUESTS_PER_SLOT
    from app.llm.client import ProviderRequestBudget
    from app.online.assessment_catalog import requires_unsupported_supplied_graph
    request_budget = ProviderRequestBudget(GENERATION_PROVIDER_REQUESTS_PER_SLOT)
    normalized: dict[str, list[dict[str, Any]]] = {}
    pending: dict[str, dict[str, dict[str, Any]]] = {}
    accepted: dict[str, dict[str, dict[str, Any]]] = {}
    tf_balance_fallback: dict[str, dict[str, Any]] = {}
    for qtype in ("mcq", "true_false"):
        items = planned.get(qtype) or []
        ids = _slot_ids(items, model_number, qtype)
        normalized[qtype] = []
        for sid, item in zip(ids, items):
            normalized_item = {**item, "slot_id": sid}
            resolved_item = _reassign_supported_variation(normalized_item, qtype)
            if resolved_item is None:
                warnings.append(
                    f"{qtype}: skipped unsupported supplied-graph assignment for slot {sid} "
                    "(no supported alternative)"
                )
                continue
            normalized[qtype].append({**resolved_item, "slot_id": sid})
        pending[qtype] = {item["slot_id"]: item for item in normalized[qtype]}
        accepted[qtype] = {}

    def incomplete() -> bool:
        return any(pending[qtype] for qtype in ("mcq", "true_false"))

    def polarity_feedback(attempt_number: int) -> str:
        rows = [
            f"- slot_id={sid}: required_answer_polarity="
            f"{item.get('required_answer_polarity')}"
            for sid, item in pending["true_false"].items()
            if item.get("required_answer_polarity") in {"True", "False"}
        ]
        if not rows:
            return ""
        retry = (
            "A previous candidate was rejected because its actual/declared polarity did not "
            "match this requirement. Construct new mathematics and verify it; do not merely "
            "change the answer label.\n"
            if attempt_number > 1 else ""
        )
        return (
            "\n## Required True/False polarity\n"
            + retry + "\n".join(rows) + "\n"
        )

    attempt = 0
    while incomplete() and attempt < _MAX_ATTEMPTS:
        attempt += 1
        for qtype in ("mcq", "true_false"):
            for sid in [
                value for value in pending[qtype]
                if request_budget.remaining(value) == 0
            ]:
                warnings.append(f"{qtype}: provider request budget exhausted for slot {sid}")
                pending[qtype].pop(sid, None)
        if not incomplete():
            break
        rem_planned = {q: list(pending[q].values()) for q in ("mcq", "true_false")}
        bundle_max_tokens = _generation_output_budget({
            qtype: len(values) for qtype, values in rem_planned.items()
        })
        feedback = _build_bundle_feedback(
            list(accepted["mcq"].values()),
            list(accepted["true_false"].values()),
            None,
            within_model,
            [],
        )
        feedback += polarity_feedback(attempt)
        system_prompt, user_prompt = build_obj_bundled_prompt(
            rem_planned, context, difficulty=difficulty,
            model_number=model_number, feedback=feedback, language=language,
        )
        try:
            expected_ids = [*pending["mcq"], *pending["true_false"]]
            from app.logging_conf import set_llm_attribution
            set_llm_attribution(
                model_number=model_number, stage="generation", slot_ids=expected_ids,
                task_ids=[str(item.get("task_id") or "") for values in rem_planned.values() for item in values],
                variation_ids=[str(item.get("selected_variation_id") or "") for values in rem_planned.values() for item in values],
                generation_attempt=attempt, operation="objective_bundle",
                strategy="generate_planned_slots",
            )
            raw = request_structured(
                client,
                user_prompt,
                response_model=objective_bundle_response_model(
                    list(pending["mcq"]), list(pending["true_false"])
                ),
                schema_name="mcq_true_false_bundle",
                agent="generator",
                item_count=len(expected_ids),
                expected_ids=expected_ids,
                expected_id_field="slot_id",
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=bundle_max_tokens,
                request_budget=request_budget,
            )
        except Exception as exc:
            logger.exception(
                "Objective bundle generation failed | model=%d | attempt=%d | slots=%s",
                model_number, attempt, expected_ids,
            )
            warnings.append(f"obj bundle attempt {attempt}: {exc}")
            if _deepseek_transport_exhausted(exc):
                break
            continue
        if not isinstance(raw, dict):
            warnings.append(f"obj bundle attempt {attempt}: non-object response")
            continue

        for qtype in ("mcq", "true_false"):
            if not pending[qtype]:
                continue
            section_raw = raw.get(qtype) if isinstance(raw, dict) else None
            if qtype == "mcq" and isinstance(section_raw, dict):
                for unsuitable in section_raw.get("unsuitable_tasks") or []:
                    sid = str((unsuitable or {}).get("slot_id") or "")
                    reason = str((unsuitable or {}).get("reason") or "")
                    current_plan = pending["mcq"].get(sid)
                    if current_plan is None:
                        warnings.append(
                            f"obj bundle mcq attempt {attempt}: unsuitable result for unknown slot {sid!r}"
                        )
                        continue
                    replacement = (
                        mcq_task_replacer(sid, current_plan, reason)
                        if mcq_task_replacer is not None else None
                    )
                    if replacement is None:
                        warnings.append(
                            f"mcq_task_unsuitable: no compatible replacement for slot {sid}: {reason}"
                        )
                        continue
                    pending["mcq"][sid] = replacement
                    normalized["mcq"] = [
                        replacement if str(item.get("slot_id") or "") == sid else item
                        for item in normalized["mcq"]
                    ]
                    if global_plan_by_slot is not None:
                        global_plan_by_slot[sid] = replacement
                    warnings.append(
                        f"mcq_task_unsuitable: reassigned slot {sid} from task "
                        f"{current_plan.get('task_id')} to {replacement.get('task_id')}"
                    )
            candidates, invalid_raw = split_valid_invalid(qtype, section_raw)
            _record_invalid_candidates(eval_stats, model_number, qtype, invalid_raw)
            remaining_items = list(pending[qtype].values())
            if invalid_raw and len(candidates) < len(pending[qtype]):
                plan_by_slot = {item["slot_id"]: item for item in remaining_items}
                for index, invalid in enumerate(i for i in invalid_raw if isinstance(i, dict)):
                    sid = str(invalid.get("slot_id") or "")
                    plan_item = plan_by_slot.get(sid) or (
                        remaining_items[index] if index < len(remaining_items) else {}
                    )
                    repaired, rwarn = _repair_invalid_items(
                        qtype, [invalid], _isolated_item_context(plan_item),
                        difficulty, model_number, language=language,
                        request_budget=request_budget,
                        **({"difficulty_policy": plan_item["difficulty_policy"]}
                           if plan_item.get("difficulty_policy") else {}),
                    )
                    warnings.extend(rwarn)
                    candidates.extend(repaired)
            for index, q in enumerate(candidates[: len(remaining_items)]):
                if not q.get("slot_id") and index < len(remaining_items):
                    q["slot_id"] = remaining_items[index]["slot_id"]
            for q in candidates[: len(remaining_items)]:
                sid = str(q.get("slot_id") or "")
                if sid not in pending[qtype]:
                    warnings.append(
                        f"obj bundle {qtype} attempt {attempt}: unknown slot_id {sid!r}"
                    )
                    continue
                if not _bind_selected_variation(q, pending[qtype][sid], qtype):
                    warnings.append(
                        f"obj bundle {qtype} attempt {attempt}: invalid or incompatible "
                        f"selected variation for slot {sid}"
                    )
                    record_generation_rejection(
                        eval_stats, model_number, qtype, "invalid_variation", slot_id=sid,
                    )
                    continue
                if qtype == "true_false":
                    required = str(pending[qtype][sid].get("required_answer_polarity") or "")
                    actual_value = q.get("answer")
                    actual = (
                        "True" if actual_value is True else
                        "False" if actual_value is False else str(actual_value or "")
                    )
                    if required and actual.casefold() != required.casefold():
                        warnings.append(
                            f"obj bundle true_false attempt {attempt}: slot {sid} "
                            f"returned {actual!r}; required deterministic polarity {required}"
                        )
                        record_generation_rejection(
                            eval_stats, model_number, qtype,
                            "required_polarity_mismatch", slot_id=sid,
                        )
                        continue
                already_accepted = [
                    *accepted["mcq"].values(),
                    *accepted["true_false"].values(),
                    *within_model,
                ]
                if _is_semantic_plan_duplicate(
                    sid, global_plan_by_slot or {}, already_accepted
                ):
                    warnings.append(
                        f"obj bundle {qtype} attempt {attempt}: semantic plan duplicate for slot {sid}"
                    )
                    record_generation_rejection(
                        eval_stats, model_number, qtype, "semantic_duplicate", slot_id=sid,
                    )
                    continue
                if _filter_one(
                    qtype, q, already_accepted,
                    seen, warnings, attempt, language, eval_stats, model_number,
                ):
                    accepted[qtype][sid] = q
                    pending[qtype].pop(sid, None)

        tf_total = len(normalized["true_false"])
        if not pending["true_false"] and tf_total >= 4:
            true_ids = [sid for sid, item in accepted["true_false"].items() if item.get("answer") is True]
            false_ids = [sid for sid, item in accepted["true_false"].items() if item.get("answer") is False]
            minimum_each = 2
            minority_ids, majority_ids = (
                (true_ids, false_ids) if len(true_ids) < len(false_ids) else (false_ids, true_ids)
            )
            needed = max(0, minimum_each - len(minority_ids))
            plan_by_id = {item["slot_id"]: item for item in normalized["true_false"]}
            for sid in majority_ids[-needed:] if needed else []:
                removed = accepted["true_false"].pop(sid, None)
                if removed is not None:
                    tf_balance_fallback[sid] = removed
                pending["true_false"][sid] = plan_by_id[sid]
            if needed:
                warnings.append(
                    f"obj bundle attempt {attempt}: retrying {needed} True/False slot(s) "
                    "to avoid a one-sided answer pattern"
                )

        warnings.append(
            f"obj bundle attempt {attempt}: mcq {len(accepted['mcq'])}/{len(normalized['mcq'])} | "
            f"tf {len(accepted['true_false'])}/{len(normalized['true_false'])}"
        )

    # Completeness wins if all bounded attempts produced the same polarity.
    # Keep the best previously valid statement rather than silently shrinking
    # the exam; the validation report still exposes the weaker balance.
    for sid in list(pending["true_false"]):
        fallback = tf_balance_fallback.get(sid)
        if fallback is not None:
            accepted["true_false"][sid] = fallback
            pending["true_false"].pop(sid, None)
            warnings.append(
                f"obj bundle: retained valid True/False slot {sid} after balance retries"
            )

    if incomplete():
        missing = [sid for values in pending.values() for sid in values]
        warnings.append(f"obj bundle missing slot IDs after attempts: {', '.join(missing)}")
    return {
        qtype: [
            accepted[qtype][item["slot_id"]]
            for item in normalized[qtype]
            if item["slot_id"] in accepted[qtype]
        ]
        for qtype in ("mcq", "true_false")
    }, warnings


def _filter_one(
    qtype: str,
    q: dict[str, Any],
    accepted: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    warnings: list[str],
    attempt: int,
    language: str = "en",
    eval_stats: dict[str, Any] | None = None,
    model_number: int = 0,
) -> bool:
    """Accept a question iff it passes forbid/dup/near-dup checks."""
    text = question_text(qtype, q)
    if contains_forbidden_phrase(text, language):
        warnings.append(f"obj bundle {qtype} attempt {attempt}: forbidden phrase")
        record_generation_rejection(
            eval_stats, model_number, qtype, "forbidden_content",
            slot_id=str(q.get("slot_id") or "") or None,
        )
        return False
    if _is_duplicate(qtype, q, seen):
        warnings.append(f"obj bundle {qtype} attempt {attempt}: duplicate")
        record_generation_rejection(
            eval_stats, model_number, qtype, "duplicate",
            slot_id=str(q.get("slot_id") or "") or None,
        )
        return False
    if _is_near_duplicate(qtype, q, accepted):
        warnings.append(f"obj bundle {qtype} attempt {attempt}: near-duplicate")
        record_generation_rejection(
            eval_stats, model_number, qtype, "near_duplicate",
            slot_id=str(q.get("slot_id") or "") or None,
        )
        return False
    _remember_question(qtype, q, seen)
    record_slot_accepted(
        eval_stats, model_number, qtype, str(q.get("slot_id") or "")
    )
    return True


def _build_bundle_feedback(
    acc_mcq: list[dict[str, Any]],
    acc_tf: list[dict[str, Any]],
    fitb: dict[str, Any] | None,
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
) -> str:
    """List accepted objective questions so a retry only fills the gap."""
    parts: list[str] = []
    accepted = list(within_model)
    if acc_mcq:
        lines = "\n".join(f"- {question_text('mcq', q)}" for q in acc_mcq)
        parts.append("Already-accepted MCQ (do NOT repeat or reword these):\n" + lines)
    if acc_tf:
        lines = "\n".join(f"- {question_text('true_false', q)}" for q in acc_tf)
        parts.append("Already-accepted True/False (do NOT repeat or reword these):\n" + lines)
        true_count = sum(item.get("answer") == "True" for item in acc_tf)
        false_count = sum(item.get("answer") == "False" for item in acc_tf)
        if true_count > false_count:
            parts.append("The remaining True/False statement must be a source-grounded FALSE statement.")
        elif false_count > true_count:
            parts.append("The remaining True/False statement must be a source-grounded TRUE statement.")
    if fitb is not None:
        lines = "\n".join(f"- {question_text('fill_in_the_blank', q)}" for q in fitb.get("items") or [])
        parts.append("Fill-in-the-Blank already done (do NOT regenerate it):\n" + lines)
    if accepted:
        lines = "\n".join(f"- {question_text('mcq', q)}" for q in accepted if question_text('mcq', q))
        parts.append(
            "Other already-accepted questions across the exam (do NOT test the same "
            "concept):\n" + lines
        )
    if not parts:
        return ""
    return (
        "\n## Already-generated questions (only fill what is still missing; do not "
        "regenerate these)\n" + "\n\n".join(parts) + "\n\n"
    )


def _section_count(qtype: str, section: Any) -> int:
    """Number of questions in a section (FITB counts its items)."""
    if qtype == "fill_in_the_blank":
        return len((section or {}).get("items") or []) if isinstance(section, dict) else 0
    return len(section) if isinstance(section, list) else 0


def _repair_planned_for(
    qtype: str,
    missing: int,
    plan_items: dict[str, list[dict[str, Any]]],
    context: str,
) -> list[dict[str, Any]]:
    """Return ``missing`` grounded plan items for a repair.

    Reuses the original plan concepts for the type when available. If the plan has
    none, we never send a blank concept: the fallback is a grounded topic derived
    from the selected context so the repair stays grounded in the source.
    """
    items = [dict(i) for i in (plan_items.get(qtype) or [])]
    if not items:
        first_line = next(
            (ln.strip() for ln in str(context).splitlines() if ln.strip()), "Selected source content"
        )
        items = [
            {"topic": first_line[:120], "concept_to_test": "a key idea from the selected source"}
            for _ in range(missing)
        ]
    return items[:missing] if len(items) >= missing else items


def _remove_extras(qtype: str, section: Any, extras: int, warnings: list[str]) -> Any:
    """Remove exactly ``extras`` items from the end; valid items stay untouched."""
    if qtype == "fill_in_the_blank" and isinstance(section, dict):
        section = dict(section)
        items = list(section.get("items") or [])[: -extras] if extras else section.get("items") or []
        section["items"] = items
    elif isinstance(section, list):
        section = section[:-extras] if extras else section
    warnings.append(f"{qtype}: removed {extras} extra question(s) (trimmed to target).")
    return section


def _repair_shortfalls(
    questions: dict[str, Any],
    tasks: list[tuple[str, int]],
    plan_items: dict[str, list[dict[str, Any]]],
    context: str,
    difficulty: str,
    model_number: int,
    seen: set[tuple[str, str]],
    within_model: list[dict[str, Any]],
    previous_questions: list[dict[str, Any]],
    language: str = "en",
    max_passes: int = 2,
    appended_by_type: dict[str, int] | None = None,
    eval_stats: dict[str, Any] | None = None,
    retrieved_chunks: list[dict[str, Any]] | None = None,
    mcq_task_replacer: Callable[[str, dict[str, Any], str], dict[str, Any] | None] | None = None,
    fitb_entry_replacer: Callable[[str, dict[str, Any], str], dict[str, Any] | None] | None = None,
) -> list[str]:
    """Retry only the exact planned slot IDs that are still absent."""
    warnings: list[str] = []
    target = {qtype: count for qtype, count in tasks}
    normalized_plan: dict[str, list[dict[str, Any]]] = {}
    for qtype, count in tasks:
        original = [dict(item) for item in (plan_items.get(qtype) or [])]
        ids = _slot_ids(original, model_number, qtype)
        normalized_plan[qtype] = [
            {**item, "slot_id": sid} for sid, item in zip(ids, original[:count])
        ]
        existing = _section_items(questions.get(qtype))
        for index, item in enumerate(existing):
            if not item.get("slot_id") and index < len(ids):
                item["slot_id"] = ids[index]

    def missing_for(qtype: str) -> list[dict[str, Any]]:
        present = {
            str(item.get("slot_id"))
            for item in _section_items(questions.get(qtype))
            if item.get("slot_id")
        }
        return [
            item for item in normalized_plan.get(qtype, [])
            if item["slot_id"] not in present
        ]

    global_plan_by_slot = {
        str(item.get("slot_id")): item
        for values in normalized_plan.values()
        for item in values
        if item.get("slot_id")
    }

    def slot_context(items: list[dict[str, Any]]) -> str:
        return _context_for_items(items, retrieved_chunks or [], context)

    for _pass in range(max_passes):
        # --- Remove extras first (cheap, immediate) ---
        for qtype in list(questions.keys()):
            want = target.get(qtype, 0)
            got = _section_count(qtype, questions[qtype])
            extras = got - want
            if extras > 0:
                questions[qtype] = _remove_extras(qtype, questions[qtype], extras, warnings)
                within_model[:] = _reindex_within(questions)

        missing = {
            qtype: missing_for(qtype)
            for qtype, want in target.items()
            if want > 0
        }
        missing = {qtype: items for qtype, items in missing.items() if items}
        if not missing:
            break

        # Recovery keeps the same single-slot provider contract as initial
        # generation. A missing sibling must never make another slot part of a
        # bundled retry or expose it to regeneration.
        for q, planned_items in missing.items():
            for planned_item in planned_items:
                one = [planned_item]
                if q in {"mcq", "true_false"}:
                    bundle, twarn = _generate_obj_bundle(
                        {q: one}, slot_context(one), difficulty, model_number,
                        within_model, seen, previous_questions, language=language,
                        eval_stats=eval_stats, global_plan_by_slot=global_plan_by_slot,
                        mcq_task_replacer=mcq_task_replacer,
                    )
                    section = bundle.get(q)
                elif q == "fill_in_the_blank":
                    section, twarn = _generate_fitb_type(
                        1, one, slot_context(one), difficulty, model_number,
                        within_model, previous_questions, language=language,
                        eval_stats=eval_stats, global_plan_by_slot=global_plan_by_slot,
                        selection=(questions.get(q) or {}).get("_fitb_selection"),
                    )
                else:
                    section, twarn = _generate_type_from_plan(
                        q, one, slot_context(one), difficulty, model_number,
                        seen, within_model, previous_questions, language=language,
                        eval_stats=eval_stats, global_plan_by_slot=global_plan_by_slot,
                    )
                warnings.extend(twarn)
                items = _section_items(section)
                if len(items) != 1:
                    warnings.append(
                        f"{q}: single-slot recovery for {planned_item['slot_id']} "
                        f"returned {len(items)} questions; rejected"
                    )
                    continue
                items[0]["slot_id"] = planned_item["slot_id"]
                before = _section_count(q, questions.get(q))
                questions[q] = _append_section(questions.get(q), q, section)
                if appended_by_type is not None:
                    appended_by_type[q] = appended_by_type.get(q, 0) + max(
                        _section_count(q, questions[q]) - before, 0
                    )
                within_model[:] = _reindex_within(questions)

    # Exhausted FITB stem repair is slot-local. Replace only the still-missing
    # entry, then give that replacement the normal bounded FITB generation.
    remaining_fitb = missing_for("fill_in_the_blank")
    if remaining_fitb and fitb_entry_replacer is not None:
        valid_items = list(_section_items(questions.get("fill_in_the_blank")))
        for failed_plan in remaining_fitb:
            sid = str(failed_plan.get("slot_id") or "")
            replacement = fitb_entry_replacer(
                sid,
                failed_plan,
                "Assigned FITB entry exhausted bounded stem generation with invalid_structure",
            )
            if replacement is None:
                continue
            normalized_plan["fill_in_the_blank"] = [
                replacement if str(item.get("slot_id") or "") == sid else item
                for item in normalized_plan.get("fill_in_the_blank", [])
            ]
            global_plan_by_slot[sid] = replacement
            current_selection = (questions.get("fill_in_the_blank") or {}).get("_fitb_selection")
            selection = select_bank(
                [item.get("fitb_answer") for item in normalized_plan["fill_in_the_blank"]],
                current_selection["reserve"], current_selection,
            ) if current_selection else None
            section, twarn = _generate_fitb_type(
                1, [replacement], slot_context([replacement]), difficulty, model_number,
                [*within_model, *valid_items], previous_questions, language=language,
                eval_stats=eval_stats, global_plan_by_slot=global_plan_by_slot, selection=selection,
            )
            warnings.extend(twarn)
            if section and _section_items(section):
                questions["fill_in_the_blank"] = _append_section(
                    questions.get("fill_in_the_blank"), "fill_in_the_blank", section
                )
                valid_items = list(_section_items(questions["fill_in_the_blank"]))
                within_model[:] = _reindex_within(questions)

    for qtype, want in target.items():
        present = {
            str(item.get("slot_id"))
            for item in _section_items(questions.get(qtype))
            if item.get("slot_id")
        }
        missing_ids = [
            f"m{model_number}_{qtype}_{index}"
            for index in range(1, want + 1)
            if f"m{model_number}_{qtype}_{index}" not in present
        ]
        if missing_ids:
            warnings.append(
                f"{qtype}: still short ({want - len(missing_ids)}/{want}) after repair; "
                f"missing slot IDs: {', '.join(missing_ids)}"
            )
    return warnings


def _append_section(existing: Any, qtype: str, new_section: Any) -> Any:
    """Concatenate a newly generated objective section onto the existing one."""
    if qtype == "fill_in_the_blank":
        old = existing if isinstance(existing, dict) else {"word_bank": [], "items": []}
        items = list(old.get("items") or []) + list((new_section or {}).get("items") or [])
        selection = (new_section or {}).get("_fitb_selection") or old.get("_fitb_selection")
        if selection:
            return {"word_bank": selection["bank"], "items": items, "_fitb_selection": selection}
        return {"word_bank": _synchronize_fitb_shared_bank(items), "items": items}
    return list(existing or []) + list(new_section or [])


def _reindex_within(questions: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild the flattened within-model list from the current sections."""
    acc: list[dict[str, Any]] = []
    for qtype, section in questions.items():
        if qtype == "fill_in_the_blank":
            acc.extend((section or {}).get("items") or [])
        else:
            acc.extend(section or [])
    return acc


def _build_feedback(
    qtype: str,
    accumulated: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    within_model: list[dict[str, Any]],
    previous_exams: list[dict[str, Any]],
) -> str | None:
    """Describe accepted questions for the retry so the model only fills the gap."""
    parts: list[str] = []
    accepted = [*accumulated, *within_model]
    if accepted:
        lines = "\n".join(
            f"- {question_text(qtype, q)}" for q in accepted if question_text(qtype, q)
        )
        parts.append(
            "These questions were already accepted in this exam. "
            f"Do NOT repeat or reword them:\n{lines}"
        )
    return "\n\n".join(parts) if parts else None


# --------------------------------------------------------------------------
# Node: generate every exam model (one call per model x type)
# --------------------------------------------------------------------------
def _generate_exams_node_impl(state: dict[str, Any]) -> dict[str, Any]:
    """Generate each model from grounded plans while retaining slot identity."""

    document_id = state.get("document_id")
    tasks = state.get("tasks") or []
    num_models = state.get("num_models") or 1
    difficulty = state.get("difficulty") or "mix"
    context = state.get("context") or ""
    language = state.get("document_language") or "en"
    plans = state.get("plans") or []
    assessment_profile = state.get("assessment_profile") or {}
    planning_issues = state.get("planning_issues") or []
    retrieved_chunks = state.get("retrieved_chunks") or []
    catalog = state.get("assessment_catalog") or {}
    warnings: list[str] = list(state.get("warnings") or [])
    eval_stats = state.get("eval_stats")

    from app.online.planner import plan_structure_errors, validate_plans
    from app.online.assessment_catalog import validate_plan_catalog_bindings
    planning_gate_errors = [
        *(state.get("plan_errors") or []),
        *plan_structure_errors(plans, tasks, int(num_models), planning_issues),
    ]
    if not planning_gate_errors:
        planning_gate_errors.extend(validate_plans(
            plans, tasks, int(num_models),
            {
                str(chunk.get("child_id")) for chunk in retrieved_chunks
                if chunk.get("child_id")
            } or None,
            difficulty, assessment_profile, planning_issues,
        ))
    if catalog:
        planning_gate_errors.extend(validate_plan_catalog_bindings(
            catalog, plans, {
                str(chunk.get("child_id")) for chunk in retrieved_chunks
                if chunk.get("child_id")
            } or None,
        ))
    if planning_gate_errors:
        raise RuntimeError(
            "Generator refused an invalid reviewed plan: "
            + "; ".join(dict.fromkeys(str(error) for error in planning_gate_errors))
        )

    if planning_issues:
        if tasks and not any(items for model in plans for items in model["items"].values()):
            counts = ", ".join(f"{count} {qtype.replace('_', ' ')}" for qtype, count in tasks)
            raise UnsupportedExamRequestError(
                f"The selected material has no eligible tasks for any requested question type ({counts} per model)."
            )
        warnings.extend(
            f"Selected material supports {issue['supported_count']} of {issue['requested_count']} "
            f"requested {issue['question_type']} questions per model. {issue.get('reason') or ''}"
            for issue in planning_issues
        )

    generated_exams: list[dict[str, Any]] = deepcopy(state.get("generated_exams") or [])
    generated_by_model = {
        int(exam.get("model_number") or 0): exam for exam in generated_exams
    }
    seen: set[tuple[str, str]] = set()
    previous_questions: list[dict[str, Any]] = []
    mcq_task_reassignments: list[dict[str, Any]] = list(
        state.get("mcq_task_reassignments") or []
    )
    fitb_recovery_history: list[dict[str, Any]] = list(
        state.get("fitb_recovery_history") or []
    )

    t0 = time.perf_counter()
    active_model_numbers = list(
        state.get("_active_generation_models") or range(1, num_models + 1)
    )
    all_plan_items = {
        str(item.get("slot_id") or ""): item
        for model_plan in plans
        for values in (model_plan.get("items") or {}).values()
        for item in values or []
        if item.get("slot_id")
    }
    for model_number in active_model_numbers:
        plan = plans[model_number - 1] if model_number - 1 < len(plans) else None
        raw_plan_items = (plan or {}).get("items") or {}
        plan_items = _attach_reuse_context({
            qtype: _generation_plan_items(
                list(items or []), qtype, retrieved_chunks, assessment_profile
            )
            for qtype, items in raw_plan_items.items()
        }, all_plan_items)
        global_plan_by_slot = {
            str(item.get("slot_id")): item
            for values in plan_items.values()
            for item in values
            if item.get("slot_id")
        }
        durable_exam = generated_by_model.get(model_number) or {}
        model_warnings: list[str] = list(durable_exam.get("warnings") or [])
        questions: dict[str, Any] = deepcopy(durable_exam.get("questions") or {})
        within_model: list[dict[str, Any]] = [
            item for section in questions.values() for item in _section_items(section)
        ]
        durable_slots = {
            str(item.get("slot_id") or "") for item in within_model if item.get("slot_id")
        }
        for durable_qtype, durable_section in questions.items():
            for durable_item in _section_items(durable_section):
                _remember_question(durable_qtype, durable_item, seen)
                previous_questions.append(deepcopy(durable_item))

        def persist_generation_checkpoint() -> None:
            audit = state.get("audit_callback")
            if not audit:
                return
            checkpoint_exam = {
                "model_number": model_number,
                "questions": deepcopy(questions),
                "warnings": list(model_warnings),
            }
            checkpoint_exams = [
                deepcopy(exam) for exam in generated_exams
                if int(exam.get("model_number") or 0) != model_number
            ] + [checkpoint_exam]
            audit("generation", "generation_checkpoint", {
                "checkpoint_state": {
                    "generated_exams": checkpoint_exams,
                    "plans": deepcopy(plans),
                    "mcq_task_reassignments": deepcopy(mcq_task_reassignments),
                    "fitb_recovery_history": deepcopy(fitb_recovery_history),
                }
            })
        unsuitable_task_ids_by_slot: dict[str, set[str]] = {}
        exhausted_fitb_entries_by_slot: dict[str, set[str]] = {}

        def replace_unsuitable_mcq_task(
            slot_id: str, current_item: dict[str, Any], reason: str
        ) -> dict[str, Any] | None:
            excluded = unsuitable_task_ids_by_slot.setdefault(slot_id, set())
            current_task_id = str(current_item.get("task_id") or "")
            if current_task_id:
                excluded.add(current_task_id)
            replacement = catalog_exhaustion_replacement(
                catalog, plans, slot_id, "mcq", str(difficulty),
                excluded_task_ids=excluded,
                active_slot_ids=set(global_plan_by_slot),
            ) if catalog else None
            event = {
                "model_number": model_number,
                "slot_id": slot_id,
                "failure_code": "mcq_task_unsuitable",
                "reason": reason,
                "old_task_id": current_task_id or None,
                "new_task_id": (replacement or {}).get("task_id"),
                "status": "reassigned" if replacement else "no_compatible_replacement",
            }
            mcq_task_reassignments.append(event)
            if replacement is None:
                return None
            if state.get("difficulty_policy"):
                replacement["difficulty_policy"] = state["difficulty_policy"]
            for model_plan in plans:
                if int(model_plan.get("model_number") or 0) != model_number:
                    continue
                for values in (model_plan.get("items") or {}).values():
                    for index, item in enumerate(values or []):
                        if str(item.get("slot_id") or "") == slot_id:
                            values[index] = replacement
            reused_task_id = str(replacement.get("task_id") or "")
            if replacement.get("task_reused") and reused_task_id:
                plan_lookup = {
                    str(item.get("slot_id") or ""): item
                    for values in plan_items.values() for item in values
                }
                previous_task_questions = []
                for question in within_model:
                    previous_plan = plan_lookup.get(str(question.get("slot_id") or "")) or {}
                    if str(previous_plan.get("task_id") or "") != reused_task_id:
                        continue
                    previous_task_questions.append({
                        "question_id": question.get("question_id"),
                        "slot_id": question.get("slot_id"),
                        "question_text": question.get("question")
                        or question.get("statement") or question.get("term")
                        or question.get("equation"),
                        "idea_to_test": previous_plan.get("idea_to_test"),
                        "reasoning_mode": previous_plan.get("reasoning_mode"),
                        "scenario_family": previous_plan.get("scenario_family"),
                        "answer_pattern": question.get("correct_answer")
                        or question.get("answer") or question.get("answers")
                        or question.get("reference_answer") or question.get("final_answer"),
                        "options": deepcopy(question.get("options")),
                        "solution_steps": deepcopy(question.get("solution_steps") or []),
                        "solution_certificate": deepcopy(question.get("solution_certificate")),
                        "selected_variation_id": question.get("selected_variation_id"),
                        "selected_variation": deepcopy(question.get("selected_variation")),
                        "task_operation": previous_plan.get("task_operation"),
                        "target": previous_plan.get("target"),
                        "student_work_product": previous_plan.get("student_work_product"),
                        "source_evidence_ids": list(previous_plan.get("source_evidence_ids") or [
                            value for value in [
                                previous_plan.get("source_chunk_id"),
                                *(previous_plan.get("support_chunk_ids") or []),
                            ] if value
                        ]),
                    })
                replacement["previous_task_questions"] = previous_task_questions
                replacement["previous_question_ids"] = [
                    str(value.get("question_id")) for value in previous_task_questions
                    if value.get("question_id")
                ]
                replacement["task_usage_count"] = len(previous_task_questions)
            enriched = _generation_plan_items(
                [replacement], "mcq", retrieved_chunks, assessment_profile
            )[0]
            plan_items["mcq"] = [
                enriched if str(item.get("slot_id") or "") == slot_id else item
                for item in plan_items.get("mcq") or []
            ]
            return enriched

        def replace_exhausted_fitb_entry(
            slot_id: str, current_item: dict[str, Any], reason: str
        ) -> dict[str, Any] | None:
            excluded = exhausted_fitb_entries_by_slot.setdefault(slot_id, set())
            current_entry_id = str(current_item.get("fitb_entry_id") or "")
            if current_entry_id:
                excluded.add(current_entry_id)
            used_answers = {
                normalize_fitb_answer_key(answer)
                for item in _section_items(questions.get("fill_in_the_blank"))
                for answer in (item.get("answers") or [])
                if normalize_fitb_answer_key(answer)
            }
            fitb_recovery_history.append({
                "model_number": model_number,
                "slot_id": slot_id,
                "fitb_entry_id": current_entry_id or None,
                "status": "replacement_pending",
                "failure_code": "invalid_structure",
                "reason": reason,
            })
            replacement = catalog_exhaustion_replacement(
                catalog, plans, slot_id, "fill_in_the_blank", str(difficulty),
                excluded_task_ids=excluded,
                used_fitb_answer_keys=used_answers,
                active_slot_ids=set(global_plan_by_slot),
            ) if catalog else None
            if replacement is None:
                fitb_recovery_history.append({
                    "model_number": model_number,
                    "slot_id": slot_id,
                    "fitb_entry_id": current_entry_id or None,
                    "status": "replacement_exhausted",
                    "failure_code": "fitb_replacement_exhausted",
                })
                return None
            if state.get("difficulty_policy"):
                replacement["difficulty_policy"] = state["difficulty_policy"]
            for model_plan in plans:
                if int(model_plan.get("model_number") or 0) != model_number:
                    continue
                for index, item in enumerate(
                    ((model_plan.get("items") or {}).get("fill_in_the_blank") or [])
                ):
                    if str(item.get("slot_id") or "") == slot_id:
                        model_plan["items"]["fill_in_the_blank"][index] = replacement
            enriched = _generation_plan_items(
                [replacement], "fill_in_the_blank", retrieved_chunks, assessment_profile
            )[0]
            plan_items["fill_in_the_blank"] = [
                enriched if str(item.get("slot_id") or "") == slot_id else item
                for item in plan_items.get("fill_in_the_blank") or []
            ]
            fitb_recovery_history.append({
                "model_number": model_number,
                "slot_id": slot_id,
                "fitb_entry_id": enriched.get("fitb_entry_id"),
                "previous_fitb_entry_id": current_entry_id or None,
                "status": "replacement_selected",
                "failure_code": "invalid_structure",
            })
            return enriched

        fitb_section = questions.get("fill_in_the_blank") or {}
        previous_selection = fitb_section.get("_fitb_selection")
        fitb_selection = select_for_plan(plan_items.get("fill_in_the_blank") or [], catalog, previous_selection)
        if fitb_selection and fitb_selection != previous_selection:
            questions["fill_in_the_blank"] = {
                **fitb_section, "items": fitb_section.get("items", []),
                "word_bank": fitb_selection["bank"], "_fitb_selection": fitb_selection,
            }
            persist_generation_checkpoint()

        # The Catalog planner has already reserved stable slots and tasks. Submit
        # one immutable job per slot. The executor is work-conserving: whenever a
        # call finishes the next queued slot starts, up to the configured ceiling.
        # Provider and per-job admission gates remain authoritative beneath it.
        obj_types = ("mcq", "true_false")
        base_within_model = deepcopy(within_model)
        base_seen = set(seen)
        base_previous_questions = deepcopy(previous_questions)
        generation_jobs: list[tuple[str, dict[str, Any], str]] = []
        for qtype, _count in tasks:
            planned = [
                item for item in plan_items.get(qtype) or []
                if str(item.get("slot_id") or "") not in durable_slots
            ]
            if not planned:
                model_warnings.append(f"{qtype}: no planned concepts; skipped.")
                continue
            for slot_index, item in enumerate(planned):
                item_snapshot = deepcopy(item)
                lifecycle_record = ((state.get("slot_lifecycle") or {}).get(
                    str(item.get("slot_id") or "")
                ) or {})
                item_snapshot["assignment_revision"] = lifecycle_record.get("assignment_revision")
                item_snapshot["assignment_fingerprint"] = lifecycle_record.get("assignment_fingerprint")
                if qtype == "true_false":
                    item_snapshot["required_answer_polarity"] = (
                        "True" if slot_index % 2 == 0 else "False"
                    )
                generation_jobs.append((
                    qtype, item_snapshot,
                    _context_for_items([item], retrieved_chunks, context),
                ))

        def generate_independent_slot(
            qtype: str, item: dict[str, Any], slot_context: str,
        ) -> tuple[Any, list[str]]:
            cancellation_check = state.get("is_cancelled")
            if callable(cancellation_check) and cancellation_check():
                raise RuntimeError("generation cancelled or worker ownership lost before slot launch")
            local_within = deepcopy(base_within_model)
            local_previous = deepcopy(base_previous_questions)
            if qtype == "fill_in_the_blank":
                section, type_warnings = _generate_fitb_type(
                    1, [item], slot_context, difficulty, model_number,
                    local_within, local_previous, language=language,
                    eval_stats=eval_stats,
                    global_plan_by_slot=global_plan_by_slot, selection=fitb_selection,
                )
                return section or {"word_bank": [], "items": []}, type_warnings
            if qtype in obj_types:
                bundle, slot_warnings = _generate_obj_bundle(
                    {qtype: [item]}, slot_context, difficulty, model_number,
                    local_within, set(base_seen), local_previous,
                    language=language, eval_stats=eval_stats,
                    global_plan_by_slot=global_plan_by_slot,
                    mcq_task_replacer=replace_unsuitable_mcq_task,
                )
                return list(bundle.get(qtype) or []), slot_warnings
            return _generate_type_from_plan(
                qtype, [item], slot_context,
                difficulty,
                model_number,
                set(base_seen),
                local_within,
                local_previous,
                language=language,
                eval_stats=eval_stats,
                global_plan_by_slot=global_plan_by_slot,
            )

        generated_by_job: dict[int, tuple[Any, list[str]]] = {}
        if generation_jobs:
            worker_count = min(MAX_PARALLEL_GENERATION_CALLS, len(generation_jobs))
            logger.info(
                "Parallel slot generation | model=%d | calls=%d | max_workers=%d | slots=%s",
                model_number, len(generation_jobs), worker_count,
                [str(item.get("slot_id") or "") for _qtype, item, _context in generation_jobs],
            )
            def run_generation_job(job: tuple[str, dict[str, Any], str]):
                qtype, item, slot_context = job
                try:
                    return generate_independent_slot(qtype, item, slot_context)
                except Exception as exc:
                    logger.exception(
                        "Parallel question generation failed | model=%d | type=%s | slot=%s",
                        model_number, qtype, item.get("slot_id"),
                    )
                    empty = ({"word_bank": [], "items": []}
                             if qtype == "fill_in_the_blank" else [])
                    return empty, [f"{qtype}: generation failed ({exc})"]

            generated_by_job = _dispatch_generation_jobs(
                generation_jobs, run_generation_job, max_workers=worker_count,
            )

        for index, (qtype, _item, _slot_context) in enumerate(generation_jobs):
            section, type_warnings = generated_by_job[index]
            current_lifecycle = ((state.get("slot_lifecycle") or {}).get(
                str(_item.get("slot_id") or "")
            ) or {})
            if (
                _item.get("assignment_fingerprint")
                and current_lifecycle.get("assignment_fingerprint")
                and _item.get("assignment_fingerprint")
                != current_lifecycle.get("assignment_fingerprint")
            ):
                model_warnings.append(
                    f"{qtype}: rejected stale generation result for {_item.get('slot_id')}."
                )
                continue
            for generated_item in _section_items(section):
                generated_item["assignment_revision"] = _item.get("assignment_revision")
                generated_item["assignment_fingerprint"] = _item.get("assignment_fingerprint")
            questions[qtype] = _append_section(questions.get(qtype), qtype, section)
            _assign_ids(model_number, qtype, section)
            model_warnings.extend(type_warnings)
            section_items = _section_items(section)
            within_model.extend(section_items)
            for item in section_items:
                _remember_question(qtype, item, seen)
        persist_generation_checkpoint()

        # Snapshot accepted output from the original generation calls before
        # count trimming/filling. Shortfall generation must not improve this.
        if eval_stats is not None:
            record_initial_generation(eval_stats, model_number, questions)

        fitb_present_before_recovery = {
            str(item.get("slot_id") or "")
            for item in _section_items(questions.get("fill_in_the_blank"))
        }
        for item in plan_items.get("fill_in_the_blank") or []:
            sid = str(item.get("slot_id") or "")
            fitb_recovery_history.append({
                "model_number": model_number,
                "slot_id": sid,
                "fitb_entry_id": item.get("fitb_entry_id"),
                "status": "generated" if sid in fitb_present_before_recovery else "invalid",
                "failure_code": None if sid in fitb_present_before_recovery else "invalid_structure",
            })
            if sid not in fitb_present_before_recovery:
                fitb_recovery_history.append({
                    "model_number": model_number,
                    "slot_id": sid,
                    "fitb_entry_id": item.get("fitb_entry_id"),
                    "status": "repair_pending",
                    "failure_code": "invalid_structure",
                })

        # Minimal-diff repair: missing -> generate only the missing amount,
        # extra -> remove only the extra amount, correct -> untouched.
        shortfall_appended = {qtype: 0 for qtype, _count in tasks}
        model_context = _context_for_items(
            [item for values in plan_items.values() for item in values],
            retrieved_chunks,
            context,
        )
        repair_warnings = _repair_shortfalls(
            questions,
            [(qtype, len(plan_items.get(qtype) or [])) for qtype, _ in tasks],
            plan_items,
            model_context,
            difficulty,
            model_number,
            seen,
            within_model,
            previous_questions,
            language=language,
            appended_by_type=shortfall_appended,
            eval_stats=eval_stats,
            retrieved_chunks=retrieved_chunks,
            mcq_task_replacer=replace_unsuitable_mcq_task,
            fitb_entry_replacer=replace_exhausted_fitb_entry,
        )
        model_warnings.extend(repair_warnings)
        fitb_section = questions.get("fill_in_the_blank")
        if fitb_section and fitb_section.get("items") and fitb_section.get("_fitb_selection"):
            synchronize_section(fitb_section)

        recovered_fitb_slots = {
            str(item.get("slot_id") or "")
            for item in _section_items(questions.get("fill_in_the_blank"))
        }
        for sid in sorted(recovered_fitb_slots - fitb_present_before_recovery):
            recovered = global_plan_by_slot.get(sid) or {}
            fitb_recovery_history.append({
                "model_number": model_number,
                "slot_id": sid,
                "fitb_entry_id": recovered.get("fitb_entry_id"),
                "status": "generated",
                "failure_code": None,
            })
        for section_key, section_val in questions.items():
            _assign_ids(model_number, section_key, section_val)
        _assert_unique_question_ids(questions)
        balance_mcq_answer_positions(questions, model_number)
        if eval_stats is not None:
            record_shortfall_result(
                eval_stats, model_number, questions, shortfall_appended
            )

        elapsed = time.perf_counter() - t0
        total = sum(
            len(v["items"]) if qtype == "fill_in_the_blank" else len(v)
            for qtype, v in questions.items()
        )
        logger.info(
            "Exam generated | document_id=%s | model=%d | types=%s | total=%d | time=%.2fs",
            document_id,
            model_number,
            list(questions.keys()),
            total,
            elapsed,
        )
        generated_exams = [
            exam for exam in generated_exams
            if int(exam.get("model_number") or 0) != model_number
        ]
        generated_exams.append({
            "model_number": model_number,
            "questions": questions,
            "warnings": model_warnings,
        })
        generated_exams.sort(key=lambda exam: int(exam.get("model_number") or 0))
        previous_questions.extend(within_model)

    warnings.extend(generated_exams[-1]["warnings"] if generated_exams else [])
    return {
        "generated_exams": generated_exams,
        "plans": plans,
        "mcq_task_reassignments": mcq_task_reassignments,
        "fitb_recovery_history": fitb_recovery_history,
        "warnings": warnings,
        "eval_stats": eval_stats,
    }


def generate_exams_node(state: dict[str, Any]) -> dict[str, Any]:
    """Generate model-local exams concurrently with one shared provider gate.

    Each worker invokes the exact single-model implementation with the complete
    reviewed plan set, but owns only one model's mutable questions, counters,
    and histories.  Planned reuse references are therefore available without
    waiting for another model's generated output.
    """
    from app.online import difficulty_policy as policy
    if policy.applies(state):
        plans = deepcopy(state.get("plans") or [])
        for plan in plans:
            for items in plan["items"].values():
                for item in items:
                    item["difficulty_policy"] = policy.POLICY
        state = {**state, "plans": plans}
    num_models = int(state.get("num_models") or 1)
    if num_models <= 1 or state.get("_active_generation_models"):
        return _generate_exams_node_impl(state)

    def generate_model(model_number: int) -> dict[str, Any]:
        from app.online.performance import finish_timing, start_timing
        from app.logging_conf import set_llm_attribution
        set_llm_attribution(model_number=model_number, stage="generation")
        timing = start_timing(stage="model_generation", model_number=model_number)
        worker_state = dict(state)
        worker_state["_active_generation_models"] = [model_number]
        worker_state["generated_exams"] = [
            deepcopy(exam) for exam in state.get("generated_exams") or []
            if int(exam.get("model_number") or 0) == model_number
        ]
        worker_state["plans"] = deepcopy(state.get("plans") or [])
        worker_state["warnings"] = []
        worker_state["mcq_task_reassignments"] = []
        worker_state["fitb_recovery_history"] = []
        worker_state["eval_stats"] = deepcopy(state.get("eval_stats"))
        # Concurrent workers must not race the checkpoint revision callback.
        # The coordinator serializes durable checkpoints as workers complete.
        worker_state["audit_callback"] = None
        result = _generate_exams_node_impl(worker_state)
        result.setdefault("performance_telemetry", []).append(
            finish_timing(timing)
        )
        return result

    # Persist all model selections before any concurrent generation starts.
    state = {**state, "generated_exams": deepcopy(state.get("generated_exams") or [])}
    exams_by_model = {exam["model_number"]: exam for exam in state["generated_exams"]}
    added_selection = False
    for plan in state.get("plans") or []:
        model_number = plan["model_number"]
        fitb_plan = (plan.get("items") or {}).get("fill_in_the_blank") or []
        if not fitb_plan:
            continue
        exam = exams_by_model.setdefault(model_number, {"model_number": model_number, "questions": {}})
        questions = exam.setdefault("questions", {})
        section = questions.get("fill_in_the_blank") or {}
        previous = section.get("_fitb_selection")
        selection = select_for_plan(fitb_plan, state.get("assessment_catalog") or {}, previous)
        if selection and selection != previous:
            questions["fill_in_the_blank"] = {
                **section, "items": section.get("items", []),
                "word_bank": selection["bank"], "_fitb_selection": selection,
            }
            added_selection = True
    state["generated_exams"] = list(exams_by_model.values())
    audit = state.get("audit_callback")
    if added_selection and audit:
        audit("generation", "generation_checkpoint", {"checkpoint_state": {
            "generated_exams": deepcopy(state["generated_exams"]),
            "plans": deepcopy(state.get("plans") or []),
        }})

    workers = min(num_models, MAX_PARALLEL_GENERATION_CALLS)
    model_results: dict[int, dict[str, Any]] = {}
    checkpoint_exams = dict(exams_by_model)
    completed_plans = deepcopy(state.get("plans") or [])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(copy_context().run, generate_model, model_number): model_number
            for model_number in range(1, num_models + 1)
        }
        for future in as_completed(futures):
            model_number = futures[future]
            result = future.result()
            model_results[model_number] = result
            checkpoint_exams.update({exam["model_number"]: deepcopy(exam)
                                     for exam in result.get("generated_exams") or []})
            result_plans = result.get("plans") or []
            if model_number - 1 < len(result_plans):
                completed_plans[model_number - 1] = deepcopy(
                    result_plans[model_number - 1]
                )
            audit = state.get("audit_callback")
            if audit:
                audit("generation", "generation_checkpoint", {
                    "model_number": model_number,
                    "checkpoint_state": {
                        "generated_exams": sorted(
                            deepcopy(list(checkpoint_exams.values())),
                            key=lambda exam: int(exam.get("model_number") or 0),
                        ),
                        "plans": deepcopy(completed_plans),
                    },
                })
    generated_exams: list[dict[str, Any]] = []
    plans = deepcopy(state.get("plans") or [])
    warnings = list(state.get("warnings") or [])
    mcq_reassignments: list[dict[str, Any]] = []
    fitb_history: list[dict[str, Any]] = []
    performance_telemetry = list(state.get("performance_telemetry") or [])
    eval_stats = deepcopy(state.get("eval_stats"))
    for model_number in range(1, num_models + 1):
        result = model_results[model_number]
        generated_exams.extend(result.get("generated_exams") or [])
        warnings.extend(result.get("warnings") or [])
        mcq_reassignments.extend(result.get("mcq_task_reassignments") or [])
        fitb_history.extend(result.get("fitb_recovery_history") or [])
        performance_telemetry.extend(result.get("performance_telemetry") or [])
        result_plans = result.get("plans") or []
        if model_number - 1 < len(result_plans):
            plans[model_number - 1] = deepcopy(result_plans[model_number - 1])
        worker_stats = result.get("eval_stats") or {}
        if eval_stats is not None and str(model_number) in (worker_stats.get("models") or {}):
            eval_stats["models"][str(model_number)] = deepcopy(
                worker_stats["models"][str(model_number)]
            )
            worker_runtime = worker_stats.get("_runtime") or {}
            runtime = eval_stats.setdefault("_runtime", {})
            for key, value in worker_runtime.items():
                if isinstance(value, dict):
                    runtime.setdefault(key, {}).update(deepcopy(value))
                elif isinstance(value, list):
                    runtime[key] = list(dict.fromkeys([
                        *(runtime.get(key) or []), *value,
                    ]))
    generated_exams.sort(key=lambda exam: int(exam.get("model_number") or 0))
    if eval_stats is not None:
        from app.online.eval_stats import aggregate
        aggregate(eval_stats)
    return {
        "generated_exams": generated_exams,
        "plans": plans,
        "mcq_task_reassignments": mcq_reassignments,
        "fitb_recovery_history": fitb_history,
        "warnings": warnings,
        "eval_stats": eval_stats,
        "performance_telemetry": performance_telemetry[-5000:],
    }


def assemble_exams_node(state: dict[str, Any]) -> dict[str, Any]:
    """Finalize audit data, then expose only authoritative accepted slots."""
    language = state.get("document_language") or "en"
    generated_exams = deepcopy(state.get("generated_exams") or [])
    difficulty_observation_warnings: list[dict[str, Any]] = []
    plan_by_slot = {
        str(item.get("slot_id") or ""): item
        for plan in state.get("plans") or []
        for values in (plan.get("items") or {}).values()
        for item in values or []
        if item.get("slot_id")
    }
    reports = state.get("validation_reports") or []
    eval_stats = state.get("eval_stats")
    if eval_stats is not None:
        finalize_pipeline_eval(eval_stats, generated_exams, reports)

    report_by_model = {
        int(report.get("model_number") or 0): report for report in reports
    }
    lifecycle = deepcopy(state.get("slot_lifecycle") or {})
    accepted_slots: set[str] | None = None
    if lifecycle:
        from app.online.lifecycle import accepted_slot_ids, reconcile_slot_lifecycle
        lifecycle = reconcile_slot_lifecycle(
            lifecycle, {**state, "generated_exams": generated_exams},
            stage="finalization",
        )
        accepted_slots = accepted_slot_ids(lifecycle)
    invalid_questions: list[dict[str, Any]] = list(state.get("invalid_questions") or [])
    repair_history_by_question: dict[str, list[dict[str, Any]]] = {}
    for event in state.get("validation_repair_history") or []:
        qid = str(event.get("question_id") or "")
        if qid:
            repair_history_by_question.setdefault(qid, []).append(event)
    for exam in generated_exams:
        model_number = int(exam.get("model_number") or 1)
        verdict_by_id = {
            str(verdict.get("question_id")): verdict
            for verdict in (report_by_model.get(model_number) or {}).get("verdicts") or []
        }
        public_questions: dict[str, Any] = {}
        for qtype, section in (exam.get("questions") or {}).items():
            kept: list[dict[str, Any]] = []
            for item in _section_items(section):
                qid = str(item.get("question_id") or "")
                slot_id = str(item.get("slot_id") or "")
                verdict = verdict_by_id.get(qid) or {}
                accepted = (
                    slot_id in accepted_slots
                    if accepted_slots is not None
                    else verdict.get("action") == "PASS"
                )
                if accepted:
                    from app.online.lifecycle import question_fingerprint
                    observation = dict(
                        (plan_by_slot.get(slot_id) or {}).get("difficulty_observation")
                        or {}
                    )
                    if observation:
                        if observation.get("question_fingerprint") != question_fingerprint(item):
                            difficulty_observation_warnings.append({
                                "model_number": model_number,
                                "slot_id": slot_id,
                                "question_id": qid,
                                "reason": "difficulty observation fingerprint does not match the final question",
                            })
                            (plan_by_slot.get(slot_id) or {}).pop(
                                "difficulty_observation", None
                            )
                            observation = {}
                        else:
                            item["difficulty_observation"] = deepcopy(observation)
                            actual = str(observation.get("actual_difficulty") or "")
                            if actual in {"easy", "medium", "hard"}:
                                item["actual_difficulty"] = actual
                                item["difficulty"] = actual
                    else:
                        difficulty_observation_warnings.append({
                            "model_number": model_number,
                            "slot_id": slot_id,
                            "question_id": qid,
                            "reason": "difficulty observation missing for finalized question",
                        })
                    kept.append(item)
                else:
                    repair_events = repair_history_by_question.get(qid) or []
                    lifecycle_record = lifecycle.get(slot_id) or {}
                    invalid_questions.append({
                        "model_number": model_number,
                        "question_type": qtype,
                        "slot_id": item.get("slot_id"),
                        "question_id": qid,
                        "failure_code": lifecycle_record.get("failure_code")
                        or verdict.get("failure_code") or "unvalidated",
                        "failure_stage": lifecycle_record.get("failure_stage")
                        or ("repair" if repair_events else "validation"),
                        "reason": lifecycle_record.get("failure_reason")
                        or verdict.get("reason")
                        or "Question did not reach authoritative finalized status.",
                        "question": deepcopy(item),
                    })
            if qtype == "fill_in_the_blank":
                if kept:
                    public_section = {
                        "word_bank": list((section or {}).get("word_bank") or []),
                        "items": kept,
                    }
                    from app.online.validator import (
                        _fitb_word_bank_valid,
                        _rebuild_fitb_word_bank,
                    )
                    bank_aligned = _fitb_word_bank_valid(public_section)
                    # PASS filtering can remove one FITB slot. Rebuild from the
                    # surviving active questions instead of treating a stale,
                    # otherwise well-formed pre-filter bank as a section failure.
                    if not bank_aligned and not _rebuild_fitb_word_bank(public_section):
                        invalid_questions.extend({
                            "model_number": model_number,
                            "question_type": qtype,
                            "slot_id": item.get("slot_id"),
                            "question_id": item.get("question_id"),
                            "failure_code": "ambiguous_or_structural",
                            "failure_stage": "finalization",
                            "reason": "Final FITB Word Bank could not be rebuilt with two distractors.",
                            "question": deepcopy(item),
                        } for item in kept)
                    else:
                        public_questions[qtype] = public_section
            elif kept:
                public_questions[qtype] = kept
        exam["questions"] = public_questions
        exam["markdown"] = assemble_exam(exam["questions"], language=language)
        exam["document_language"] = language
    records = deepcopy(state.get("difficulty_adaptation_records") or {})
    from app.online.difficulty_policy import POLICY
    if state.get("difficulty_policy") == POLICY:
        for exam in generated_exams:
            for section in exam["questions"].values():
                for item in section.get("items", []) if isinstance(section, dict) else section:
                    record = records.get(item.get("slot_id"))
                    if record is not None:
                        actual = (item.get("difficulty_observation") or {}).get("actual_difficulty")
                        record["actual_difficulty"] = actual
                        record["target_fulfilled"] = None if not actual else actual == record["requested_difficulty"]
    return {
        "generated_exams": generated_exams,
        "invalid_questions": invalid_questions,
        "difficulty_adaptation_records": records,
        "cross_model_duplicate_scan_complete": bool(state.get("cross_model_duplicate_scan_complete")),
        "cross_model_duplicate_scan_revision": int(state.get("cross_model_duplicate_scan_revision") or 0),
        "slot_lifecycle": lifecycle,
        "accepted_slot_ids": sorted(accepted_slots or []),
        "eval_stats": eval_stats,
        "difficulty_observation_warnings": difficulty_observation_warnings,
    }


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------
def _missing_output_slots(
    exams: list[dict[str, Any]],
    tasks: list[tuple[str, int]],
    num_models: int,
) -> list[str]:
    """Return expected stable slot IDs absent from the final exam output."""
    present: set[str] = set()
    for exam in exams:
        for section in (exam.get("questions") or {}).values():
            present.update(
                str(item.get("slot_id"))
                for item in _section_items(section)
                if item.get("slot_id")
            )
    expected = [
        f"m{model_number}_{qtype}_{index}"
        for model_number in range(1, num_models + 1)
        for qtype, count in tasks
        for index in range(1, count + 1)
    ]
    return [sid for sid in expected if sid not in present]


def generate_exams(
    document_id: str,
    tasks: list[tuple[str, int]],
    num_models: int,
    selected_child_ids: list[str] | None = None,
    difficulty: str = "mix",
    *,
    session_id: str | None = None,
    index_job_id: str | None = None,
    processed_document_key: str | None = None,
    source_document_hash: str | None = None,
    domain_type: str | None = None,
    subject: str | None = None,
    document_language: str | None = None,
    job_id: str | None = None,
    progress_callback=None,
    audit_callback=None,
    is_cancelled=None,
    resume_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate ``num_models`` complete, distinct exam versions.

    Runs the two-phase LangGraph workflow ONCE: retrieval, planning (one call for
    all models), then plan-driven generation per model x question type. Returns
    exams, warnings, detected language, and the JSON-safe pipeline eval summary.
    """
    t0 = time.perf_counter()
    from app.online.lifecycle import initialize_slot_lifecycle
    immutable_request = immutable_exam_request(
        job_id=job_id, document_id=document_id, tasks=tasks, num_models=num_models,
        selected_child_ids=selected_child_ids, difficulty=difficulty,
        processed_document_key=processed_document_key, domain_type=domain_type,
        subject=subject, document_language=document_language,
    )
    immutable_fingerprint = request_fingerprint(immutable_request)
    initial = {
        "job_id": str(job_id or ""),
        "immutable_request": immutable_request,
        "request_fingerprint": immutable_fingerprint,
        "plan_schema_version": PLAN_SCHEMA_VERSION,
        "document_id": document_id,
        "tasks": list(tasks),
        "num_models": num_models,
        "selected_child_ids": selected_child_ids,
        "session_id": session_id,
        "index_job_id": index_job_id,
        "processed_document_key": processed_document_key,
        "source_document_hash": str(source_document_hash or processed_document_key or ""),
        "domain_type": str(domain_type or ""),
        "subject": str(subject or ""),
        "difficulty": difficulty,
        "document_language": str(document_language or "en"),
        "retrieved_chunks": [],
        "context": "",
        "planner_context": "",
        "assessment_catalog": {},
        "assessment_catalog_key": "",
        "assessment_catalog_cache_hit": False,
        "assessment_compiler_cache_hit": False,
        "assessment_catalog_compatibility_cache_hit": False,
        "plans": [],
        "assessment_profile": {},
        "planning_issues": [],
        "plan_errors": [],
        "plan_attempts": 0,
        "plan_failed_candidate_ids": [],
        "unrepairable_plan_slots": [],
        "plan_duplicate_repair_attempts": {},
        "unresolved_plan_duplicate_conflicts": [],
        "difficulty_adjustment_history": [],
        "difficulty_adjustment_attempts": {},
        "difficulty_adaptation_records": {},
        "generated_exams": [],
        "rejection_feedback": None,
        "mcq_task_reassignments": [],
        "validation_reports": [],
        "validated_models": [],
        "question_repair_attempts": {},
        "question_repair_calls": {},
        "question_repair_failures": {},
        "slot_completion_attempts": {},
        "repair_working_candidates": {},
        "repair_manifest": [],
        "repair_candidates": [],
        "repair_retry_seeds": {},
        "repair_replacement_memory": {},
        "pending_revalidation_ids": {},
        "invalid_questions": [],
        "duplicate_repair_history": [],
        "validation_repair_history": [],
        "initial_global_reviews": [],
        "final_global_reviews": [],
        "exam_quality_findings": [],
        "duplicate_reports": [],
        "duplicate_similarity_distributions": [],
        "pending_duplicate_groups": [],
        "duplicate_repair_rounds": 0,
        "duplicate_judge_exempt_ids": [],
        "duplicate_numeric_fallback_pending_validation": False,
        "duplicate_repair_finalization_pending": False,
        "duplicate_verification_pending": False,
        "duplicate_verification_attempt": 0,
        "duplicate_replacement_attempts": {},
        "duplicate_candidate_blacklist": {},
        "duplicate_replacement_failures": {},
        "unresolved_duplicate_conflicts": [],
        "duplicate_scan_count": 0,
        "duplicate_findings": [],
        "incompatible_task_ids": [],
        "duplicate_fact_cache": {},
        "duplicate_screen_fingerprints": {},
        "cross_model_duplicate_scan_complete": False,
        "cross_model_duplicate_scan_revision": 0,
        "cross_model_duplicate_findings": [],
        "cross_model_duplicate_fingerprints": {},
        "cross_model_duplicate_fact_cache": {},
        "cross_model_duplicate_last_review": {},
        "slot_lifecycle": initialize_slot_lifecycle(tasks, num_models),
        "developer_diagnostics": [],
        "eval_stats": create_pipeline_eval(tasks, num_models),
        "warnings": [],
        "error": None,
        "progress_callback": progress_callback,
        "audit_callback": audit_callback,
        "is_cancelled": is_cancelled,
    }
    from app.online.difficulty_policy import POLICY
    from app.config import POST_GENERATION_DIFFICULTY_ENABLED
    initial["difficulty_policy"] = (
        resume_state.get("difficulty_policy", "legacy") if resume_state else
        POLICY if POST_GENERATION_DIFFICULTY_ENABLED else "legacy"
    )
    if resume_state:
        if resume_state.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
            raise RuntimeError(
                "Checkpoint pipeline version is incompatible with this build. "
                "Finish unfinished jobs on their original build before deploying."
            )
        if resume_state.get("difficulty_policy") not in {POLICY, "legacy"}:
            raise RuntimeError("Checkpoint difficulty policy is incompatible with this build.")
        checkpoint_fingerprint = str(resume_state.get("request_fingerprint") or "")
        checkpoint_request = resume_state.get("immutable_request")
        if (
            checkpoint_fingerprint != immutable_fingerprint
            or checkpoint_request != immutable_request
        ):
            raise RuntimeError(
                "Checkpoint compatibility failure: immutable exam request or plan schema does not match this job."
            )
        checkpoint_catalog = resume_state.get("assessment_catalog") or {}
        checkpoint_plans = resume_state.get("plans") or []
        checkpoint_chunks = {
            str(chunk.get("child_id"))
            for chunk in resume_state.get("retrieved_chunks") or []
            if chunk.get("child_id")
        }
        if checkpoint_plans:
            checkpoint_key = str(resume_state.get("assessment_catalog_key") or "")
            catalog_key = str(checkpoint_catalog.get("cache_key") or "")
            catalog_processed_key = str(
                checkpoint_catalog.get("processed_document_key") or ""
            )
            binding_errors = validate_plan_catalog_bindings(
                checkpoint_catalog, checkpoint_plans, checkpoint_chunks or None,
            )
            if (
                not checkpoint_catalog
                or not checkpoint_key
                or checkpoint_key != catalog_key
                or catalog_processed_key != str(processed_document_key or "")
                or binding_errors
            ):
                details = "; ".join(binding_errors) or "Catalog or processed-document identity differs."
                raise RuntimeError(
                    "Checkpoint compatibility failure: " + details
                )
        # Only state loaded through the current job's database relation reaches
        # this boundary. Request identity and callbacks always come from the
        # active invocation.
        initial.update({
            key: deepcopy(value) for key, value in resume_state.items()
            if key not in {
                "document_id", "tasks", "num_models", "selected_child_ids",
                "session_id", "index_job_id", "processed_document_key",
                "job_id", "immutable_request", "request_fingerprint", "plan_schema_version",
                "difficulty", "domain_type", "subject",
                "progress_callback", "audit_callback", "is_cancelled",
            }
        })
    result = get_exam_graph().invoke(initial)

    error = result.get("error")
    if error:
        logger.warning("Exam workflow error | document_id=%s | error=%s", document_id, error)
        return {
            "exams": [],
            "warnings": [str(error)],
            "assessment_profile": result.get("assessment_profile") or {},
            "planning_issues": result.get("planning_issues") or [],
            "eval": public_eval(result.get("eval_stats")),
            "complete": False,
            "status": "failed",
            "missing_slot_ids": [
                f"m{model_number}_{qtype}_{index}"
                for model_number in range(1, num_models + 1)
                for qtype, count in tasks
                for index in range(1, count + 1)
            ],
        }

    exams = result.get("generated_exams") or []
    warnings = result.get("warnings") or []
    invalid_questions = result.get("invalid_questions") or []
    slot_lifecycle = result.get("slot_lifecycle") or {}
    if not slot_lifecycle:
        from app.online.lifecycle import reconcile_slot_lifecycle
        slot_lifecycle = reconcile_slot_lifecycle(
            initial["slot_lifecycle"], result, stage="finalization"
        )
        invalid_ids = {
            str(item.get("slot_id") or "") for item in result.get("invalid_questions") or []
        }
        for exam in result.get("generated_exams") or []:
            for section in (exam.get("questions") or {}).values():
                for item in _section_items(section):
                    slot_id = str(item.get("slot_id") or "")
                    if slot_id in slot_lifecycle and slot_id not in invalid_ids:
                            slot_lifecycle[slot_id].update({
                                "generated": True, "validated": True, "finalized": True,
                                "terminal_status": "finalized", "failure_code": None,
                                "failure_stage": None, "current_status": "PASS",
                            })
    unrepairable_plan_slots = result.get("unrepairable_plan_slots") or []
    invalid_slot_ids = sorted(
        slot_id for slot_id, record in slot_lifecycle.items()
        if record.get("terminal_status") not in {None, "finalized"}
        and record.get("generated")
    )
    absent_from_public = _missing_output_slots(exams, tasks, num_models)
    missing_slot_ids = [sid for sid in absent_from_public if sid not in invalid_slot_ids]
    requested_count = sum(count for _qtype, count in tasks) * num_models
    final_question_count = sum(
        1 for exam in exams for section in (exam.get("questions") or {}).values()
        for _item in _section_items(section)
    )
    if slot_lifecycle:
        from app.online.lifecycle import accepted_slot_ids
        authoritative_ids = accepted_slot_ids(slot_lifecycle)
        public_ids = {
            str(item.get("slot_id") or "")
            for exam in exams
            for section in (exam.get("questions") or {}).values()
            for item in _section_items(section)
            if item.get("slot_id")
        }
        if public_ids != authoritative_ids:
            raise RuntimeError(
                "Final assembly integrity failure: public question slots do not "
                "match authoritative finalized slots "
                f"(public_only={sorted(public_ids - authoritative_ids)}, "
                f"finalized_only={sorted(authoritative_ids - public_ids)})."
            )
    deficit = max(0, requested_count - final_question_count)
    quality_status = "complete" if deficit == 0 else "incomplete"
    complete = quality_status == "complete"
    if deficit:
        warnings = [
            *warnings,
            f"Exam quality is {quality_status}; omitted {len(invalid_slot_ids)} invalid and "
            f"{len(missing_slot_ids)} missing question(s).",
        ]
    quality_summary = {
        "requested": requested_count,
        "generated": max(0, requested_count - len(missing_slot_ids)),
        "accepted": final_question_count,
        "valid": final_question_count,
        "missing": len(missing_slot_ids),
        "failed": len(invalid_slot_ids),
        "invalid": len(invalid_slot_ids),
        "status": quality_status,
    }
    unresolved_slots = [
        deepcopy(item) for item in (result.get("repair_manifest") or [])
        if item.get("status") != "resolved"
    ]
    from app.online.duplicate_pipeline import _current_conflict_groups
    unresolved_duplicates = _current_conflict_groups(
        list(result.get("unresolved_duplicate_conflicts") or []),
        {int(exam.get("model_number") or 1): exam for exam in result.get("generated_exams") or []},
    )
    duplicate_question_ids = sorted({
        str(question_id)
        for conflict in unresolved_duplicates
        for question_id in conflict.get("question_ids") or [] if question_id
    })
    duplicate_quality = {
        "status": "warning" if unresolved_duplicates else "clear",
        "unresolved_count": len(unresolved_duplicates),
        "affected_question_ids": duplicate_question_ids,
    }
    if unresolved_duplicates:
        warnings = [*warnings, {
            "type": "unresolved_duplicates",
            **duplicate_quality,
            "message": (
                f"Duplicate review retained {len(unresolved_duplicates)} unresolved possible "
                "overlap group(s) after replacement attempts."
            ),
        }]
    semantic_identities = [
        {
            "model_number": plan.get("model_number"),
            "question_type": qtype,
            "slot_id": item.get("slot_id"),
            "task_id": item.get("task_id"),
            "fitb_entry_id": item.get("fitb_entry_id"),
            "task_family_id": item.get("task_family_id"),
            "coverage_id": item.get("coverage_id"),
            "concept_id": item.get("concept_id"),
            "relationship_id": item.get("relationship_id"),
            "concept": item.get("concept"),
            "knowledge_focus": item.get("knowledge_focus"),
            "student_work_product": item.get("student_work_product"),
            "task_operation": item.get("task_operation"),
            "relationship": item.get("relationship") or item.get("concept"),
            "target": item.get("target"),
            "reasoning_mode": item.get("reasoning_mode"),
            "difficulty": item.get("difficulty"),
            "requested_difficulty": item.get("requested_difficulty"),
            "actual_difficulty": item.get("actual_difficulty") or item.get("difficulty"),
            "native_difficulty": item.get("native_difficulty_prior")
            or item.get("native_difficulty"),
            "difficulty_design": item.get("difficulty_design"),
            "difficulty_observation": item.get("difficulty_observation"),
            "cognitive_transformations": list(
                item.get("cognitive_transformations") or []
            ),
            "base_catalog_task_id": item.get("base_catalog_task_id"),
            "base_task_family_id": item.get("base_task_family_id"),
            "difficulty_adaptation": item.get("difficulty_adaptation"),
            "difficulty_fallback_reason": item.get("difficulty_fallback_reason"),
            "reasoning_depth": item.get("reasoning_depth"),
            "reasoning_requirements": list(item.get("reasoning_requirements") or []),
            "prerequisites": list(item.get("prerequisites") or []),
            "required_givens": list(item.get("required_givens") or []),
            "variable_givens": list(item.get("variable_givens") or []),
            "allowed_variations": list(item.get("allowed_variations") or []),
            "complexity_boundaries": list(item.get("complexity_boundaries") or []),
            "exact_source_instance": bool(item.get("exact_source_instance", False)),
            "derived_task_id": item.get("derived_task_id") or item.get("task_id"),
            "selected_replacement_task_id": item.get("selected_replacement_task_id"),
            "task_was_previously_used": bool(item.get("task_was_previously_used")),
            "adjustment_attempts": int(item.get("adjustment_attempts") or 0),
            "adjustment_failure_reason": item.get("adjustment_failure_reason"),
            "source_chunk_id": item.get("source_chunk_id"),
            "support_chunk_ids": list(item.get("support_chunk_ids") or []),
            "given_conditions": list(item.get("given_conditions") or []),
            "scenario_family": item.get("scenario_family"),
            "task_reused": bool(item.get("task_reused")),
            "reuse_reason": item.get("reuse_reason"),
            "reuse_mode": item.get("reuse_mode"),
            "task_usage_count": int(item.get("task_usage_count") or 0),
            "variation_reason": item.get("variation_reason"),
            "previous_question_ids": list(item.get("previous_question_ids") or []),
            "intended_variation": item.get("intended_variation"),
            "source_evidence_ids": list(item.get("source_evidence_ids") or []),
            "catalog_replacement_stage": item.get("catalog_replacement_stage"),
            "fitb_answer_reused": bool(item.get("fitb_answer_reused")),
            "fitb_entry_reused": bool(item.get("fitb_entry_reused")),
            "normalized_fitb_answer": item.get("normalized_fitb_answer"),
            "clue_basis": item.get("clue_basis"),
            "selected_variation_id": item.get("selected_variation_id"),
            "selected_variation_group_id": item.get("selected_variation_group_id"),
            "effective_instance_id": item.get("effective_instance_id"),
            "effective_givens": list(item.get("effective_givens") or []),
            "suggested_assessment_angle": item.get("suggested_assessment_angle"),
            "reuse_justification": item.get("reuse_justification"),
            "required_instance_distinctions": list(
                item.get("required_instance_distinctions") or []
            ),
            "selection_rank": dict(item.get("selection_rank") or {}),
        }
        for plan in (result.get("plans") or [])
        for qtype, values in (plan.get("items") or {}).items()
        for item in (values or [])
    ]
    language = result.get("document_language") or "en"
    elapsed = time.perf_counter() - t0
    logger.info(
        "Multi-exam generation | document_id=%s | models=%d | difficulty=%s | language=%s | total_time=%.2fs",
        document_id,
        num_models,
        difficulty,
        language,
        elapsed,
    )
    return {
        "exams": exams,
        "warnings": warnings,
        "assessment_profile": result.get("assessment_profile") or {},
        "planning_issues": result.get("planning_issues") or [],
        "document_language": language,
        "eval": public_eval(result.get("eval_stats")),
        "complete": complete,
        "workflow_status": "completed",
        "status": quality_status,
        "quality_status": quality_status,
        "quality_summary": quality_summary,
        "duplicate_quality": duplicate_quality,
        "duplicate_findings": list(result.get("duplicate_findings") or []),
        "missing_slot_ids": missing_slot_ids,
        "invalid_slot_ids": invalid_slot_ids,
        "invalid_questions": invalid_questions,
        "accepted_slot_ids": sorted(
            str(slot_id) for slot_id, record in slot_lifecycle.items()
            if record.get("terminal_status") == "finalized"
            and record.get("finalized") and record.get("validated")
            and not record.get("failure_code")
        ),
        "slot_lifecycle": slot_lifecycle,
        "developer_diagnostics": list(result.get("developer_diagnostics") or []),
        "mcq_task_reassignments": list(result.get("mcq_task_reassignments") or []),
        "unrepairable_plan_slots": unrepairable_plan_slots,
        "semantic_identities": semantic_identities,
        "duplicate_repair_history": list(result.get("duplicate_repair_history") or []),
        "difficulty_adjustment_history": list(result.get("difficulty_adjustment_history") or []),
        "difficulty_adjustment_attempts": dict(result.get("difficulty_adjustment_attempts") or {}),
        "difficulty_adaptation_records": deepcopy(
            result.get("difficulty_adaptation_records") or {}
        ),
        "plan_duplicate_repair_attempts": dict(
            result.get("plan_duplicate_repair_attempts") or {}
        ),
        "unresolved_plan_duplicate_conflicts": list(
            result.get("unresolved_plan_duplicate_conflicts") or []
        ),
        "duplicate_repair_rounds": int(result.get("duplicate_repair_rounds") or 0),
        "duplicate_replacement_attempts": dict(
            result.get("duplicate_replacement_attempts") or {}
        ),
        "duplicate_candidate_blacklist": dict(
            result.get("duplicate_candidate_blacklist") or {}
        ),
        "duplicate_replacement_failures": dict(
            result.get("duplicate_replacement_failures") or {}
        ),
        "unresolved_duplicate_conflicts": unresolved_duplicates,
        "validation_repair_history": list(result.get("validation_repair_history") or []),
        "repair_manifest": list(result.get("repair_manifest") or []),
        "repair_replacement_memory": dict(result.get("repair_replacement_memory") or {}),
        "final_unresolved_slots": unresolved_slots,
        "initial_global_reviews": list(result.get("initial_global_reviews") or []),
        "final_global_reviews": list(result.get("final_global_reviews") or []),
        "exam_quality_findings": list(result.get("exam_quality_findings") or []),
        "duplicate_reports": list(result.get("duplicate_reports") or []),
        "duplicate_similarity_distributions": list(
            result.get("duplicate_similarity_distributions") or []
        ),
        "assessment_catalog_key": result.get("assessment_catalog_key") or "",
        "assessment_catalog_cache_hit": bool(result.get("assessment_catalog_cache_hit")),
        "assessment_compiler_cache_hit": bool(result.get("assessment_compiler_cache_hit")),
        "assessment_catalog_compatibility_cache_hit": bool(
            result.get("assessment_catalog_compatibility_cache_hit")
        ),
        "assessment_catalog_usage": dict((result.get("assessment_catalog") or {}).get("compiler_usage") or {}),
    }


def generate_exam(
    document_id: str,
    tasks: list[tuple[str, int]],
    selected_child_ids: list[str] | None = None,
    difficulty: str = "mix",
    model_number: int = 1,
) -> dict[str, Any]:
    """Generate one complete exam (single model). Kept for scripts/tests."""
    result = generate_exams(
        document_id, tasks, num_models=1, selected_child_ids=selected_child_ids, difficulty=difficulty
    )
    exam = result["exams"][0] if result["exams"] else None
    return {
        "questions": (exam or {}).get("questions", {}),
        "warnings": result["warnings"],
        "assessment_profile": result.get("assessment_profile") or {},
        "planning_issues": result.get("planning_issues") or [],
        "complete": result.get("complete", False),
        "status": result.get("status", "failed"),
        "quality_status": result.get("quality_status", result.get("status", "failed")),
        "quality_summary": result.get("quality_summary") or {},
        "missing_slot_ids": result.get("missing_slot_ids", []),
        "invalid_slot_ids": result.get("invalid_slot_ids", []),
    }


def assemble_exam(questions: dict[str, list[dict[str, Any]]], language: str = "en") -> str:
    """Render the final exam in canonical order with continuous numbering.

    The application owns structure: ordering, numbering, and markdown.
    """
    sections: list[str] = []
    counter = 1
    for qtype in TYPE_ORDER:
        qs = questions.get(qtype)
        if not qs:
            continue
        sections.append(render_markdown(qtype, qs, start_index=counter, language=language))
        if qtype == "fill_in_the_blank":
            counter += len(qs.get("items") or [])
        else:
            counter += len(qs)
    return "\n\n---\n\n".join(sections)
