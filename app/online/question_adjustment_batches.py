"""Structured, request-local post-generation adjustment."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import perf_counter
from typing import Literal
import json

from pydantic import SkipValidation, StrictBool, ValidationError, create_model

from app.config import MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS
from app.llm.schemas import MCQOptions, SolutionCertificate, StrictOutputModel, _generation_item_model
from app.logging_conf import llm_attribution
from app.online.multi_validator import _answer_fields, _prompt_fields

BATCH_SIZE = 3
MAX_OUTPUT_TOKENS = 8000
LEVELS = ("easy", "medium", "hard")
class RevisedContent(StrictOutputModel):
    question: str | None
    options: MCQOptions | None
    correct_answer: str | None
    solution_steps: list[str] | None
    key_points: list[str] | None
    method: str | None
    important_givens: list[str] | None
    units: str | None
    verification_method: str | None


class AdjustmentRow(StrictOutputModel):
    question_id: str
    status: Literal["revised", "unchanged", "source_limited"]
    revised: RevisedContent | None
    reason: str | None


class BooleanContent(RevisedContent):
    correct_answer: StrictBool


class ChoiceContent(RevisedContent):
    correct_answer: Literal["A", "B", "C", "D"]


class BlankContent(RevisedContent):
    correct_answer: None


def content_model(qtype):
    return {
        "true_false": BooleanContent, "mcq": ChoiceContent,
        "fill_in_the_blank": BlankContent,
    }.get(qtype, RevisedContent)


QUESTION_TYPES = ("mcq", "true_false", "fill_in_the_blank", "definition", "why",
                  "equation", "word_problem", "essay")
TYPED_ROWS = {
    qtype: create_model(
        f"{qtype.title()}AdjustmentRow", __base__=AdjustmentRow,
        question_type=(Literal[qtype], ...),
        revised=(content_model(qtype) | None, ...),
    )
    for qtype in QUESTION_TYPES
}
ROW_VARIANTS = TYPED_ROWS[QUESTION_TYPES[0]]
for question_type in QUESTION_TYPES[1:]:
    ROW_VARIANTS = ROW_VARIANTS | TYPED_ROWS[question_type]


class StableAdjustmentBatch(StrictOutputModel):
    items: list[SkipValidation[ROW_VARIANTS]]


def compact_question(qtype, question):
    allowed = (*_prompt_fields(qtype), *_answer_fields(qtype), "answers", "distractors")
    content = {key: question[key] for key in allowed if key in question and key != "solution_certificate"}
    certificate = question.get("solution_certificate") or {}
    if "solution_steps" not in content and certificate.get("calculation_steps"):
        content["solution_steps"] = certificate["calculation_steps"]
    return content


def apply_row(job, raw):
    qtype = job["qtype"]
    model = TYPED_ROWS[qtype]
    row = model.model_validate({**raw, "revised": None})
    if row.question_id != job["question"]["question_id"]:
        raise ValueError("Unexpected question_id")
    raw_content = raw.get("revised")
    question = job["question"]
    if row.status != "revised":
        if raw_content is not None or (row.status == "source_limited" and not (row.reason or "").strip()):
            raise ValueError("Invalid decline shape")
        return question, {"status": row.status, "reason": row.reason}
    if raw_content is None:
        raise ValueError("Missing revised content")
    content = content_model(qtype).model_validate(raw_content)
    stem = _prompt_fields(qtype)[0]
    values = {stem: content.question}
    if qtype == "mcq":
        values.update(options=content.options, correct_answer=content.correct_answer)
    elif qtype == "true_false":
        values["answer"] = content.correct_answer
    elif qtype in {"equation", "word_problem"}:
        values.update(final_answer=content.correct_answer, solution_steps=content.solution_steps)
    elif qtype != "fill_in_the_blank":
        values["reference_answer"] = content.correct_answer
        if qtype == "essay":
            values["key_points"] = content.key_points

    if qtype == "fill_in_the_blank":
        if not (content.question or "").strip():
            raise ValueError("Missing blank stem")
    else:
        slot = question["slot_id"]
        validated = _generation_item_model(qtype, [slot]).model_validate({"slot_id": slot, **values})
        values = validated.model_dump(exclude={"slot_id", "selected_variation_id", "solution_certificate"})
    if not any(question.get(k) != v for k, v in values.items()):
        raise ValueError("Revised content is unchanged")

    revised = {**question, **values}
    if job["certificate_required"]:
        key = revised.get("correct_answer")
        final = (
            revised["options"][key] if qtype == "mcq" else
            str(revised["answer"]).lower() if qtype == "true_false" else
            revised.get("final_answer") or revised.get("reference_answer")
        )
        revised["solution_certificate"] = SolutionCertificate(
            method=content.method, important_givens=content.important_givens,
            calculation_steps=content.solution_steps, final_answer=final,
            units=content.units or "", matching_correct_option=key,
            verification_method=content.verification_method,
        ).model_dump()
    elif "solution_certificate" in revised:
        revised["solution_certificate"] = None

    for key in ("difficulty_observation", "actual_difficulty"):
        revised.pop(key, None)
    return revised, {"status": "rewritten", "reason": None}


def _call(batch, phase, call, make_client, domain, system_prompt):
    sources = {}
    for job in batch:
        for key, value in job["evidence"].items():
            if key in sources and sources[key] != value:
                raise ValueError("Conflicting evidence for a shared chunk ID")
            sources[key] = value
    payload = {"items": [job["payload"] for job in batch], "sources": sources}
    ids = [job["question"]["question_id"] for job in batch]
    slots = [job["question"]["slot_id"] for job in batch]
    client = None
    started = perf_counter()
    error = None
    try:
        client = make_client(domain=domain)
        with llm_attribution(stage="difficulty_adjustment", slot_ids=slots, question_ids=ids):
            raw = call(
                client, json.dumps(payload, ensure_ascii=False), response_model=StableAdjustmentBatch,
                schema_name="post_generation_adjustment", agent="difficulty_adjuster",
                operation="adjust_generated_question", item_count=len(batch),
                system_prompt=system_prompt, temperature=0.1, max_tokens=MAX_OUTPUT_TOKENS,
            )
        rows = raw.get("items") or [] if isinstance(raw, dict) else []
    except Exception as exc:
        error = type(exc).__name__
        rows = []
    rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("question_id"), str)]
    counts = Counter(r["question_id"] for r in rows)
    by_id = {r["question_id"]: r for r in rows if counts[r["question_id"]] == 1}
    results = {}
    for job, qid, slot in zip(batch, ids, slots, strict=True):
        try:
            results[slot] = apply_row(job, by_id[qid])
        except (TypeError, ValueError, KeyError) as exc:
            if isinstance(exc, ValidationError):
                detail = "; ".join(
                    f"{'.'.join(map(str, e['loc']))}: {e['msg']} ({e['type']})"
                    for e in exc.errors(include_input=False, include_url=False)
                )
            elif isinstance(exc, KeyError):
                detail = "Duplicate question_id" if counts[qid] > 1 else "Missing question_id in response"
            else:
                detail = str(exc)
            results[slot] = (job["question"], {"status": "batch_item_failed", "reason": error or detail})
    attempts = getattr(client, "last_structured_attempt_details", None) or []
    metric_keys = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "estimated_cost_usd")
    totals = {
        key: sum(a[key] for a in attempts if a.get(key) is not None)
        if any(a.get(key) is not None for a in attempts) else None
        for key in metric_keys
    }
    return results, {
        "phase": phase, "slot_ids": slots, "question_ids": ids,
        "outcomes": {slot: result[1]["status"] for slot, result in results.items()},
        "unexpected_id_count": sum(count for qid, count in counts.items() if qid not in ids),
        "seconds": perf_counter() - started, "structured_attempts": len(attempts) or None,
        "transport_retries": getattr(client, "last_transient_retries", None),
        "usage_complete": bool(attempts and all(a.get("usage_available") for a in attempts)),
        **totals,
    }


def run_batches(jobs, phase, call, make_client, domain, system_prompt):
    batches = [jobs[i:i+BATCH_SIZE] for i in range(0, len(jobs), BATCH_SIZE)]
    if not batches:
        return {}, []
    results, telemetry = {}, []
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS, len(batches))) as pool:
        futures = [pool.submit(copy_context().run, _call, b, phase, call, make_client, domain, system_prompt) for b in batches]
        for future in futures:
            items, metrics = future.result()
            results.update(items)
            telemetry.append(metrics)
    return results, telemetry
