"""Structured, request-local post-generation adjustment."""
from collections import Counter
from contextvars import copy_context
from time import perf_counter
from typing import Literal
import re

from app.online.assessment_catalog import is_pure_text_fitb_value
from threading import BoundedSemaphore
import json

from pydantic import SkipValidation, ValidationError, create_model

from app.config import MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS
from app.llm.schemas import SolutionCertificate, StrictOutputModel, _GENERATION_ITEMS
from app.logging_conf import llm_attribution
from app.online.multi_validator import _answer_fields, _prompt_fields

BATCH_SIZE = 4
MAX_OUTPUT_TOKENS = 8000
LEVELS = ("easy", "medium", "hard")
_ADMISSION = BoundedSemaphore(MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS)


class AdjustmentRow(StrictOutputModel):
    question_id: str
    status: Literal["revised", "unchanged", "source_limited"]
    reason: str | None


def _content_model(qtype, base):
    omitted = {"slot_id", "selected_variation_id"}
    fields = {
        name: (field.rebuild_annotation(), ...)
        for name, field in base.model_fields.items() if name not in omitted
    }
    return create_model(f"{base.__name__}Revision", __base__=StrictOutputModel, **fields)


CONTENT_MODELS = {qtype: _content_model(qtype, base) for qtype, base in _GENERATION_ITEMS.items()}
TYPED_ROWS = {
    qtype: create_model(
        f"{content.__name__}Row", __base__=AdjustmentRow,
        question_type=(Literal[qtype], ...), revised=(content | None, ...),
    )
    for qtype, content in CONTENT_MODELS.items()
}
BATCH_MODELS = {
    qtype: create_model(
        f"{row.__name__}Batch", __base__=StrictOutputModel,
        items=(list[SkipValidation[row]], ...),
    )
    for qtype, row in TYPED_ROWS.items()
}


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
    if "revised" not in raw:
        raise ValueError("Missing revised field")
    raw_content = raw["revised"]
    question = job["question"]
    if row.status != "revised":
        if raw_content is not None or (row.status == "source_limited" and not (row.reason or "").strip()):
            raise ValueError("Invalid decline shape")
        return question, {"status": row.status, "reason": row.reason}
    if raw_content is None:
        raise ValueError("Missing revised content")
    values = CONTENT_MODELS[qtype].model_validate(raw_content).model_dump()
    if qtype == "fill_in_the_blank":
        values["question"] = values.pop("stem")
        if (values["question"].count("________") != 1
                or not is_pure_text_fitb_value(values["question"], allow_blank=True)):
            raise ValueError("FITB requires pure text with exactly one blank marker")
    if qtype == "definition":
        term, answer = values["term"], values["reference_answer"]
        key = answer.strip().rstrip(".)")
        if (not term.strip() or not key or (len(key) == 1 and key.isalpha())
                or re.search(r"\b(?:which (?:of|option|statement)|select|choose)\b|"
                             r"\u0627\u062e\u062a\u0631|\u0623\u064a \u0645\u0645\u0627 \u064a\u0644\u064a",
                             term, re.IGNORECASE)):
            raise ValueError("Definition requires a written definition, not selection wording or a letter key")
    certificate = values.get("solution_certificate")
    if job["certificate_required"] and not certificate:
        raise ValueError("Missing required solution certificate")
    if certificate and not job["certificate_required"]:
        raise ValueError("Unexpected solution certificate")
    if certificate:
        key = values.get("correct_answer")
        final = (values["options"][key] if qtype == "mcq" else
                 str(values["answer"]).lower() if qtype == "true_false" else
                 values.get("final_answer") or values.get("reference_answer"))
        values["solution_certificate"] = SolutionCertificate.model_validate({
            **certificate, "final_answer": final, "matching_correct_option": key,
        }).model_dump()
    if not any(question.get(k) != v for k, v in values.items()):
        raise ValueError("Revised content is unchanged")
    revised = {**question, **values}

    for key in ("difficulty_observation", "actual_difficulty"):
        revised.pop(key, None)
    return revised, {"status": "rewritten", "reason": None}


def _call(batch, phase, call, make_client, domain, system_prompt):
    ids = [job["question"]["question_id"] for job in batch]
    slots = [job["question"]["slot_id"] for job in batch]
    client = None
    started = perf_counter()
    error = None
    try:
        sources = {}
        for job in batch:
            for key, value in job["evidence"].items():
                if key in sources and sources[key] != value:
                    raise ValueError("Conflicting evidence for a shared chunk ID")
                sources[key] = value
        payload = {"items": [job["payload"] for job in batch], "sources": sources}
        client = make_client(domain=domain)
        with _ADMISSION, llm_attribution(stage="difficulty_adjustment", slot_ids=slots, question_ids=ids):
            raw = call(
                client, json.dumps(payload, ensure_ascii=False), response_model=BATCH_MODELS[batch[0]["qtype"]],
                schema_name="post_generation_adjustment", agent="difficulty_adjuster",
                operation="adjust_generated_question", item_count=len(batch),
                system_prompt=system_prompt[batch[0]["qtype"]], temperature=0.1, max_tokens=MAX_OUTPUT_TOKENS,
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
        "phase": phase, "question_type": batch[0]["qtype"], "slot_ids": slots, "question_ids": ids,
        "outcomes": {slot: result[1]["status"] for slot, result in results.items()},
        "unexpected_id_count": sum(count for qid, count in counts.items() if qid not in ids),
        "seconds": perf_counter() - started, "structured_attempts": len(attempts) or None,
        "transport_retries": getattr(client, "last_transient_retries", None),
        "usage_complete": bool(attempts and all(a.get("usage_available") for a in attempts)),
        **totals,
    }


def run_batches(jobs, phase, call, make_client, domain, system_prompt, executor):
    groups = {}
    for job in jobs:
        groups.setdefault(job["qtype"], []).append(job)
    batches = [group[i:i+BATCH_SIZE] for group in groups.values()
               for i in range(0, len(group), BATCH_SIZE)]
    results, telemetry = {}, []
    futures = [executor.submit(copy_context().run, _call, batch, phase, call, make_client,
                               domain, system_prompt) for batch in batches]
    for future in futures:
        items, metrics = future.result()
        results.update(items)
        telemetry.append(metrics)
    return results, telemetry
