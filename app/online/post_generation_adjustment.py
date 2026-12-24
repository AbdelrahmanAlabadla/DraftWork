"""One substantive adjustment pass before validation."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from app.config import MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS
from app.llm.client import request_structured
from app.llm.factory import create_difficulty_adjustment_client
from app.online import graph
from app.online.difficulty_policy import POLICY, adjustment_prompt
from app.online.models import numerical_instance_contract
from app.online.multi_validator import protect_question, _prompt_fields
from app.online.question_adjustment_batches import compact_question, run_batches, LEVELS

def _requested(task, state):
    for level in (task.get("requested_difficulty"), state.get("difficulty"),
                  task.get("difficulty"), task.get("native_difficulty")):
        if level in LEVELS:
            return level
    return None


def _marked(task, status, requested):
    marked = {**task, "difficulty_adaptation": {
        "policy": POLICY, "status": status, "requested_difficulty": requested,
    }}
    if status == "rewritten":
        marked["cognitive_transformations"] = []
    return marked


def adjust_generated_exams(state):
    exams = deepcopy(state.get("generated_exams") or [])
    plans = deepcopy(state.get("plans") or [])
    records = deepcopy(state.get("difficulty_adaptation_records") or {})
    sources = {str(c["child_id"]): str(c.get("content") or "")
               for c in state.get("retrieved_chunks") or [] if c.get("child_id")}
    tasks = {item["slot_id"]: item for plan in plans
             for items in plan["items"].values() for item in items}
    profile = state.get("assessment_profile") or {}
    domain = str(profile.get("domain") or "")
    jobs = []
    for exam in exams:
        for qtype, section in exam["questions"].items():
            items = section["items"] if isinstance(section, dict) else section
            bank = section.get("word_bank", []) if isinstance(section, dict) else []
            for index, question in enumerate(items):
                slot = question["slot_id"]
                task = tasks.get(slot, {})
                requested = _requested(task, state)
                if not task or (records.get(slot) or {}).get("policy") == POLICY or not requested:
                    continue
                protected = protect_question(qtype, question, task, sources, word_bank=bank)
                if protected.errors or not protected.evidence:
                    records[slot] = {"policy": POLICY, "status": "fallback",
                                     "requested_difficulty": requested, "reason": "Missing usable assigned evidence"}
                    continue
                cert = qtype != "fill_in_the_blank" and bool(
                    question.get("solution_certificate") or protected.requires_quantitative
                )
                numbers = numerical_instance_contract(task)
                payload = {
                    "question_id": question["question_id"], "question_type": qtype,
                    "language": state.get("document_language") or "en",
                    "content": compact_question(qtype, protected.question),
                    "source_ids": list(protected.evidence),
                    "requested_difficulty": requested,
                    "learning_objective": task.get("learning_objective") or {
                        k: task[k] for k in ("concept", "knowledge_focus", "target") if task.get(k)
                    },
                    "constraints": {
                        "exact_source_instance": numbers["exact_source_instance"],
                        "immutable_values": numbers["immutable_values"],
                        "unit_policy": task.get("unit_policy"),
                        "complexity_boundaries": task.get("complexity_boundaries") or [],
                        "allowed_transformations": task.get("allowed_transformations") or [],
                    },
                    "certificate_required": cert,
                }
                if bank:
                    payload["word_bank"] = protected.word_bank
                jobs.append({"slot": slot, "model": exam.get("model_number", 1), "target": requested,
                             "section": qtype, "qtype": qtype, "task": task, "items": items, "index": index, "bank": bank,
                             "evidence": protected.evidence, "question": question,
                             "certificate_required": cert, "payload": payload})
    prompts = {job["qtype"]: adjustment_prompt(profile.get("educational_level"), job["qtype"])
               for job in jobs}

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_DIFFICULTY_ADJUSTMENTS) as executor:
        args = (request_structured, create_difficulty_adjustment_client, domain, prompts, executor)
        first, batches = run_batches(jobs, "initial", *args)
        failed = [
            {**job, "payload": {**job["payload"], "contract_error": first[job["slot"]][1]["reason"]}}
            for job in jobs if first[job["slot"]][1]["status"] == "batch_item_failed"
        ]
        recovered, transport = run_batches(failed, "failed_item_retry", *args)
    first.update(recovered)
    batches.extend(transport)
    for job in jobs:
        slot, target = job["slot"], job["target"]
        question, record = first[slot]
        if record["status"] == "batch_item_failed":
            record = {**record, "status": "fallback"}
        selected = {
            "policy": POLICY, **record, "requested_difficulty": target,
            "actual_difficulty": None, "target_fulfilled": None,
            "difficulty_retry_count": 0, "further_adjustment_possible": False,
            "failed_item_retry_count": int(slot in recovered), "batch_usage": [],
        }
        if record["status"] == "rewritten":
            selected["v5_demand_reference"] = {field: question[field] for field in (*_prompt_fields(job["qtype"]), "options") if field in question}
        job["items"][job["index"]] = question
        job["task"].update(_marked(job["task"], record["status"], target))
        job["task"]["difficulty_adaptation"] = selected
        records[slot] = selected
    for index, batch in enumerate(batches, 1):
        batch["batch"] = index
        for slot in batch["slot_ids"]:
            records[slot]["batch_usage"].append({
                "batch": index, "phase": batch["phase"], "batch_seconds": batch["seconds"],
                **{k: batch[k] / len(batch["slot_ids"]) if batch[k] is not None else None
                   for k in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "estimated_cost_usd")},
            })
    audit = state.get("audit_callback")
    if callable(audit):
        graph._safe_optional_callback(audit, "difficulty_adjustment", "batch_usage", {"batches": batches},
                                      job_id=str(state.get("job_id") or ""), stage="difficulty_adjustment",
                                      component="adjustment_batch_usage")
    return {"generated_exams": exams, "plans": plans, "difficulty_adaptation_records": records,
            "post_generation_adjusted": True,
            "performance_telemetry": [{**b, "stage": "difficulty_adjustment_batch"} for b in batches]}
