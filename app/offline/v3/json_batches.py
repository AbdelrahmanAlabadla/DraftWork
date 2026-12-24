"""Structured title calls with row-level feedback and bounded retries."""
import json
from copy import deepcopy

from .scheduling import TRACE, dispatch_request, isolated, parallel_map, timed

from pydantic import ValidationError

from app.llm.client import ProviderRequestBudget, request_structured


def batches(client, rows, size, envelope, model, key, prompt, role, audit, *, check=None,
            dispatch=request_structured, attempts=2, payload_extra=None, serial=False):
    from time import perf_counter

    if TRACE.get() is not None and not serial and rows:
        def run(batch):
            log = []
            values = batches(isolated(client), batch, size, envelope, model, key, prompt, role, log,
                             check=check, dispatch=dispatch, attempts=attempts,
                             payload_extra=payload_extra, serial=True)
            return values, log
        accepted = {}
        for values, log in parallel_map([rows[i:i+size] for i in range(0,len(rows),size)],run,role):
            accepted.update(values)
            audit.extend(log)
        return accepted

    accepted = {}
    pending = rows
    feedback = {}
    for retry in range(attempts):
        for offset in range(0, len(pending), size):
            batch = pending[offset:offset+size]
            ids = [r["node_id"] for r in batch]
            task = {"nodes": batch, **(payload_extra or {})}
            if retry:
                task["required_json_schema"] = envelope.model_json_schema()
                previous_responses = {}
                errors_for_retry = []
                for i in ids:
                    item = dict(feedback[i])
                    previous = item.pop("previous_response")
                    response_key = json.dumps(previous, ensure_ascii=False, sort_keys=True)
                    response_id = previous_responses.setdefault(response_key, len(previous_responses))
                    errors_for_retry.append({**item, "response_index": response_id})
                task["previous_responses"] = [json.loads(k) for k in previous_responses]
                task["validation_feedback"] = errors_for_retry
                task["instruction"] = "Correct these exact errors. Return every requested row and required field in JSON."
            started = perf_counter()
            raw = None
            failure = None
            client_attempts = []
            try:
                raw = dispatch_request(dispatch,
                    client, json.dumps(task, ensure_ascii=False), response_model=envelope,
                    schema_name=f"v3_{role}", agent=f"experimental_{role}", operation=role,
                    item_count=len(ids), system_prompt=prompt, temperature=0,
                    max_tokens=max(1200, len(ids)*200),
                    request_budget=ProviderRequestBudget(1),
                )
            except Exception as exc:
                failure = type(exc).__name__
            client_attempts = deepcopy(getattr(client, "last_structured_attempt_details", None) or [])
            client_attempts = [a for a in client_attempts if not (
                not a.get("provider_request_id") and "request budget exhausted" in str(a.get("error"))
            )]
            previous = raw
            if raw is None and client_attempts:
                attempt = next((a for a in reversed(client_attempts) if a.get("raw_response_excerpt")), {})
                previous = attempt.get("raw_response_excerpt")
                if previous and not attempt.get("raw_response_truncated"):
                    try:
                        raw = json.loads(previous)
                    except (ValueError, TypeError):
                        pass
            candidates = raw.get(key) if type(raw) is dict else None
            errors = {}
            unexpected = []
            if not isinstance(candidates, list):
                errors = {i: f"Cannot parse complete JSON {key} array ({failure or 'wrong shape'})." for i in ids}
            else:
                unexpected = [row for row in candidates if not isinstance(row, dict) or row.get("node_id") not in ids]
                for node_id in ids:
                    if unexpected and role.startswith("verify"):
                        errors[node_id] = "Response includes an unexpected or malformed node row."
                        continue
                    matches = [row for row in candidates if isinstance(row, dict) and row.get("node_id") == node_id]
                    if len(matches) != 1:
                        errors[node_id] = "Missing node ID." if not matches else "Duplicate node ID."
                        continue
                    try:
                        value = model.model_validate(matches[0], strict=True).model_dump()
                        if check:
                            check(value, next(r for r in batch if r["node_id"] == node_id))
                    except (ValidationError, ValueError) as exc:
                        errors[node_id] = str(exc)
                    else:
                        accepted[node_id] = value
            for node_id, error in errors.items():
                feedback[node_id] = dict(node_id=node_id, error=error, previous_response=previous,
                                         unexpected_rows=unexpected)
            audit.append(dict(role=role, retry=retry, items=len(batch), errors=errors,
                              error="contradictory_or_malformed_verdict" if errors else
                              "unexpected_result_rows" if unexpected else None,
                              unexpected_rows=unexpected,
                              seconds=round(perf_counter()-started, 3),
                              usage=deepcopy(getattr(client, "last_usage", None)),
                              provider_attempts=client_attempts))
        pending = [row for row in pending if row["node_id"] not in accepted]
        if not pending:
            break
    return accepted
