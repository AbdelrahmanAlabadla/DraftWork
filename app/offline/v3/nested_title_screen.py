"""Compact, all-or-nothing title screening for experimental V3."""
import json
from collections import defaultdict
from copy import deepcopy
from time import perf_counter

from pydantic import BaseModel, ConfigDict, field_validator

from app.llm.client import ProviderRequestBudget, request_structured
from .scheduling import TRACE, dispatch_request, isolated, parallel_map
from . import arabic_support as ar
from .title_hierarchy_review import TITLE_CRITERIA, SCOPE_PRINCIPLE


class Suspicion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    reason: str
    related_ids: list[str]

    @field_validator("reason")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Missing specific reason")
        return value


class ScreenResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suspicious: list[Suspicion]


PROMPT = (
    "Evaluate every node recursively in the quoted hierarchy, including all descendants. "
    "Nesting is the educational relationship. " + TITLE_CRITERIA + SCOPE_PRINCIPLE +
    " Return only suspicious nodes, with ID, a specific reason, and relevant IDs from this batch "
    "or an empty related_ids list. Return an empty suspicious list only after evaluating every node "
    "and finding no concerns. Do not recommend repairs or evaluate content."
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def walk(branches):
    for branch in branches:
        yield branch["id"]
        yield from walk(branch.get("children", []))


def payloads(rows, language, max_roots=10, max_titles=100):
    families = defaultdict(list)
    for row in rows:
        families[row["parent_id"]].append(row)

    def branch(row):
        node = dict(id=row["node_id"], title=row["title"])
        children = families.get(row["node_id"])
        if children:
            node["children"] = [branch(c) for c in children]
        return node

    trees = [branch(row) for row in families[None]]
    ids = list(walk(trees))
    if len(ids) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError("The title hierarchy must include every unique node exactly once")
    pending, count = [], 0
    for tree in trees:
        size = sum(1 for _ in walk([tree]))
        if pending and (len(pending) >= max_roots or count + size > max_titles):
            yield dict(language=language, chunks=pending)
            pending, count = [], 0
        pending.append(tree)
        count += size
    if pending:
        yield dict(language=language, chunks=pending)


def adapt(raw, ids):
    rows = ScreenResponse.model_validate(raw, strict=True).suspicious
    allowed = set(ids)
    seen = {}
    for row in rows:
        if row.id not in allowed or row.id in seen:
            raise ValueError("Unknown or duplicate suspicious ID")
        refs = set(row.related_ids)
        if not refs <= allowed - {row.id} or len(refs) != len(row.related_ids):
            raise ValueError("Unknown, self, or duplicate related ID")
        seen[row.id] = row
    return {i: dict(node_id=i, status="suspicious" if i in seen else "accepted",
                    reason=seen[i].reason if i in seen else None,
                    related_node_ids=seen[i].related_ids if i in seen else []) for i in ids}


def screen(client, rows, language, audit, dispatch=request_structured, *, arabic_support=False):
    jobs = list(payloads(rows, language))
    if TRACE.get() is not None:
        def run(payload):
            log = []
            values = _screen(isolated(client), [payload], log, dispatch, arabic_support)
            return values, log
        verdicts = {}
        for values, log in parallel_map(jobs,run,"title_screen"):
            verdicts.update(values)
            audit.extend(log)
        return verdicts
    return _screen(client,jobs,audit,dispatch,arabic_support)


def _screen(client, jobs, audit, dispatch, arabic_support):
    verdicts = {}
    for payload in jobs:
        language = payload["language"]
        ids = list(walk(payload["chunks"]))
        feedback = ""
        for retry in range(2):
            start = perf_counter()
            raw = None
            error = None
            try:
                raw = dispatch_request(dispatch,client, compact(payload), response_model=ScreenResponse,
                               schema_name="v3_nested_title_screen", agent="experimental_title_screen",
                               operation="title_screen", item_count=len(ids), system_prompt=PROMPT + (ar.GUIDANCE if arabic_support and language == 'ar' else '') + feedback,
                               temperature=0, max_tokens=max(1200, len(ids)*200),
                               request_budget=ProviderRequestBudget(1))
                result = adapt(raw, ids)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                feedback = " Previous complete-response check failed: " + error[:500] + ". Re-evaluate the entire batch."
            attempts = deepcopy(getattr(client, "last_structured_attempt_details", []) or [])
            audit.append(dict(role="title_screen", retry=retry, items=len(ids), ids=ids,
                              errors={i:error for i in ids} if error else {},
                              seconds=round(perf_counter()-start,3),
                              usage=deepcopy(getattr(client, "last_usage", None)),
                              provider_attempts=attempts))
            if not error:
                verdicts.update(result)
                break
    return verdicts
