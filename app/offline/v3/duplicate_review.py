"""Source-exact consolidation and batched review of matching educational titles."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .arabic_support import comparison_key
from .scope_edits import execute_flexible, source_indices


def title_key(title):
    return " ".join(title.split()).casefold()


class DuplicateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    status: Literal["same_material", "different_material", "unresolved"]
    reason: str
    parent_title: str | None
    child_title: str | None

    @model_validator(mode="after")
    def check_titles(self):
        if not self.reason.strip():
            raise ValueError("A specific reason is required")
        if self.status == "different_material":
            parent = title_key(self.parent_title or "")
            child = title_key(self.child_title or "")
            if not parent or not child or parent == child:
                raise ValueError("Different material requires two distinct, nonblank titles")
        elif self.parent_title is not None or self.child_title is not None:
            raise ValueError("Supply new titles only for different material")
        return self


class DuplicateBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[DuplicateDecision]


PROMPT = (
    "Compare the complete quoted parent and child content. Distinguish substantive differences from "
    "running headers, page numbers, copyright, and formatting. If the child has no independently scoped "
    "educational material and both teach the same content, return same_material; all source will remain "
    "retrievable under the parent. A child covering a real subset of a broader parent is different_material, "
    "even though its text may also appear inside the parent's span. Give two grounded titles that "
    "distinguish broad section from specific subsection in the requested language. Preserve important "
    "concepts and specificity. If uncertain, use unresolved. Supply a short reason and null titles "
    "except for different_material."
)


def exact_match(parent_content, child_content, sample):
    return (sample(parent_content) == sample(child_content)
            and [u["id"] for u in parent_content] == [u["id"] for u in child_content])


def compare_duplicates(result, cache, language, sample, call, rename, audit, reviewed, *, arabic_support=False):
    key = comparison_key if arabic_support else title_key
    def candidates():
        nodes = {n["id"]:n for n in result["topics"]}
        return [(nodes[n["parent_id"]], n) for n in nodes.values()
                if n["parent_id"] in nodes and
                key(nodes[n["parent_id"]]["title"]) == key(n["title"])]

    def content(node):
        return [result["units"][i] for i in source_indices(node)]

    def consolidate(child, parent, reason):
        return execute_flexible(result, cache, child, dict(status="attach_to_parent",
            destination_id=parent["id"], unit_ids=[], reason=reason))

    # Rebuild candidates after each mechanical collapse because descendants may change parent.
    exhausted = set()
    while True:
        match = next(((p,c) for p,c in candidates() if c["id"] not in exhausted
                      and exact_match(content(p), content(c), sample)), None)
        if match is None:
            break
        parent, child = match
        outcome = consolidate(child, parent, "Same ordered source units and matching edge sentences.")
        exhausted.add(child["id"])
        audit.append(dict(parent_id=parent["id"], node_id=child["id"], method="exact", **outcome))

    rows, snapshots = [], {}
    for parent, child in candidates():
        if child["id"] in exhausted:
            continue
        sig = (parent["id"], child["id"], parent["title"], child["title"],
               tuple(source_indices(parent)), tuple(source_indices(child)))
        if sig in reviewed:
            continue
        reviewed.add(sig)
        snapshots[child["id"]] = sig
        rows.append(dict(node_id=child["id"], parent_id=parent["id"], language=language,
                         parent_title=parent["title"], child_title=child["title"],
                         parent_content=[dict(unit_id=u["id"],text=u["text"]) for u in content(parent)],
                         child_content=[dict(unit_id=u["id"],text=u["text"]) for u in content(child)]))
    decisions = call(rows, "verify_duplicate", 2, DuplicateBatch, DuplicateDecision, PROMPT)
    for i,sig in snapshots.items():
        parent_id = sig[0]
        nodes = {n["id"]:n for n in result["topics"]}
        parent, child = nodes.get(parent_id), nodes.get(i)
        decision = decisions.get(i)
        if not decision:
            outcome = dict(status="unresolved", reason="duplicate_decision_unavailable")
        elif (not parent or not child or child["parent_id"] != parent_id or
              (parent["title"],child["title"],tuple(source_indices(parent)),tuple(source_indices(child))) != sig[2:]):
            outcome = dict(status="unresolved", reason="stale_duplicate_comparison")
        elif decision["status"] == "same_material":
            outcome = consolidate(child, parent, decision["reason"])
        elif decision["status"] == "different_material":
            rename(parent, decision["parent_title"], decision["reason"])
            rename(child, decision["child_title"], decision["reason"])
            outcome = dict(status="retitled", reason=decision["reason"])
        else:
            outcome = dict(status="unresolved", reason=decision["reason"])
        audit.append(dict(parent_id=parent_id, node_id=i, method="agent", decision=decision, **outcome))
