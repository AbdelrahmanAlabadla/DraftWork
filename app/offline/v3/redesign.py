"""Two-stage heading review and deterministic recovery for experimental V3."""

from hashlib import sha256
from typing import Literal
import json
import re

from pydantic import BaseModel, ConfigDict, model_validator

from .json_batches import batches
from .chunker import EXERCISE_DIRECTIVE, invalid_heading
from .structural_repair import apply_structure, previous_sibling
from .titles import _representative, _bounded, _valid_title


class Screening(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    status: Literal["accepted", "suspicious"]
    reason: str | None

    @model_validator(mode="after")
    def verify_shape(self):
        if (self.status == "accepted" and self.reason is not None
                or self.status == "suspicious" and not (self.reason or "").strip()):
            raise ValueError("Accepted requires null reason; suspicious requires a concise reason")
        return self


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    status: Literal["accepted", "replace_title", "incorrect_chunk_boundary", "noneducational_only",
                    "supplementary_content", "needs_more_context", "unresolved"]
    reason: str | None
    new_title: str | None
    attachment: Literal["backward", "forward", "parent"] | None = None
    destination_id: str | None = None
    context_request: Literal["title_evidence", "following_content", "structural_context"] | None = None

    @model_validator(mode="after")
    def verify_shape(self):
        if (self.status == "accepted" and self.reason is not None
                or self.status != "accepted" and not (self.reason or "").strip()):
            raise ValueError("Accepted requires null reason; other decisions require a reason")
        if (self.status == "replace_title" and not (self.new_title or "").strip()
                or self.status != "replace_title" and self.new_title is not None):
            raise ValueError("Only replace_title may have a nonempty new_title")
        if bool(self.attachment) != bool(self.destination_id) or (
            self.attachment and self.status not in {"incorrect_chunk_boundary", "supplementary_content"}
        ):
            raise ValueError("Attachment direction and destination must accompany a structural decision")
        if (self.status == "needs_more_context") != (self.context_request is not None):
            raise ValueError("Only needs_more_context requires a context_request")
        return self


class ScreenBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[Screening]


class DecisionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[Decision]


SCREEN_PROMPT = (
    "Screen textbook headings by wording alone. Return accepted with reason null for a plausible heading, "
    "including a short meaningful title. Return suspicious with a short reason for placeholders, fragments, "
    "publication metadata, activity instructions, captions, or vague labels. Do not propose titles."
)
DECIDE_PROMPT = (
    "Review the source as quoted data. First identify what it represents and whether it belongs as an "
    "independent educational topic. Only then assess the heading. Never fix a structural problem by "
    "renaming the node. accepted: accurate title for a valid topic (reason null). replace_title: valid "
    "topic with an inaccurate or vague title; supply a concise source-grounded heading in the requested language. "
    "incorrect_chunk_boundary: educational material incorrectly separated or attached. "
    "supplementary_content: figure, table, exercise or activity supporting another topic. "
    "noneducational_only: every unit is noneducational. needs_more_context: inadequate evidence; set "
    "context_request to title_evidence for more sentences, following_content for a detached heading, or "
    "structural_context to inspect the whole node and preceding context. After expansion return unresolved "
    "if still uncertain. For attachment provide attachment backward, forward or parent, and destination_id from the supplied context. Use null for both otherwise. A spam-training figure caption and a complete-the-diagram instruction are supplementary; "
    "a heading-only line introducing the next explanation may be a boundary problem. Linear Regression "
    "accurately naming a regression lesson is accepted. Return every node ID, null new_title except on "
    "replace_title, null context_request except on needs_more_context, and a short reason except on accepted."
)
ACTIONS = {"incorrect_chunk_boundary": "merge_previous",
           "supplementary_content": "merge_previous",
           "noneducational_only": "exclude_noneducational"}


def _snapshot(result, node):
    return sha256(json.dumps([node["id"], node["title"], node["parent_id"],
        result["units"][node["start"]:node["end"]]], ensure_ascii=False,
        sort_keys=True).encode()).hexdigest()


def _row(result, node, reason, language, expanded):
    units, topics = result["units"], result["topics"]
    own = units[node["start"]:node["end"]]
    children = [t for t in topics if t["parent_id"] == node["id"]]
    row = dict(node_id=node["id"], title=node["title"], reason=reason, language=language)
    if children and node["depth"] == 1:
        row["subsections"] = [
            dict(title=t["title"], sentences=_representative(units[t["start"]:t["end"]]))
            for t in children
        ]
    else:
        row["sentences"] = _representative(own)
    if expanded:
        text = "\n\n".join(u["text"] for u in own)
        row["content"] = _bounded(text, 14000)
        row["content_is_complete"] = len(text) <= 14000
        previous = previous_sibling(topics, node)
        if previous:
            row["preceding"] = dict(title=previous["title"],
                content=" ".join(u["text"] for u in units[previous["start"]:previous["end"]])[-1600:])
    return row


def structural_risks(result, node):
    units = result["units"][node["start"]:node["end"]]
    risks = []
    if node["title_source"] == "source_heading" and not _six_sentences(units):
        risks.append("heading_without_explanation")
    if (units and (units[0].get("media") or units[0].get("role") == "table"
                    or invalid_heading(units[0]["text"]))):
        risks.append("source_boundary_role")
    media = sum(bool(u.get("media") or u.get("role") == "table") for u in units)
    if media and (media * 2 >= len(units) or (len(units)>1 and units[1].get("role")=="table")):
        risks.append("media_led_node")
    if any(t["parent_id"] == node["id"] and t["end"] == node["end"]
           and 0 <= t["start"]-node["start"] <= 1 for t in result["topics"]):
        risks.append("nearly_identical_nested_span")
    return risks


def _expanded_row(result, node, finding, language):
    kind = finding["context_request"]
    row = dict(node_id=node["id"], title=node["title"], language=language, previous_finding=finding)
    own = result["units"][node["start"]:node["end"]]
    if kind != "following_content" and not _six_sentences(own):
        kind = "following_content"
    row["provided_context"] = kind
    if kind == "title_evidence":
        units = result["units"][node["start"]:node["end"]]
        row["sentences"] = _six_sentences(units)
    if kind in {"following_content", "structural_context"}:
        units = result["units"]
        end = node["end"]
        next_index = next((i for i in range(end, len(units)) if units[i].get("role") == "content"
                           and units[i]["text"].strip()), None)
        if next_index is not None:
            owners = [t for t in result["topics"] if t["start"] <= next_index < t["end"]]
            owner = max(owners, key=lambda t:t["depth"], default=None)
            stop = owner["end"] if owner else len(units)
            row["following"] = {
                "node_id": owner["id"] if owner else None,
                "title": owner["title"] if owner else None,
                "sentences": _six_sentences(units[next_index:min(stop, next_index+12)]),
            }
        row["heading_source"] = [u["text"] for u in units[node["start"]:end]][:2]
    if kind in {"structural_context", "following_content"}:
        previous = previous_sibling(result["topics"], node)
        parent = next((t for t in result["topics"] if t["id"] == node["parent_id"]), None)
        for key, target in (("preceding",previous),("parent",parent)):
            if target:
                row[key] = dict(node_id=target["id"], title=target["title"])
        if previous:
            row["preceding"]["content"] = " ".join(u["text"] for u in result["units"][previous["start"]:previous["end"]])[-1600:]
        if kind == "structural_context":
            body = "\n\n".join(u["text"] for u in own)
            row.update(content=_bounded(body,14000), content_is_complete=len(body)<=14000)
    return row


def _six_sentences(units):
    pieces = [p.strip() for u in units if u.get("role") == "content"
              and not u.get("media") and not u.get("parser_heading")
              for p in re.split(r"(?<=[.!?\u061f])\s+|\n+", u["text"])]
    meaningful = [p[:500] for p in pieces if len(p.split()) >= 5
                  and not EXERCISE_DIRECTIVE.match(p)]
    return meaningful[:6]


def unsuitable_replacement(title):
    if re.match(r"^\s*(?:figure|fig\.?)\s+[A-Z]\d+\.\d+\b", title, re.I):
        return "caption"
    prefix = r"^\s*تعليمات\s+النشاط\s*[:\uff1a]\s*"
    stripped = re.sub(prefix, "", title)
    if stripped != title and EXERCISE_DIRECTIVE.match(stripped):
        return "exercise_directive"
    category = invalid_heading(title)
    if category == "instruction" and not EXERCISE_DIRECTIVE.match(title.strip()):
        return None
    return category


def apply_decision(result, cache, node, decision, snapshot, language, *, structural, complete=True, authorized=None):
    if (decision["node_id"] != node["id"] or not any(t is node for t in result["topics"])
            or _snapshot(result, node) != snapshot):
        return {"status": "unresolved", "reason": "stale_or_unrequested_node"}
    status = decision["status"]
    if status == "accepted":
        return {"status": "accepted"}
    if status == "replace_title":
        title = decision["new_title"]
        if not _valid_title(title, language) or unsuitable_replacement(title):
            return {"status": "unresolved", "reason": "invalid_replacement_title"}
        before = node["title"]
        node.update(title=title.strip(), title_source="repaired")
        return dict(status="applied", before=before, after=node["title"], reason=decision["reason"])
    if status in ACTIONS and structural:
        if status == "noneducational_only" and not complete:
            return {"status": "unresolved", "reason": "cannot_exclude_from_partial_evidence"}
        direction = decision.get("attachment")
        destination = decision.get("destination_id")
        if direction == "forward" and re.search(
            r"\b(?:following|next|destination|target)\s+(?:content|node|section|topic)\s+"
            r"(?:is|covers|introduces|describes)\s+(?:an?\s+)?(?:unrelated|different)\b",
            decision.get("reason") or "", re.I,
        ):
            return {"status": "unresolved", "reason": "forward_relationship_contradicts_verdict"}
        if authorized is not None and status != "noneducational_only" and (
                not direction or authorized.get(direction) != destination):
            return {"status":"unresolved","reason":"destination_not_supported_by_supplied_context"}
        action = {"forward":"attach_forward", "parent":"attach_parent"}.get(direction,ACTIONS[status])
        return apply_structure(result, cache, node, action, destination_id=destination)
    return {"status": "unresolved", "reason": decision["reason"] or status}


def review_titles(result, language, client_factory, *, cache=None, only=None, structural=True, dispatch=None):
    audit = dict(initial={}, verification={}, replacements={}, unresolved={}, structural_repairs={},
                 requests=[], context_requests=[], context_request_types={})
    by_id = {n["id"]: n for n in result["topics"] if only is None or n["id"] in only}
    snapshots = {i: _snapshot(result,n) for i,n in by_id.items()}
    kwargs = {"dispatch": dispatch} if dispatch else {}
    initial = audit["initial"] = batches(client_factory("validate"), [
        dict(node_id=i, title=n["title"]) for i,n in by_id.items()
    ], 12, ScreenBatch, Screening, "results", SCREEN_PROMPT, "validate", audit["requests"], **kwargs)
    pending = {i:v["reason"] for i,v in initial.items() if v["status"]=="suspicious"}
    audit["structural_screen"] = {i:risks for i,n in by_id.items() if (risks:=structural_risks(result,n))}
    for i, risks in audit["structural_screen"].items():
        pending[i] = "; ".join(filter(None,(pending.get(i), "Structural cues: "+", ".join(risks))))
    audit["unresolved"].update({i:"screening_unavailable" for i in by_id.keys()-initial.keys()})
    decisions = {}
    expanded_rows = {}
    for expanded in (False, True):
        if not pending:
            break
        rows = [
            _expanded_row(result, by_id[i], why, language) if expanded else
            _row(result, by_id[i], why, language, False)
            for i,why in pending.items()
        ]
        if expanded:
            expanded_rows = {r["node_id"]:r for r in rows}
        returned = batches(client_factory("verify"), rows, 3, DecisionBatch, Decision, "results",
                           DECIDE_PROMPT, "verify_expanded" if expanded else "verify",
                           audit["requests"], **kwargs)
        audit["unresolved"].update({i:"verification_unavailable" for i in pending.keys()-returned.keys()})
        pending = {}
        for i,v in returned.items():
            if not expanded and (v["status"] == "needs_more_context" or (structural and v["status"] in ACTIONS)):
                kind = v.get("context_request") or "structural_context"
                pending[i] = dict(v, context_request=kind)
                audit["context_request_types"][i] = kind
                audit["context_requests"].append(i)
            else:
                decisions[i] = v
    audit["verification"] = decisions
    for i,v in decisions.items():
        row = expanded_rows.get(i,{})
        allowed = {direction:row.get(key,{}).get("node_id")
                   for direction,key in (("backward","preceding"),("forward","following"),("parent","parent"))}
        if row.get("provided_context") == "following_content":
            allowed.pop("backward",None)
        audit["unresolved"].pop(i,None)
        outcome = apply_decision(result, cache, by_id[i], v, snapshots[i], language,
                                 structural=structural and audit["context_request_types"].get(i) in {"structural_context","following_content"},
                                 authorized=allowed,
                                 complete=expanded_rows.get(i,{}).get("content_is_complete",False))
        if v["status"] in ACTIONS:
            audit["structural_repairs"][i] = outcome
        if outcome["status"] == "unresolved":
            audit["unresolved"][i] = outcome["reason"]
        elif v["status"] == "replace_title":
            audit["replacements"][i] = outcome
    return audit
