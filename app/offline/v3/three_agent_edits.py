"""Deterministic edits for validated three-agent structural plans."""
from .chunker import _pack


def execute(result, cache, node, plan, candidates):
    def reject(reason):
        return dict(status="unresolved", reason=reason)

    if cache is None:
        return reject("packing_cache_unavailable")
    topics, units = result["topics"], result["units"]
    indexed = {t["id"]: t for t in topics}
    node_id, action, dest_id = node["id"], plan["status"], plan["destination_id"]
    if indexed.get(node_id) is not node or dest_id == node_id:
        return reject("invalid_source_or_destination_id")
    destination = indexed.get(dest_id)
    role = next((role for role, i in candidates.items() if i == dest_id), None)
    required = {"merge_previous": "previous", "merge_next": "following", "attach_to_parent": "parent"}
    if action in required and role != required[action]:
        return reject("destination_does_not_match_action")
    partial = action == "split_and_reattach"
    if partial and role not in {"previous", "following", "parent"}:
        return reject("split_destination_not_adjacent_or_parent")
    if action != "exclude" and destination is None:
        return reject("destination_missing")

    start, end = node["start"], node["end"]
    source_start, source_end = start, end
    children = [n for n in topics if n["parent_id"] == node_id]
    owners = list(cache["owners"])
    if partial:
        requested = set(plan["unit_ids"])
        indices = [i for i in range(start, end) if units[i]["id"] in requested and owners[i] == node_id]
        if len(indices) != len(requested):
            return reject("split_units_not_owned_by_source")
        if not indices:
            return reject("split_selects_no_source_units")
        start, end = indices[0], indices[-1]+1
        if indices != list(range(start, end)) or (start,end) == (source_start,source_end):
            return reject("split_must_select_a_proper_contiguous_span")
        if ((start != source_start and end != source_end) or (role == "previous" and start != source_start)
                or (role == "following" and end != source_end)):
            return reject("split_cannot_preserve_contiguous_source_remainder")
        for edge in (start, end):
            if source_start < edge < source_end:
                left, right = units[edge-1], units[edge]
                if (cache["fences"][edge] or left["paragraph_id"] == right["paragraph_id"]
                        or (left.get("atomic_id") and left.get("atomic_id") == right.get("atomic_id"))):
                    return reject("split_cuts_protected_source_unit")

    if role in {"previous", "following"}:
        if destination["parent_id"] != node["parent_id"] or destination["depth"] != node["depth"]:
            return reject("destination_is_not_a_same_level_sibling")
        if (role == "previous" and destination["end"] != start
                or role == "following" and destination["start"] != end):
            return reject("destination_is_not_contiguous")
    if role == "parent" and (node["parent_id"] != dest_id or not
                             destination["start"] <= start < end <= destination["end"]):
        return reject("destination_is_not_containing_parent")
    if not partial and action == "exclude" and (children or any(i != node_id for i in owners[start:end])):
        return reject("exclusion_contains_other_nodes")
    if not partial and role == "parent" and children:
        return reject("parent_attachment_would_remove_intermediate_hierarchy")

    if action == "exclude" and any(unit["protected"] for unit in units[start:end]):
        return reject("exclusion_would_remove_atomic_source_from_retrieval")

    new_owner = dest_id if action != "exclude" else None
    for i in range(start, end):
        if owners[i] == node_id:
            owners[i] = new_owner
    fences = [flag and i > 0 and owners[i-1] == owners[i] for i,flag in enumerate(cache["fences"])]
    chunks = [c for c in _pack(units, fences, owners, cache["count"], cache["limit"])
              if c["topic_id"] is not None]
    spans = {u["id"]: [] for u,owner in zip(units, owners) if owner is not None}
    for chunk in chunks:
        for span in chunk["source_spans"]:
            spans[span["unit_id"]].append((span["start"], span["end"]))
    for unit, owner in zip(units, owners):
        if owner is None:
            continue
        stop = 0
        for lo,hi in sorted(spans[unit["id"]]):
            if lo != stop:
                return reject("repack_lost_or_duplicated_source")
            stop = hi
        if stop != len(unit["text"]):
            return reject("repack_lost_or_duplicated_source")

    if role == "previous":
        destination["end"] = end
    elif role == "following":
        destination["start"] = start
    if partial:
        if start == source_start:
            node["start"] = end
        else:
            node["end"] = start
    else:
        for child in children:
            child["parent_id"] = dest_id
        topics.remove(node)
    if action == "exclude":
        result.setdefault("excluded_units", []).extend(
            dict(unit_id=u["id"], reason=plan["reason"]) for u in units[start:end]
        )
    topics.sort(key=lambda t: (t["start"],t["depth"]))
    cache["owners"] = owners
    result["chunks"] = chunks
    return dict(status="applied", action=action, destination=dest_id,
                unit_ids=[u["id"] for u in units[start:end]], reason=plan["reason"])
