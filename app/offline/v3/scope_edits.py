"""Finalize constructed topic scopes and execute source-preserving hierarchy edits."""
from collections import defaultdict
from itertools import groupby

from .chunker import _pack
from .scheduling import timed


def materialize_scopes(candidates, owners):
    """Materialize planned spans, mapping identical nested scopes to their parent."""
    topics = {}
    aliases = {}
    for candidate in candidates:
        parent = aliases.get(candidate["parent_id"], candidate["parent_id"])
        enclosing = topics.get(parent)
        # Bounds are half-open indices into the same immutable source-unit sequence.
        if enclosing and (candidate["start"], candidate["end"]) == (enclosing["start"], enclosing["end"]):
            aliases[candidate["id"]] = parent
            continue
        topics[candidate["id"]] = dict(candidate, parent_id=parent,
                                       depth=enclosing["depth"]+1 if enclosing else 1)
    return list(topics.values()), [aliases.get(owner, owner) for owner in owners]


def source_indices(node):
    for start, end in node.get("source_ranges", [(node["start"], node["end"])]):
        yield from range(start, end)


def pack_repaired(units, owners, cache):
    fences = [flag and i > 0 and owners[i-1] == owners[i]
              for i, flag in enumerate(cache["fences"])]
    with timed("final_retrieval_packing"):
        return [chunk for chunk in _pack(units, fences, owners, cache["count"], cache["limit"])
                if chunk["topic_id"] is not None]


def validate_repaired_pack(units, owners, chunks, cache):
    """Validate the canonical stream separately from retrieval-only overlap."""
    from .sizing import add_overlap

    retained = [(unit, owner) for unit, owner in zip(units, owners) if owner is not None]
    position = offset = 0
    previous_chunk = previous_unit = None
    by_index = {unit["id"]: i for i, unit in enumerate(units)}
    chunk_ids = set()
    for chunk in chunks:
        spans = chunk["source_spans"]
        if not spans or chunk["id"] in chunk_ids:
            raise ValueError("repack_invalid_chunk")
        chunk_ids.add(chunk["id"])
        parts = []
        paragraph = None
        pages = []
        for span in spans:
            if position >= len(retained):
                raise ValueError("repack_lost_or_duplicated_source")
            unit, owner = retained[position]
            start, end = span["start"], span["end"]
            if (span["unit_id"] != unit["id"] or chunk["topic_id"] != owner
                    or start != offset or not start < end <= len(unit["text"])):
                raise ValueError("repack_lost_or_duplicated_source")
            index = by_index[unit["id"]]
            if (previous_chunk != chunk["id"] and previous_unit == index - 1
                    and index > 0 and cache["fences"][index] and owners[index-1] == owner):
                raise ValueError("repack_split_protected_boundary")
            if unit["protected"] and (start or end != len(unit["text"])):
                raise ValueError("repack_split_protected_unit")
            if parts and start == 0 and paragraph != unit["paragraph_id"]:
                parts.append("\n\n")
            parts.append(unit["text"][start:end])
            paragraph = unit["paragraph_id"]
            if unit["page"] is not None:
                pages.append(unit["page"])
            previous_chunk, previous_unit = chunk["id"], index
            if end == len(unit["text"]):
                position += 1
                offset = 0
            else:
                offset = end
        if (chunk["text"] != "".join(parts)
                or chunk["unit_ids"] != list(dict.fromkeys(span["unit_id"] for span in spans))
                or chunk["pages"] != list(dict.fromkeys(pages))):
            raise ValueError("repack_invalid_canonical_chunk")
    if position != len(retained):
        raise ValueError("repack_lost_or_duplicated_source")

    expected = [{k: v for k, v in chunk.items() if k not in {"overlap", "retrieval_text"}}
                for chunk in chunks]
    # Excluded chunks still occupy physical ID positions in the packer and break overlap.
    for _, group in groupby(enumerate(expected), lambda item: int(item[1]["id"].rsplit("-", 1)[1]) - item[0]):
        add_overlap([chunk for _, chunk in group], cache["limit"], cache["count"])
    if expected != chunks:
        raise ValueError("repack_invalid_overlap")


def execute_flexible(result, cache, node, plan):
    def reject(reason):
        return dict(status="unresolved", reason=reason)

    if cache is None:
        return reject("packing_cache_unavailable")
    units = result["units"]
    topics = {n["id"]: dict(n) for n in result["topics"]}
    owners = list(cache["owners"])
    source, target, action = node["id"], plan["destination_id"], plan["status"]
    if source not in topics or target == source or (target is not None and target not in topics):
        return reject("invalid_source_or_destination_id")
    if action not in {"reparent", "exclude"} and target is None:
        return reject("destination_missing")
    prior_parent = node["parent_id"]
    selected = [i for i, owner in enumerate(owners) if owner == source]
    children = [n for n in topics.values() if n["parent_id"] == source]

    if action == "reparent":
        if target == prior_parent:
            return reject("hierarchy_already_matches_plan")
        topics[source]["parent_id"] = target
    else:
        if action == "split_and_reattach":
            requested = set(plan["unit_ids"])
            selected = [i for i in selected if units[i]["id"] in requested]
            if len(selected) != len(requested) or not selected:
                return reject("split_units_not_owned_by_source")
            if len(selected) == sum(owner == source for owner in owners) and not children:
                return reject("split_has_no_remainder")
            moved = set(selected)
            for i in range(1, len(units)):
                if (i in moved) == (i-1 in moved):
                    continue
                left, right = units[i-1], units[i]
                if (cache["fences"][i] or left["paragraph_id"] == right["paragraph_id"]
                        or (left.get("atomic_id") and left["atomic_id"] == right.get("atomic_id"))):
                    return reject("split_cuts_protected_source_unit")
        elif action == "exclude":
            if children or any(units[i]["protected"] for i in selected):
                return reject("exclusion_contains_descendants_or_atomic_source")
        if action != "split_and_reattach":
            for child in children:
                child["parent_id"] = target
            del topics[source]
        for i in selected:
            owners[i] = target

    ancestors = {}
    for i in topics:
        path = [i]
        parent = topics[i]["parent_id"]
        while parent is not None:
            if parent in path or parent not in topics:
                return reject("hierarchy_cycle_or_missing_parent")
            path.append(parent)
            parent = topics[parent]["parent_id"]
        ancestors[i] = path

    membership = defaultdict(list)
    for idx, owner in enumerate(owners):
        if owner is not None:
            if owner not in ancestors:
                return reject("source_owner_missing")
            for i in ancestors[owner]:
                membership[i].append(idx)
    for i, topic in topics.items():
        indices = membership[i]
        if not indices:
            return reject("operation_would_leave_empty_topic")
        ranges = []
        for _, group in groupby(enumerate(indices), lambda row: row[1]-row[0]):
            group_indices = [idx for _, idx in group]
            ranges.append([group_indices[0], group_indices[-1]+1])
        topic.update(start=indices[0], end=indices[-1]+1, depth=len(ancestors[i]), source_ranges=ranges)

    chunks = result["chunks"]
    if owners != cache["owners"] and not cache.get("defer_packing"):
        chunks = pack_repaired(units, owners, cache)
        spans = defaultdict(list)
        for chunk in chunks:
            for span in chunk["source_spans"]:
                spans[span["unit_id"]].append((span["start"], span["end"]))
        for unit, owner in zip(units, owners):
            stop = 0
            for lo, hi in sorted(spans[unit["id"]]):
                if lo != stop:
                    return reject("repack_lost_or_duplicated_source")
                stop = hi
            if stop != (len(unit["text"]) if owner is not None else 0):
                return reject("repack_lost_or_duplicated_source")

    result["topics"][:] = sorted(topics.values(), key=lambda t: (t["start"], t["depth"]))
    result["chunks"] = chunks
    cache["owners"] = owners
    if action == "exclude":
        result.setdefault("excluded_units", []).extend(
            dict(unit_id=units[i]["id"], reason=plan["reason"]) for i in selected
        )
    moved_indices = list(source_indices(node)) if action == "reparent" else selected
    return dict(status="applied", action=action, destination=target, previous_parent=prior_parent,
                unit_ids=[units[i]["id"] for i in moved_indices], reason=plan["reason"])
