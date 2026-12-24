"""Deterministic repair of verified experimental boundaries."""

import numpy as np

from app import config
from app.offline.semantic_chunker import count_tokens

from .chunker import _pack
from .paragraph_tools import NOTICE, _normalized


def previous_sibling(nodes, node):
    return next((t for t in reversed(nodes) if t["parent_id"] == node["parent_id"]
                 and t["id"] != node["id"] and t["end"] == node["start"]), None)


def apply_structure(result, cache, node, action, *, destination_id=None):
    nodes, units = result["topics"], result["units"]
    by_id = {node["id"]: node for node in nodes}
    if not cache or node["id"] not in by_id:
        return {"status": "unresolved", "reason": "repair_cache_or_node_unavailable"}
    lo, hi = node["start"], node["end"]
    children = [t for t in nodes if t["parent_id"] == node["id"]]
    owners = cache["owners"]
    if action == "exclude_noneducational":
        # Never exclude a subtree or content belonging to another logical node.
        if children or any(owner != node["id"] for owner in owners[lo:hi]):
            return {"status": "unresolved", "reason": "node_has_educational_descendants"}
        owners[lo:hi] = [None]*(hi-lo)
        result.setdefault("excluded_units", []).extend(
            dict(unit_id=unit["id"], reason="confirmed_noneducational") for unit in units[lo:hi]
        )
        destination, new_child, score, target = None, None, None, None
    elif action in {"attach_forward", "attach_parent"}:
        destination = by_id.get(destination_id)
        if not destination or destination is node or children or any(x != node["id"] for x in owners[lo:hi]):
            return {"status":"unresolved","reason":"unsafe_source_or_destination"}
        if action == "attach_forward":
            if destination["parent_id"] != node["parent_id"] or destination["start"] != hi:
                return {"status":"unresolved","reason":"destination_not_contiguous_following_sibling"}
            destination["start"] = lo
        elif destination["id"] != node["parent_id"] or not (
            destination["start"] <= lo < hi <= destination["end"]
        ):
            return {"status":"unresolved","reason":"destination_not_containing_parent"}
        owners[lo:hi] = [destination["id"]]*(hi-lo)
        new_child, score, target = None, None, None
    else:
        destination = previous_sibling(nodes, node)
        if destination is None or (destination_id is not None and destination["id"] != destination_id):
            return {"status": "unresolved", "reason": "no_contiguous_previous_sibling"}
        if node["parent_id"] and children:
            return {"status": "unresolved", "reason": "child_has_nested_topics"}
        if "vectors" not in cache:
            return {"status": "unresolved", "reason": "embedding_cache_unavailable"}

        def vector(indices):
            selected = [i for i in indices if not units[i].get("parser_heading")
                        and not units[i].get("media") and not NOTICE.fullmatch(units[i]["text"].strip())]
            if not selected:
                return None
            values = cache["vectors"][selected]
            if cache.get("weighting") == "tokens":
                values = values * np.asarray([max(1, cache["count"](units[i]["text"]))
                                              for i in selected])[:, None]
            return _normalized(values.sum(axis=0))

        previous_children = [t for t in nodes if t["parent_id"] == destination["id"] and t["end"] == lo]
        target = previous_children[-1] if not node["parent_id"] and previous_children else destination
        own_indices = [i for i in range(lo, hi) if owners[i] == node["id"]]
        right = vector(range(lo, hi))
        left = vector(range(destination["start"], lo))
        if left is None or right is None or float(left @ right) < config.SIMILARITY_THRESHOLD:
            return {"status": "unresolved", "reason": "educational_relationship_unconfirmed"}
        new_child, score = None, None
        owner = target["id"]
        if not node["parent_id"] and own_indices:
            centroid = vector(range(target["start"], target["end"]))
            incoming = vector(own_indices)
            if centroid is None or incoming is None:
                return {"status": "unresolved", "reason": "child_similarity_unavailable"}
            score = float(centroid @ incoming)
            if (score < cache["threshold"]
                    and count_tokens(" ".join(units[i]["text"] for i in own_indices))
                    > config.CHILD_MIN_TOKENS_MERGE):
                start, end = own_indices[0], own_indices[-1]+1
                if len(own_indices) != end-start:
                    return {"status": "unresolved", "reason": "noncontiguous_parent_body"}
                new_child = dict(node, id=node["id"]+"-recovered", start=start, end=end, depth=2,
                                 parent_id=destination["id"], title="Recovered topic",
                                 title_source="evaluation_label")
                nodes.append(new_child)
                owner = new_child["id"]
        if new_child is None and own_indices:
            if target is not destination and own_indices != list(range(lo, own_indices[-1]+1)):
                return {"status": "unresolved", "reason": "noncontiguous_parent_body"}
            target["end"] = max(target["end"], own_indices[-1]+1)
        destination["end"] = hi
        for child in children:
            child["parent_id"] = destination["id"]
        for i in own_indices:
            owners[i] = owner
        # Cache the updated centroids without writing them to the report.
        cache.setdefault("centroids", {})[destination["id"]] = vector(range(destination["start"], hi))
        if new_child:
            cache["centroids"][new_child["id"]] = vector(own_indices)
        elif target is not destination:
            cache["centroids"][target["id"]] = vector(range(target["start"], target["end"]))
    nodes.remove(node)
    nodes.sort(key=lambda item: (item["start"], item["depth"]))
    fences = [f and i > 0 and owners[i-1] == owners[i] for i, f in enumerate(cache["fences"])]
    result["chunks"] = [c for c in _pack(units, fences, owners, cache["count"], cache["limit"])
                        if c["topic_id"] is not None]
    return dict(status="applied", action=action, destination=destination["id"] if destination else None,
                new_child=new_child["id"] if new_child else None, child_similarity=score,
                affected=[x for x in (destination["id"] if destination else None,
                                      new_child["id"] if new_child else
                                      target["id"] if target and target is not destination else None) if x])
