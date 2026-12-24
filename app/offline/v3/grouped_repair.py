"""Ownership-aware structural planning payloads for experimental V3."""
from collections import defaultdict


COORDINATED = (
    " Review each assigned target in its root hierarchy and return exactly one decision per target ID. "
    "Consider the combined effect of all moves and avoid reciprocal or conflicting operations. Unit IDs "
    "in owned_content belong exclusively to that node. Use reparent to move a child intact rather than "
    "splitting its units from its parent. Keep independent educational topics separate even when similar "
    "or adjacent. A child must be narrower than and within its parent's scope. Every moved unit must fit "
    "the destination; do not attach a chapter recap to one narrow topic. Separate mixed topics where "
    "the source supports it. Retain sound organization, and correct titles if the resulting scope needs it. "
    "Lacking an independent educational topic does not mean lacking educational value. Never exclude "
    "educational explanations, examples, exercises, learning activities, student instructions or "
    "assessment material. A guided-reading instruction that asks students to predict, record and "
    "revisit ideas is educational, even without its own topic. Retain educational material in place "
    "if no suitable destination exists. For mixed spans, preserve the educational material; exclude "
    "only a separately identified, wholly noneducational node such as a copyright notice, page "
    "number or running header. If uncertain, retain. "
    "Outside candidates are read-only evidence. Do not propose actions on unassigned nodes."
)


def groups(result, owners, targets, findings, input_rows, language, fences=None):
    nodes = {n["id"]:n for n in result["topics"]}
    children, owned, by_root = defaultdict(list), defaultdict(list), defaultdict(list)
    for n in nodes.values():
        children[n["parent_id"]].append(n["id"])
    for index, (unit, owner) in enumerate(zip(result["units"],owners,strict=True)):
        if owner is not None:
            owned[owner].append(dict(id=unit["id"], page=unit["page"], text=unit["text"],
                                     atomic_id=unit.get("atomic_id"), protected=unit.get("protected",False),
                                     joined_to_previous=bool(fences and fences[index])))
    def root(i):
        while nodes[i]["parent_id"] is not None:
            i=nodes[i]["parent_id"]
        return i
    def tree(i):
        n=nodes[i]
        return dict(id=i,title=n["title"],owned_content=owned[i],children=[tree(j) for j in children[i]])
    for i in targets:
        by_root[root(i)].append(i)
    for r, ids in by_root.items():
        refs=dict.fromkeys(ref["id"] for i in ids for ref in input_rows[i].get("context",[]))
        roots=children[None]
        k=roots.index(r)
        refs.update(dict.fromkeys(roots[max(0,k-1):k+2]))
        evidence=[dict(id=j,title=nodes[j]["title"],parent_id=nodes[j]["parent_id"],
                       source_sample=[dict(u,text=u["text"][:500]) for u in owned[j][:3]])
                  for j in refs if j in nodes and root(j)!=r]
        yield [dict(node_id=i,finding=findings[i]["reason"]) for i in ids],dict(
            language=language, root_hierarchy=tree(r), outside_candidates=evidence)
