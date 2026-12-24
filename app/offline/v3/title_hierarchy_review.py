"""Title and relationship context for the experimental hierarchy review."""
from collections import Counter
import re

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .redesign import Screening


class HierarchyScreening(Screening):
    related_node_ids: list[str] = Field(max_length=3)

    @model_validator(mode="after")
    def check_references(self):
        if self.status == "accepted" and self.related_node_ids:
            raise ValueError("Accepted titles must have no related node IDs")
        if len(set(self.related_node_ids)) != len(self.related_node_ids):
            raise ValueError("Related node IDs must be unique")
        return self


class HierarchyScreenBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[HierarchyScreening]


TITLE_CRITERIA = (
    "Check for exact or semantic repetition across nodes, redundant parent-child titles, misplaced "
    "child topics, and wording repeated within one title. Repeated chapter labels can be legitimate "
    "in distinct contexts; flag a likely redundant topic, not every match. Overfitting and underfitting "
    "are related peers, not one a subtype of the other. Screen for cover or publisher matter, navigation, "
    "contents lists, stray markup and cross-references; a meaningful chapter title can include a part number. "
    "Flag likely OCR or Arabic/scientific terminology corruption without guessing the original: دورة كرس "
    "may be a corrupted term; دورة كربس is a valid short heading. Flag vague labels or unrelated concepts "
    "joined without a clear educational link; Gravity is specific despite its length. Distinguish a teaching "
    "heading like What Is Machine Learning? from a multiple-choice stem, instructions such as Complete "
    "the diagram, indirect tasks such as Materials Required, and figure captions, table headers or diagram "
    "labels presented as independent topics. A concept can also be a figure label; flag ambiguity, not "
    "a confirmed defect. Replacement titles must be concise, grounded, in the requested language, and "
    "resolve the flagged issue without introducing another one."
)
TITLE_PROMPT = (
    "Screen the quoted titles and actual relationships, using context rows only as evidence. "
    + TITLE_CRITERIA +
    " Return one row per requested ID only. accepted means plausible and requires null reason and []. "
    "suspicious means possible defect and requires a brief specific reason. For relationship issues "
    "give up to three supplied related_node_ids; use [] for title-only issues. Do not confirm defects or propose repairs."
)
CONTENT_GUIDANCE = (
    " Investigate the specific flag using the related titles and available evidence. A repeated title can "
    "mean legitimate repetition, different topics needing clearer titles, or duplicated content; a "
    "misplaced child needs structural review if confirmed. Request more context if source evidence is needed. "
    + TITLE_CRITERIA
)
REPAIR_GUIDANCE = (
    " Compare the related source excerpts, existing hierarchy and complete problematic span. Distinguish "
    "legitimate repetitions from redundant content, misplaced topics from caption or exercise material, "
    "and title flaws from boundary flaws. Related nodes are evidence; only the supplied previous, following "
    "or parent candidates are supported destinations. If correction needs a destination or operation "
    "outside the allowed set, return unresolved instead of forcing a move. " + TITLE_CRITERIA
)


def title_row(node):
    return {key: node[key] for key in ("id", "title", "parent_id", "depth")}


def hierarchy_rows(nodes):
    groups = {}
    for node in nodes.values():
        groups.setdefault(node["parent_id"], []).append(node)
    tokens = {i: Counter(re.findall(r"[^\W_]+", n["title"].casefold()))
              for i,n in nodes.items()}
    for i,node in nodes.items():
        parent = nodes.get(node["parent_id"])
        siblings = groups[node["parent_id"]]
        position = siblings.index(node)
        context = {}

        def add(candidate, relationship):
            if candidate is not None and candidate["id"] != i:
                context.setdefault(candidate["id"], dict(title_row(candidate), relationship=relationship))

        add(parent, "parent")
        add(nodes.get(parent["parent_id"]) if parent else None, "grandparent")
        for sibling in siblings[max(0, position-3):position+4]:
            add(sibling, "sibling")
        for child in groups.get(i, [])[:5]:
            add(child, "child")

        # Lexical retrieval only: these are reference titles for the model, not duplicate verdicts.
        def similarity(other_id):
            other = tokens[other_id]
            return 2 * (tokens[i] & other).total() / max(1, tokens[i].total()+other.total())

        matches = sorted((j for j in nodes if j != i and j not in context and similarity(j) > 0),
                         key=similarity, reverse=True)
        for match in matches[:4]:
            add(nodes[match], "other_title")
        yield dict(node_id=i, title=node["title"], parent_id=node["parent_id"], depth=node["depth"],
                   context=list(context.values()))


def check_references(verdict, row):
    if not set(verdict["related_node_ids"]) <= {n["id"] for n in row["context"]}:
        raise ValueError("Related node IDs must come from the requested node's context")


SCOPE_PRINCIPLE = (
    " A subsection must represent a concept that belongs within the educational scope of its "
    "parent. Two related concepts do not necessarily have a parent-child relationship."
)
