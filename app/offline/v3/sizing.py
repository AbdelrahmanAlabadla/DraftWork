"""Production sizing behavior adapted to experimental logical boundaries."""

from app import config
from app.offline import semantic_chunker as production


def merge_short(cuts, decisions, units, *, child):
    floor = config.CHILD_MIN_TOKENS_MERGE if child else config.PARENT_MERGE_TOKENS
    cap = max(1, int(config.CHILD_MAX_SIZE / config.WORDS_PER_TOKEN))
    groups = []
    for lo, hi in zip(cuts, [*cuts[1:], len(units)]):
        words = sum(production.count_words(text) for text in units[lo:hi])
        groups.append([lo, hi, words])

    def short(group):
        tokens = int(group[2] * config.WORDS_PER_TOKEN)
        return tokens <= floor if child else tokens < floor

    def join(left, right):
        boundary = right[0]
        if decisions[boundary]["reason"] != "centroid_transition":
            return False
        if child and left[2] + right[2] > cap:
            return False
        decisions[boundary]["reason"] = "small_group_merged"
        decisions[boundary]["merge_floor_estimated_tokens"] = floor
        left[1] = right[1]
        left[2] += right[2]
        return True

    result = []
    for group in groups:
        if result and short(group) and join(result[-1], group):
            continue
        result.append(group)
    # A short leading group within a structural region folds forward.
    i = 0
    while i + 1 < len(result):
        if (decisions[result[i][0]]["reason"] in {"start", "source_heading"}
                and short(result[i]) and join(result[i], result[i+1])):
            result.pop(i+1)
        i += 1
    return [group[0] for group in result]


def add_overlap(chunks, limit, count_tokens):
    previous = None
    cap = max(1, int(config.CHILD_MAX_SIZE / config.WORDS_PER_TOKEN))
    for current in chunks:
        if previous and previous["topic_id"] == current["topic_id"]:
            last = production._last_sentence_of(previous["text"])
            if last and last not in current["text"]:
                candidate = f"{last} {current['text']}"
                if production.count_words(candidate) <= cap and count_tokens(candidate) <= limit:
                    current["overlap"] = {
                        "from_chunk_id": previous["id"], "text": last,
                        "page_candidates": previous["pages"],
                    }
                    current["retrieval_text"] = candidate
        previous = current
