from __future__ import annotations

import math

from app.config import EMBEDDING_BATCH_SIZE
from app.offline.openrouter_embeddings import embed


def device_name() -> str:
    return "openrouter"


def dense_vector(texts: list[str]) -> list[list[float]]:
    """Embed paragraphs and sentences for semantic chunking."""
    return embed(texts, batch_size=EMBEDDING_BATCH_SIZE)


def cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two dense vectors (range roughly -1..1)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
