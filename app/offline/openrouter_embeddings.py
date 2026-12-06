"""OpenRouter dense BGE-M3 embeddings for semantic chunking."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import math
import os
from threading import BoundedSemaphore, Lock
import time

import httpx

from app import config
from app.logging_conf import get_logger

MODEL = "baai/bge-m3"
URL = "https://openrouter.ai/api/v1/embeddings"
DIMENSION = 1024
MAX_BATCH_SIZE = 512
MAX_REQUEST_TOKENS = 32_768
# Use the model's 8K window, including tokenizer special tokens.
MAX_CONTEXT_TOKENS = 8192
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_request_slots = BoundedSemaphore(20)
_request_lock = Lock()
_in_flight = 0
logger = get_logger("EMBEDDING")


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer

    bundled_path = os.environ.get("BGE_M3_TOKENIZER_PATH")
    if bundled_path:
        return AutoTokenizer.from_pretrained(bundled_path, local_files_only=True)
    return AutoTokenizer.from_pretrained(
        "BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181"
    )


def _prepare_inputs(texts: list[str]) -> list[list[tuple[str, int]]]:
    """Preserve the exact input text even when it needs several model windows."""
    tokenizer = _tokenizer()
    limit = MAX_CONTEXT_TOKENS - tokenizer.num_special_tokens_to_add()

    def split(text: str, offsets: list[tuple[int, int]]) -> list[tuple[str, int]]:
        if len(offsets) <= limit:
            return [(text, max(1, len(offsets)))]
        # Re-tokenize both exact slices because tokenization can change at a boundary.
        boundary = offsets[limit][0]
        if not 0 < boundary < len(text):
            boundary = len(text) // 2
        if boundary == 0:
            raise RuntimeError("Embedding input cannot fit within the BGE-M3 context window")
        parts = [text[:boundary], text[boundary:]]
        spans = tokenizer(parts, add_special_tokens=False, return_offsets_mapping=True,
                          truncation=False, verbose=False)["offset_mapping"]
        return [part for value, span in zip(parts, spans) for part in split(value, span)]

    offsets = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    return [split(text, spans) for text, spans in zip(texts, offsets)]


def _combine_vectors(vectors: list[list[float]], weights: list[int]) -> list[float]:
    if len(vectors) == 1:
        return vectors[0]
    # Weight by token count and normalize back to one vector for the chunker.
    pooled = [sum(value * weight for value, weight in zip(column, weights))
              for column in zip(*vectors)]
    norm = math.hypot(*pooled)
    return [value / norm for value in pooled] if norm else pooled


def _request_batches(groups: list[list[tuple[str, int]]], size: int):
    batch = []
    tokens = 0
    for group in groups:
        for text, weight in group:
            # BGE-M3 adds two special tokens per input.
            count = weight + 2
            if batch and (len(batch) >= size or tokens + count > MAX_REQUEST_TOKENS):
                yield batch
                batch = []
                tokens = 0
            batch.append(text)
            tokens += count
    if batch:
        yield batch


def _retry_delay(response: httpx.Response, default: float) -> float:
    value = response.headers.get("Retry-After", "")
    if value.isascii() and value.isdecimal() and len(value) <= 10:
        return max(default, int(value))
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(default, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return default


def _request(client: httpx.Client, inputs: list[str]) -> list[list[float]]:
    global _in_flight
    for attempt in range(3):
        delay = 2 ** attempt
        try:
            with _request_slots:
                with _request_lock:
                    _in_flight += 1
                    in_flight = _in_flight
                started = time.monotonic()
                try:
                    response = client.post(URL, json={
                        "model": MODEL, "input": inputs, "encoding_format": "float",
                    })
                finally:
                    with _request_lock:
                        _in_flight -= 1
        except httpx.TransportError:
            logger.warning("OpenRouter embedding transport failure | texts=%d | in_flight=%d | attempt=%d",
                           len(inputs), in_flight, attempt + 1)
            if attempt == 2:
                raise RuntimeError("OpenRouter embedding request failed to connect or timed out") from None
        else:
            elapsed = time.monotonic() - started
            if response.is_success:
                break
            logger.warning("OpenRouter embedding rejected | HTTP=%d | texts=%d | in_flight=%d | attempt=%d",
                           response.status_code, len(inputs), in_flight, attempt + 1)
            if response.status_code == 413 and len(inputs) > 1:
                middle = len(inputs) // 2
                return _request(client, inputs[:middle]) + _request(client, inputs[middle:])
            if attempt == 2 or response.status_code not in RETRYABLE_STATUS:
                raise RuntimeError(f"OpenRouter embedding request failed (HTTP {response.status_code})")
            delay = _retry_delay(response, delay)
            if delay > 30:
                raise RuntimeError(f"OpenRouter requested a retry delay over 30 seconds (HTTP {response.status_code})")
        time.sleep(delay)

    # Keep response bodies out of errors. Upstream responses can echo input.
    try:
        payload = response.json()
        rows = payload["data"]
        if not isinstance(rows, list) or len(rows) != len(inputs):
            raise ValueError
        by_index = {}
        for row in rows:
            index, vector = row["index"], row["embedding"]
            if type(index) is not int or index not in range(len(inputs)) or index in by_index:
                raise ValueError
            if not isinstance(vector, list) or len(vector) != DIMENSION:
                raise ValueError
            if not all(type(value) in (int, float) and math.isfinite(value) for value in vector):
                raise ValueError
            by_index[index] = vector
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        tokens, cost = usage.get("prompt_tokens"), usage.get("cost")
        logger.info(
            "OpenRouter embedding completed | texts=%d | in_flight=%d | attempt=%d | seconds=%.3f | input_tokens=%s | cost_usd=%s",
            len(inputs), in_flight, attempt + 1, elapsed,
            tokens if type(tokens) is int else "unreported",
            cost if type(cost) in (int, float) else "unreported",
        )
        return [by_index[index] for index in range(len(inputs))]
    except (KeyError, TypeError, ValueError, OverflowError):
        raise RuntimeError("OpenRouter returned an invalid BGE-M3 embedding response") from None


def _http_timeout() -> httpx.Timeout:
    """Request/connect timeouts for embedding calls, from configuration."""
    return httpx.Timeout(
        float(config.EMBEDDING_REQUEST_TIMEOUT_SECONDS),
        connect=float(config.EMBEDDING_CONNECT_TIMEOUT_SECONDS),
    )


def embed(texts: list[str], *, batch_size: int) -> list[list[float]]:
    if not texts:
        return []
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is required for document embeddings")
    size = min(batch_size, MAX_BATCH_SIZE)
    groups = _prepare_inputs(texts)
    batches = list(_request_batches(groups, size))
    workers = min(config.EMBEDDING_CONCURRENCY, len(batches))
    with httpx.Client(
        headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
        timeout=_http_timeout(),
    ) as client:
        if workers == 1:
            embedded = [vector for batch in batches for vector in _request(client, batch)]
        else:
            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                contexts = [copy_context() for _ in batches]
                responses = executor.map(
                    lambda context, batch: context.run(_request, client, batch), contexts, batches
                )
                # map yields submission order even when requests finish out of order.
                embedded = [vector for response in responses for vector in response]
            finally:
                executor.shutdown(cancel_futures=True)
    offset = 0
    vectors = []
    for group in groups:
        end = offset + len(group)
        vectors.append(_combine_vectors(
            embedded[offset:end], [weight for _, weight in group],
        ))
        offset = end
    return vectors
