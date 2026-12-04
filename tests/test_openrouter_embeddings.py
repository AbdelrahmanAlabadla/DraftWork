import json
from threading import Barrier, Event

import httpx
import pytest

from app import config
from app.offline import embeddings, openrouter_embeddings as api


def test_dense_backend_preserves_order_and_batches(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDING_CONCURRENCY", 1)
    monkeypatch.setattr(api, "_prepare_inputs", lambda texts: [[(text, 1)] for text in texts])
    monkeypatch.setattr(api, "MAX_BATCH_SIZE", 2)
    monkeypatch.setattr(embeddings, "EMBEDDING_BATCH_SIZE", 3)
    requests = []

    def respond(request):
        assert str(request.url) == api.URL
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "baai/bge-m3"
        assert body["encoding_format"] == "float"
        requests.append(body["input"])
        return httpx.Response(200, json={"data": [
            {"index": index, "embedding": [float(text)] * 1024}
            for index, text in reversed(list(enumerate(body["input"])))
        ]})

    client = httpx.Client
    monkeypatch.setattr(api.httpx, "Client", lambda **kwargs: client(
        transport=httpx.MockTransport(respond), **kwargs
    ))
    assert embeddings.device_name() == "openrouter"
    assert [v[0] for v in embeddings.dense_vector(["1", "2", "1"])] == [1, 2, 1]
    assert requests == [["1", "2"], ["1"]]


def test_retry_and_response_validation(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    statuses = iter([429, 502, 200])

    def respond(request):
        return httpx.Response(next(statuses), json={"data": [
            {"index": 0, "embedding": [1.0]},
        ]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RuntimeError, match="invalid BGE-M3"):
            api._request(client, ["sample"])


def test_auth_error_excludes_upstream_body():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, text="secret-key and private document")
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(RuntimeError, match=r"^OpenRouter embedding request failed \(HTTP 401\)$"):
            api._request(client, ["private document"])


def test_missing_key_fails_before_tokenization(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(api, "_tokenizer", lambda: pytest.fail("loaded tokenizer"))
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is required"):
        api.embed(["sample"], batch_size=1)


def test_complete_inputs_and_lossless_split_at_model_context(monkeypatch):
    class CharacterTokenizer:
        def num_special_tokens_to_add(self):
            return 2

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False
            assert kwargs["add_special_tokens"] is False
            return {"offset_mapping": [[(i, i + 1) for i in range(len(text))]
                                       for text in texts]}

    monkeypatch.setattr(api, "_tokenizer", CharacterTokenizer)
    intact = "أ" * 8190
    oversized = intact + " آخر\n"
    groups = api._prepare_inputs(["x" * 513, intact, oversized])
    assert groups[:2] == [[("x" * 513, 513)], [(intact, 8190)]]
    assert len(groups[2]) == 2
    assert "".join(text for text, _ in groups[2]) == oversized
    assert all(count + 2 <= api.MAX_CONTEXT_TOKENS for _, count in groups[2])


def test_split_input_spans_batches_but_returns_one_vector(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDING_CONCURRENCY", 1)
    groups = {"short": [("short", 1)], "long": [("long1", 2), ("long2", 1)]}
    monkeypatch.setattr(api, "_prepare_inputs", lambda texts: [groups[text] for text in texts])
    calls = []
    vectors = {"short": [0.0, 1.0], "long1": [1.0, 0.0], "long2": [0.0, 1.0]}

    def request(client, texts):
        calls.append(texts)
        return [vectors[text] for text in texts]

    monkeypatch.setattr(api, "_request", request)
    result = api.embed(["short", "long"], batch_size=2)
    assert calls == [["short", "long1"], ["long2"]]
    assert result[0] == [0.0, 1.0]
    assert result[1] == pytest.approx([2 / 5**0.5, 1 / 5**0.5])


def test_batches_overlap_and_return_in_original_order(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDING_CONCURRENCY", 2)
    monkeypatch.setattr(api, "_prepare_inputs", lambda texts: [[(text, 1)] for text in texts])
    first_started = Event()
    second_completed = Event()

    def request(client, texts):
        if texts == ["1"]:
            first_started.set()
            assert second_completed.wait(3)
        else:
            assert first_started.wait(3)
            second_completed.set()
        return [[float(texts[0])]]

    monkeypatch.setattr(api, "_request", request)
    assert api.embed(["1", "2"], batch_size=1) == [[1.0], [2.0]]


def test_batch_token_budget_is_independent_of_input_count(monkeypatch):
    monkeypatch.setattr(api, "MAX_REQUEST_TOKENS", 10)
    batches = api._request_batches([[("first", 5)], [("second", 1)], [("third", 1)]], 512)
    assert list(batches) == [["first", "second"], ["third"]]


def test_twenty_requests_can_run_without_reordering(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDING_CONCURRENCY", 20)
    monkeypatch.setattr(api, "_prepare_inputs", lambda texts: [[(text, 1)] for text in texts])
    first_twenty = Barrier(20, timeout=5)

    def request(client, texts):
        number = int(texts[0])
        if number < 20:
            first_twenty.wait()
        return [[float(number)]]

    monkeypatch.setattr(api, "_request", request)
    assert api.embed([str(i) for i in range(25)], batch_size=1) == [[float(i)] for i in range(25)]


def test_provider_payload_limit_splits_in_order():
    def respond(request):
        inputs = json.loads(request.content)["input"]
        if len(inputs) > 1:
            return httpx.Response(413)
        return httpx.Response(200, json={"data": [
            {"index": 0, "embedding": [float(inputs[0])] * 1024},
        ]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert [v[0] for v in api._request(client, ["1", "2"])] == [1, 2]


def test_rate_limit_honors_retry_after(monkeypatch):
    delays = []
    monkeypatch.setattr(api.time, "sleep", delays.append)
    responses = iter([
        httpx.Response(429, headers={"Retry-After": "4"}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 1024}]}),
    ])
    with httpx.Client(transport=httpx.MockTransport(lambda request: next(responses))) as client:
        api._request(client, ["sample"])
    assert delays == [4]
