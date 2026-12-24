import json

import pytest

from app.offline.v3.nested_title_screen import adapt, compact, payloads, screen, walk


def test_nested_order_arabic_leaf_and_oversized_branch():
    rows = [dict(node_id=str(i), title="العنوان" if i == 1 else str(i),
                 parent_id={0:None,1:"0",2:"1",3:None}[i]) for i in range(4)]
    first, second = list(payloads(rows, "ar", max_titles=2))
    assert list(walk(first["chunks"])) == ["0","1","2"]
    assert second["chunks"] == [{"id":"3","title":"3"}]
    assert "العنوان" in compact(first) and "\\u" not in compact(first)
    assert json.loads(compact(first)) == first


@pytest.mark.parametrize("rows", [
    [{"id":"bad","reason":"reason","related_ids":[]}],
    [{"id":"a","reason":"reason","related_ids":[]}] * 2,
    [{"id":"a","reason":"reason","related_ids":["bad"]}],
])
def test_invalid_response_is_rejected_as_a_whole(rows):
    with pytest.raises(ValueError):
        adapt({"suspicious":rows}, ["a"])


def test_empty_and_sparse_response_adapt_to_existing_contract():
    assert adapt({"suspicious":[]},["a"])["a"]["status"] == "accepted"
    result = adapt({"suspicious":[{"id":"a","reason":"A reason","related_ids":["b"]}]},["a","b"])
    assert result["a"]["related_node_ids"] == ["b"]
    assert result["b"] == dict(node_id="b",status="accepted",reason=None,related_node_ids=[])


def test_failed_and_truncated_attempts_infer_no_acceptances():
    rows = [dict(node_id="a",title="A",parent_id=None)]
    audit = []
    def dispatch(*args, **kw):
        if not audit:
            raise RuntimeError("response incomplete: max_output_tokens")
        return {"suspicious":[{"id":"a"}]}
    assert screen(object(),rows,"en",audit,dispatch) == {}
    assert len(audit) == 2 and all(q["errors"] for q in audit)
