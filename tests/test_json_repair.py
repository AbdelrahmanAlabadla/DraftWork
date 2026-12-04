from app.llm.json_utils import extract_json

_VALID = '{"questions": [{"statement": "A", "answer": "True"}, {"statement": "B", "answer": "False"}]}'


def test_extract_json_parses_valid():
    assert extract_json(_VALID) == {"questions": [
        {"statement": "A", "answer": "True"},
        {"statement": "B", "answer": "False"},
    ]}
