from __future__ import annotations

import json
import re


class JSONExtractionError(ValueError):
    pass


def extract_json(text: str) -> object:
    """Extract and parse the first JSON object/array found in model output."""
    cleaned = text.strip()

    # Strip markdown code fences.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    # Locate the outermost JSON object or array.
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if not match:
        raise JSONExtractionError("No JSON object or array found in model output")

    candidate = match.group(1)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JSONExtractionError(f"Invalid JSON in model output: {exc}") from exc
