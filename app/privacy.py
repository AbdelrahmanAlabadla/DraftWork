"""Redaction for technical diagnostics and public processing metadata."""

import re
from typing import Any


_PATH = re.compile(
    r'''(?ix)
    (?P<quoted>["'])(?:file://|[a-z]:[\\/]|\\\\|/)(?:(?!(?P=quoted))[^\r\n])+(?P=quoted)
    | \bfile://[^\s"'<>;,]+
    | (?<![\w:/])(?:[a-z]:[\\/]|\\\\)[^\s"'<>;,]+
    | (?<![\w:/])/(?:[^/\s"'<>;,]+/)+[^\s"'<>;,]*
    | (?<![\w:/])/[^/\s"'<>;,]+\.[a-z0-9]{1,12}\b
    '''
)


def redact_paths(value: str) -> str:
    return _PATH.sub("[REDACTED_PATH]", value)


def public_processing_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: public_processing_metadata(item)
            for key, item in value.items()
            if not (
                key.endswith(("_path", "_file", "_storage_key", "_cache_key", "_cache_hit"))
                or key in {"path", "cache_hit", "cache_restore", "processed_document_key",
                           "offline_compatibility_key",
                           "assessment_catalog_key", "file_sha256", "timings", "total_time"}
            )
        }
    if isinstance(value, list):
        return [public_processing_metadata(item) for item in value]
    return redact_paths(value) if isinstance(value, str) else value
