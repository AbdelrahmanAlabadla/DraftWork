import json
import logging

from app.logging_conf import JsonFormatter
from app.privacy import public_processing_metadata


def test_public_processing_metadata_excludes_cache_and_filesystem_details():
    assert public_processing_metadata({
        "stats": {"structure_file": r"C:\Private\result.json", "processed_cache_hit": True,
                  "processed_document_key": "fingerprint", "total_pages": 5},
        "result": {"assessment_catalog_cache_hit": True, "exam_id": "exam_test"},
        "error": {"message": "Read failed at '/app/data/private/upload.pdf'"},
    }) == {
        "stats": {"total_pages": 5},
        "result": {"exam_id": "exam_test"},
        "error": {"message": "Read failed at [REDACTED_PATH]"},
    }


def test_sensitive_diagnostic_log_still_redacts_paths_and_retains_exception_type():
    try:
        raise OSError(r"Cannot read 'C:\Private Files\upload.pdf'")
    except OSError:
        import sys
        record = logging.LogRecord(
            "worker", logging.ERROR, __file__, 18, "Cannot read /app/data/private/upload.pdf",
            (), sys.exc_info(),
        )
    output = JsonFormatter(sensitive_diagnostics=True).format(record)
    assert "Private Files" not in output and "/app/data" not in output
    assert json.loads(output)["exception_type"] == "OSError"
