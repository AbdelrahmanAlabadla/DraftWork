from pathlib import Path
import subprocess

import pytest
from pypdf import PdfWriter

from app.api.job_routes import _generation_payload
from app.api.routes import GenerateRequest
from app.file_validation import InvalidPdfError, validate_pdf
from fastapi import HTTPException
from scripts import deployment_output


@pytest.mark.parametrize("count,models,allowed", [
    (50, 2, True), (25, 4, True), (50, 4, False), (51, 1, False),
    (26, 4, False), (1, 5, False),
])
def test_generation_size_limits(count, models, allowed):
    def payload():
        return _generation_payload(GenerateRequest(mcq_count=count, num_models=models,
                                                  child_ids=["section"]))
    if allowed:
        assert payload()["num_models"] == models
    else:
        with pytest.raises(HTTPException):
            payload()


def test_pdf_page_boundary(tmp_path: Path):
    target = tmp_path / "test.pdf"
    writer = PdfWriter()
    for _ in range(300):
        writer.add_blank_page(10, 10)
    writer.write(target)
    validate_pdf(target, max_pages=300)
    writer.add_blank_page(10, 10)
    writer.write(target)
    with pytest.raises(InvalidPdfError, match="300 pages"):
        validate_pdf(target, max_pages=300)


def test_deployment_command_and_subprocess_output_redacted(monkeypatch, capsys):
    secret = "this-is-a-regression-test-secret"
    uri = f"postgresql://test:{secret}@db/test"
    monkeypatch.setenv("DOCKER_DATABASE_URL", uri)
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 1, uri, secret))
    result = deployment_output.run(["example", uri])
    assert secret not in capsys.readouterr().out
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_deployment_timeout_does_not_expose_raw_command(monkeypatch, capsys):
    secret = "timeout-regression-secret"
    monkeypatch.setenv("EXAMPLE_TOKEN", secret)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1, output=secret)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(SystemExit, match="TimeoutExpired") as failure:
        deployment_output.run(["example", secret])
    assert secret not in str(failure.value)
    assert secret not in capsys.readouterr().out
