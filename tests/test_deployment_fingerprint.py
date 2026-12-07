import os
import subprocess
import sys

import pytest

from scripts import deployment_output, pre_deploy_gate as gate


FINGERPRINT = "a1b2" * 16


@pytest.mark.parametrize("embedded", [FINGERPRINT, "a1b3" * 16, None, "unknown", FINGERPRINT + "\n"])
def test_fingerprint_probe_compares_exactly_before_log_redaction(embedded, monkeypatch, capsys):
    run = subprocess.run
    monkeypatch.setattr(deployment_output, "deployment_secrets", lambda: {"a1b2"})
    assert deployment_output.redact(FINGERPRINT, {"a1b2"}) != FINGERPRINT

    def docker(command, **kwargs):
        assert command[:3] == ["docker", "run", "--rm"]
        assert command[command.index("--network") + 1] == "none"
        assert "-i" in command
        assert kwargs["input"] == FINGERPRINT
        assert FINGERPRINT not in command
        env = dict(os.environ)
        env.pop("APP_SOURCE_FINGERPRINT", None)
        if embedded is not None:
            env["APP_SOURCE_FINGERPRINT"] = embedded
        return run([sys.executable, "-c", command[-1]], **{**kwargs, "env": env})

    monkeypatch.setattr(subprocess, "run", docker)
    if embedded == FINGERPRINT:
        gate.verify_image("candidate", FINGERPRINT)
        assert "fingerprint and imports verified" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit, match="does not match tested source"):
            gate.verify_image("candidate", FINGERPRINT)
        assert FINGERPRINT not in capsys.readouterr().out


@pytest.mark.parametrize("expected", ["", "unknown", "a" * 63, "A" * 64])
def test_invalid_expected_fingerprint_does_not_start_container(expected, monkeypatch):
    monkeypatch.setattr(gate, "run", lambda *_a, **_k: pytest.fail("started a container"))
    with pytest.raises(SystemExit, match="not a SHA-256 digest"):
        gate.verify_image("candidate", expected)


def test_release_probe_checks_exact_commit_without_logging_it(monkeypatch):
    commit = "c" * 40
    inputs = []

    def fake_run(command, *, input_text, show_output, **kwargs):
        assert not show_output
        assert input_text not in command
        inputs.append(input_text)
        return subprocess.CompletedProcess(command, 78 if input_text == commit else 0)

    monkeypatch.setattr(gate, "run", fake_run)
    with pytest.raises(SystemExit, match="Git commit does not match"):
        gate.verify_image("candidate", FINGERPRINT, commit)
    assert inputs == [FINGERPRINT, commit]


@pytest.mark.parametrize("code", [1, 125, 137])
def test_container_failure_fails_closed_and_suppresses_diagnostics(code, monkeypatch, capsys):
    secret = "offline-regression-credential"
    monkeypatch.setattr(deployment_output, "deployment_secrets", lambda: {secret})
    monkeypatch.setattr(subprocess, "run", lambda command, **_:
                        subprocess.CompletedProcess(command, code, FINGERPRINT, secret))
    with pytest.raises(SystemExit, match="verification container failed") as failure:
        gate.verify_image("candidate", FINGERPRINT)
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err + str(failure.value)
    assert FINGERPRINT not in captured.out


def test_machine_identifier_is_exact_without_printing_subprocess_output(monkeypatch, capsys):
    def result(value):
        monkeypatch.setattr(subprocess, "run", lambda command, **_:
                            subprocess.CompletedProcess(command, 0, value, "private diagnostic"))

    result(f"sha256:{FINGERPRINT}\n")
    assert deployment_output.read_identifier(["docker"], r"sha256:[0-9a-f]{64}") == f"sha256:{FINGERPRINT}"
    result("private diagnostic\n")
    with pytest.raises(SystemExit, match="Invalid release identifier") as failure:
        deployment_output.read_identifier(["docker"], r"sha256:[0-9a-f]{64}")
    assert "private diagnostic" not in capsys.readouterr().out + str(failure.value)
