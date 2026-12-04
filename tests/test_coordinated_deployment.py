from types import SimpleNamespace

import pytest

from scripts import deploy_worker as release


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    commands = []
    running = {release.API: True, release.WORKER: True}
    marker = tmp_path / "maintenance"

    def execute(command, **kwargs):
        commands.append(command)
        if command[:2] == ["docker", "stop"]:
            running[command[-1]] = False
        elif command[:2] == ["docker", "start"]:
            running[command[-1]] = True
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(release, "MAINTENANCE", marker)
    monkeypatch.setattr(release, "checked", execute)
    monkeypatch.setattr(release, "inspect", lambda container, fmt: "GENEXAM_ONLINE" if running[container] else "GENEXAM_OFFLINE")
    monkeypatch.setattr(release, "local_database_environment", lambda _: {})
    monkeypatch.setattr(release, "create_verified_backup", lambda _: commands.append(["backup"]))
    monkeypatch.setattr(release, "healthy", lambda *args: commands.append(["healthy", *args]))
    monkeypatch.setattr(release, "drain", lambda _: commands.append(["drain"]))
    return marker, commands, running, execute


def test_drain_failure_resumes_original_api_before_migration(sandbox, monkeypatch):
    marker, commands, running, _ = sandbox
    def unavailable(timeout):
        raise SystemExit("drain timed out")
    monkeypatch.setattr(release, "drain", unavailable)

    with pytest.raises(SystemExit, match="timed out"):
        release.deploy("local", "candidate", "digest", 1, recovering=False)

    assert all(running.values())
    assert not marker.exists()
    assert ["backup"] not in commands


def test_migration_failure_requires_forward_recovery(sandbox, monkeypatch):
    marker, commands, running, execute = sandbox
    def fail_migration(command, **kwargs):
        if "alembic" in command:
            raise SystemExit("migration interrupted")
        return execute(command, **kwargs)
    monkeypatch.setattr(release, "checked", fail_migration)

    with pytest.raises(SystemExit, match="migration interrupted"):
        release.deploy("local", "candidate", "digest", 1, recovering=False)

    assert not any(running.values())
    assert marker.read_text() == "forward-only"
    assert ["backup"] in commands
    assert not any(c[:2] == ["docker", "start"] for c in commands)

    monkeypatch.setattr(release, "checked", execute)
    release.deploy("local", "candidate-v2", "digest-v2", 1, recovering=True)
    assert not marker.exists()
    assert any(c[-2:] == ["worker", "app"] and "--force-recreate" in c for c in commands)
    assert ["healthy", release.API, "digest-v2"] in commands
    assert ["healthy", release.WORKER, "digest-v2"] in commands


def test_failed_worker_smoke_leaves_public_submissions_paused(sandbox, monkeypatch):
    marker, commands, _, execute = sandbox
    def fail_smoke(command, **kwargs):
        if release.WORKER_PROBE in command:
            raise SystemExit("candidate smoke failed")
        return execute(command, **kwargs)
    monkeypatch.setattr(release, "checked", fail_smoke)

    with pytest.raises(SystemExit, match="candidate smoke failed"):
        release.deploy("local", "candidate", "digest", 1, recovering=False)

    assert marker.read_text() == "forward-only"
    assert ["healthy", release.API, "digest"] in commands
    assert not any(c[:2] == ["docker", "start"] for c in commands)



def test_unknown_or_redacted_state_aborts_deployment(sandbox, monkeypatch):
    marker, commands, _, _ = sandbox
    monkeypatch.setattr(release, "inspect", lambda *args: "[redacted]")
    with pytest.raises(SystemExit, match="Cannot determine"):
        release.deploy("local", "candidate", "digest", 1, recovering=False)
    assert ["backup"] not in commands
    assert not marker.exists()


def test_same_schema_rollback_restores_both_services_after_candidate_failure(sandbox, monkeypatch, tmp_path):
    marker, commands, _, execute = sandbox
    previous = release.RollbackRelease(["old-compose"], {}, "old-api", "old-worker", "head")
    monkeypatch.setattr(release, "prepare_rollback", lambda *_: previous)
    monkeypatch.setattr(release, "database_revision", lambda _: "head")

    def fail_candidate(command, **kwargs):
        if "up" in command and command[0] == "docker":
            raise SystemExit("candidate failed")
        return execute(command, **kwargs)

    monkeypatch.setattr(release, "checked", fail_candidate)
    with pytest.raises(SystemExit, match="Previous API and worker restored"):
        release.deploy("local", "candidate", "digest", 1, recovering=False,
                       rollback_config=tmp_path / "previous.yaml")

    assert ["healthy", release.API, "old-api"] in commands
    assert ["healthy", release.WORKER, "old-worker"] in commands
    assert not any("alembic" in command for command in commands)
    assert not marker.exists()


def test_rollback_refuses_schema_drift(monkeypatch):
    previous = release.RollbackRelease(["old-compose"], {}, "api", "worker", "head")
    monkeypatch.setattr(release, "database_revision", lambda _: "changed")
    monkeypatch.setattr(release, "promote", lambda *_a, **_k: pytest.fail("started prior images"))
    with pytest.raises(SystemExit, match="revision changed"):
        previous.restore({})


def test_stop_must_confirm_that_old_worker_is_offline(sandbox, monkeypatch):
    marker, commands, running, _ = sandbox
    monkeypatch.setattr(release, "inspect", lambda container, fmt:
                        "GENEXAM_ONLINE" if container == release.WORKER or running[container]
                        else "GENEXAM_OFFLINE")
    with pytest.raises(SystemExit, match="still running"):
        release.deploy("local", "candidate", "digest", 1, recovering=False)
    assert ["backup"] not in commands
    assert marker.read_text() == "forward-only"
