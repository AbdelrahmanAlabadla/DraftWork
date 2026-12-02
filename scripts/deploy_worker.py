"""Deploy the tested local API, worker and schema as a coordinated release."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deployment_output import run
from scripts.deployment_backup import create_verified_backup, local_database_environment
from scripts.pre_deploy_gate import source_fingerprint

MARKER = ROOT / "tmp" / "pre_deploy_candidate.json"
API = "genexam-app"
WORKER = "genexam-worker"
MAINTENANCE = ROOT / "data" / ".deployment-maintenance"
RELEASE_LOCK = ROOT / "data" / ".deployment-lock"
API_PROBE = """
from alembic.config import Config
from alembic.script import ScriptDirectory
from app import config, db
from app.api.main import app
from fastapi.testclient import TestClient
from redis import Redis
expected = ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
assert config.APP_ENV == "local"
with db.connection() as conn:
    assert conn.execute("SELECT version_num FROM alembic_version").fetchone()[0] == expected
redis = Redis.from_url(config.CELERY_BROKER_URL, socket_timeout=3)
assert redis.ping()
from redis.exceptions import AuthenticationError
from urllib.parse import urlsplit
broker = urlsplit(config.CELERY_BROKER_URL)
if broker.password:
    try:
        Redis(host=broker.hostname, port=broker.port or 6379, socket_timeout=3).ping()
    except AuthenticationError:
        pass
    else:
        raise AssertionError("Redis allowed an unauthenticated request")
with TestClient(app) as client:
    assert client.get("/health/ready").status_code == 200
    assert client.post("/api/v1/documents").status_code == 503
"""
WORKER_PROBE = """
import sys, time
from app import config
from app.jobs.celery_app import celery_app
from redis import Redis
nonce = sys.argv[1]
redis = Redis.from_url(config.CELERY_BROKER_URL, socket_timeout=3)
celery_app.send_task("genexam.deployment_smoke", args=[nonce])
deadline = time.monotonic() + 75
while time.monotonic() < deadline:
    if redis.get(f"deployment-smoke:{nonce}") == nonce.encode():
        sys.exit(0)
    time.sleep(0.5)
sys.exit(1)
"""
DRAIN_PROBE = """
from app import config, db
from app.jobs.celery_app import celery_app
from redis import Redis

inspector = celery_app.control.inspect(timeout=3)
ping = inspector.ping()
if not ping or len(ping) != 1:
    raise SystemExit(2)
if all(
    isinstance(snapshot := query(), dict) and snapshot.keys() == ping.keys()
    and not any(snapshot.values())
    for query in (inspector.active, inspector.reserved, inspector.scheduled)
):
    queues = inspector.active_queues()
    if not queues or queues.keys() != ping.keys() or not all(queues.values()):
        raise SystemExit(2)
    redis = Redis.from_url(config.CELERY_BROKER_URL, socket_timeout=3)
    names = {queue['name'] for values in queues.values() for queue in values}
    depths = sum(redis.llen(name if not priority else name + chr(6) + chr(22) + str(priority))
                 for name in names for priority in (0, 3, 6, 9))
    with db.connection() as conn:
        pending = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM jobs WHERE status IN ('queued','running','retrying')) "
            "OR EXISTS (SELECT 1 FROM evaluation_benchmarks WHERE status IN ('queued','running'))"
        ).fetchone()[0]
    if not depths and not redis.hlen("unacked") and not pending:
        raise SystemExit(0)
raise SystemExit(1)
"""


def checked(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    result = run(command, **kwargs)
    if result.returncode:
        raise SystemExit("Deployment command failed")
    return result


def inspect(container: str, expression: str) -> str:
    return checked(["docker", "inspect", "--format", expression, container],
                   show_output=False, timeout=15).stdout.strip()


def drain(timeout: int) -> None:
    deadline = time.monotonic() + timeout
    empty = 0
    while time.monotonic() < deadline:
        status = run(["docker", "exec", WORKER, "python", "-c", DRAIN_PROBE],
                     show_output=False, timeout=35).returncode
        empty = empty + 1 if status == 0 else 0
        if empty == 2:
            return
        time.sleep(1)
    raise SystemExit("Worker deployment aborted: the queue did not drain")


def healthy(container: str, expected_image: str | None = None) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        state = inspect(container, "{{.State.Health.Status}}")
        if state == "healthy":
            if expected_image is not None and inspect(container, "{{.Image}}") != expected_image:
                raise SystemExit("Worker image does not match the tested image")
            if container == WORKER:
                probe = run(["docker", "exec", WORKER, "celery", "-A",
                             "app.jobs.celery_app:celery_app", "inspect", "ping",
                             "--timeout", "5"], timeout=15, show_output=False)
                if probe.returncode:
                    time.sleep(2)
                    continue
            return
        if state == "unhealthy":
            break
        time.sleep(2)
    raise SystemExit(f"Deployment health check failed for {container}")


def local_services() -> str:
    project_label = '{{index .Config.Labels "com.docker.compose.project"}}'
    project = inspect(API, project_label)
    if not project or inspect(WORKER, project_label) != project:
        raise SystemExit("Local API and worker do not share a Compose project")
    # Inspect only service labels, never the container environment.
    for container, service in ((API, "app"), (WORKER, "worker")):
        if inspect(container, '{{index .Config.Labels "com.docker.compose.service"}}') != service:
            raise SystemExit("Unexpected local Compose service")
    return project


def container_running(container: str) -> bool:
    # Treat unrecognized output, including redaction, as a deployment error.
    # A successful stop must always be confirmed before migration.
    state = inspect(container, "{{if .State.Running}}GENEXAM_ONLINE{{else}}GENEXAM_OFFLINE{{end}}")
    if state not in {"GENEXAM_ONLINE", "GENEXAM_OFFLINE"}:
        raise SystemExit("Cannot determine whether the local service is running")
    return state == "GENEXAM_ONLINE"


def stop(container: str) -> None:
    checked(["docker", "stop", "--timeout", "30", container], timeout=45)
    if container_running(container):
        raise SystemExit("Local service is still running after stop")


def mark_maintenance(phase: str) -> None:
    staging = MAINTENANCE.with_suffix(".pending")
    staging.write_text(phase, encoding="ascii")
    staging.replace(MAINTENANCE)


def deploy(project: str, candidate: str, image_id: str, timeout: int, *, recovering: bool) -> None:
    compose = ["docker", "compose", "-p", project, "-f", "compose.yaml"]
    env = {"GENEXAM_WORKER_IMAGE": candidate, "GENEXAM_API_IMAGE": candidate}
    running = WORKER if recovering else API
    if not container_running(running):
        running = API if recovering else running
    if recovering:
        # A disposable process from the tested image can identify the DB even
        # when both previously promoted services remain stopped.
        db_container = f"genexam-recovery-{uuid.uuid4().hex[:10]}"
        checked(compose + ["run", "-d", "--no-deps", "--name", db_container,
                           "--entrypoint", "sleep", "app", "180"],
                env=env, timeout=45, show_output=False)
        try:
            database = local_database_environment(db_container)
        finally:
            checked(["docker", "rm", "-f", db_container], timeout=20, show_output=False)
        stop(API)
        if container_running(WORKER):
            drain(timeout)
        stop(WORKER)
    else:
        checked(["docker", "exec", API, "python", "-c",
                 "from app import config; assert config.APP_ENV == 'local'"],
                show_output=False, timeout=20)
        database = local_database_environment(running)
        mark_maintenance("draining")
        try:
            stop(API)
            drain(timeout)
        except BaseException:
            # Nothing has touched the schema or replaced the worker yet.
            checked(["docker", "start", API], timeout=45)
            healthy(API)
            MAINTENANCE.unlink()
            raise
        # From this point forward never restart the old application or worker.
        mark_maintenance("forward-only")
        stop(WORKER)

    try:
        create_verified_backup(database)
        checked(compose + ["run", "--rm", "--no-deps", "--entrypoint", "python", "app",
                           "-m", "alembic", "upgrade", "head"],
                env=env, timeout=180, show_output=False)
        checked(compose + ["run", "--rm", "--no-deps", "--entrypoint", "python", "app",
                           "-c", API_PROBE], env=env, timeout=90, show_output=False)
        # Candidate API starts behind the same maintenance marker.
        checked(compose + ["up", "-d", "--no-deps", "--no-build", "--pull", "never",
                           "--force-recreate", "worker", "app"],
                env=env, timeout=120, show_output=False)
        healthy(API, image_id)
        healthy(WORKER, image_id)
        checked(["docker", "exec", API, "python", "-c", API_PROBE],
                timeout=45, show_output=False)
        checked(["docker", "exec", WORKER, "python", "-c", WORKER_PROBE, uuid.uuid4().hex],
                timeout=95, show_output=False)
    except BaseException:
        print("Deployment remains in maintenance. Correct the issue and re-run with --resume.")
        raise
    MAINTENANCE.unlink()
    print(f"DEPLOYED API and worker image={candidate}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drain-timeout", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="Forward-recover a suspended deployment")
    args = parser.parse_args()
    if args.drain_timeout < 1:
        parser.error("--drain-timeout must be positive")
    MAINTENANCE.parent.mkdir(parents=True, exist_ok=True)
    try:
        RELEASE_LOCK.mkdir()
    except FileExistsError:
        raise SystemExit("A local deployment already holds the release lock") from None
    try:
        if MAINTENANCE.exists() != args.resume:
            raise SystemExit("Use --resume only for an existing interrupted release")
        if args.resume and MAINTENANCE.read_text(encoding="ascii") != "forward-only":
            raise SystemExit("The interrupted release was still draining. Inspect local service state.")
        project = local_services()
        checked([sys.executable, str(ROOT / "scripts" / "pre_deploy_gate.py")])
        payload = json.loads(MARKER.read_text(encoding="utf-8"))
        if payload["fingerprint"] != source_fingerprint():
            raise SystemExit("Source changed after the candidate checks")
        candidate = payload["image"]
        image_id = checked(["docker", "image", "inspect", "--format", "{{.Id}}", candidate],
                           show_output=False).stdout.strip()
        deploy(project, candidate, image_id, args.drain_timeout, recovering=args.resume)
    finally:
        RELEASE_LOCK.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
