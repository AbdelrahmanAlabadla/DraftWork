"""Deploy the tested local API, worker and schema as a coordinated release."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from dataclasses import dataclass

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
ROLLBACK_IDENTITY = """
import hashlib, json
from pathlib import Path
from alembic.config import Config
from alembic.script import ScriptDirectory
paths = ("app/cleanup.py", "app/api/repositories.py")
print(json.dumps({
    "schema": ScriptDirectory.from_config(Config("alembic.ini")).get_current_head(),
    "retention": [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths],
}))
"""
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
with TestClient(app, base_url="http://127.0.0.1:8000") as client:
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


def image_identity(reference: str, *, container: bool = False) -> str:
    target = ["docker", "container" if container else "image", "inspect", reference]
    field = "Image" if container else "Id"
    digest = private_json(target, env={})[0][field]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise SystemExit("Docker did not provide an exact image digest")
    return digest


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
            if expected_image is not None and image_identity(container, container=True) != expected_image:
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


def database_revision(database: dict[str, str]) -> str:
    import psycopg

    try:
        with psycopg.connect(
            host=database["PGHOST"], port=database["PGPORT"], user=database["PGUSER"],
            password=database["PGPASSWORD"], dbname=database["PGDATABASE"], connect_timeout=5,
        ) as connection:
            rows = connection.execute("SELECT version_num FROM alembic_version").fetchall()
    except (KeyError, psycopg.Error):
        raise SystemExit("Cannot verify the database revision for rollback") from None
    if len(rows) != 1:
        raise SystemExit("Rollback requires exactly one database revision")
    return rows[0][0]


@dataclass(frozen=True)
class RollbackRelease:
    compose: list[str]
    env: dict[str, str]
    api_image: str
    worker_image: str
    revision: str
    config_text: str | None = None

    def restore(self, database: dict[str, str]) -> None:
        if database_revision(database) != self.revision:
            raise SystemExit("Database revision changed. Keep maintenance enabled and recover forward.")
        promote(self.compose, self.env, self.api_image, self.worker_image,
                config_text=self.config_text)


def private_json(command: list[str], *, env: dict[str, str]) -> dict:
    import os

    # Docker returns environment variables with secrets. Do not route this
    # output through command logging, exceptions, or on-disk release metadata.
    try:
        result = subprocess.run(command, cwd=ROOT, env={**os.environ, **env},
                                capture_output=True, encoding="utf-8", timeout=30, check=True)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise SystemExit("Cannot capture the previous local Docker configuration safely") from None


def escape_compose_literals(value):
    if isinstance(value, str):
        return value.replace("$", "$$")
    if isinstance(value, dict):
        return {key: escape_compose_literals(item) for key, item in value.items()}
    if isinstance(value, list):
        return [escape_compose_literals(item) for item in value]
    return value


def prepare_rollback(project: str, candidate: str, config_file: Path,
                     database: dict[str, str]) -> RollbackRelease:
    images = {service: image_identity(container, container=True)
              for service, container in (("API", API), ("WORKER", WORKER))}
    identity = json.loads(checked(
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
         candidate, "-c", ROLLBACK_IDENTITY],
        show_output=False, timeout=30,
    ).stdout)
    revision = database_revision(database)
    if identity["schema"] != revision:
        raise SystemExit("The candidate changes the schema. Same-schema rollback is unavailable.")
    env = {"LLM_PROVIDER": "deepseek"}
    for service, image in images.items():
        prior = json.loads(checked(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
             image, "-c", ROLLBACK_IDENTITY],
            show_output=False, timeout=30,
        ).stdout)
        if prior != identity:
            raise SystemExit("Previous image schema or account-retention code differs from the candidate")
        tag = f"genexam-rollback:{image.removeprefix('sha256:')}"
        checked(["docker", "image", "tag", image, tag], timeout=15, show_output=False)
        env[f"GENEXAM_{service}_IMAGE"] = tag
    compose = ["docker", "compose", "--project-directory", str(ROOT), "-p", project]
    config = private_json(compose + ["-f", str(config_file), "config", "--format", "json"], env=env)
    for service, container in (("app", API), ("worker", WORKER)):
        prior = private_json(["docker", "inspect", container], env={})[0]
        settings = config["services"][service]
        if settings.get("container_name") != container:
            raise SystemExit(f"Previous Compose container name does not match the running {service}")
        command = settings.get("command")
        if command is not None and command != prior["Config"]["Cmd"]:
            raise SystemExit(f"Previous Compose command does not match the running {service}")
        if bool(settings.get("gpus")) != bool(prior["HostConfig"].get("DeviceRequests")):
            raise SystemExit(f"Previous Compose GPU settings do not match the running {service}")
        settings["environment"] = dict(item.split("=", 1) for item in prior["Config"]["Env"])
        settings.pop("env_file", None)
    config_text = json.dumps(escape_compose_literals(config))
    compose += ["-f", "-"]
    checked(compose + ["config", "--quiet"], env=env, input_text=config_text,
            timeout=30, show_output=False)
    return RollbackRelease(compose, env, images["API"], images["WORKER"], revision, config_text)


def promote(compose: list[str], env: dict[str, str], api_image: str, worker_image: str,
            *, config_text: str | None = None) -> None:
    checked(compose + ["up", "-d", "--no-deps", "--no-build", "--pull", "never",
                       "--force-recreate", "worker", "app"],
            env=env, input_text=config_text, timeout=120, show_output=False)
    healthy(API, api_image)
    healthy(WORKER, worker_image)
    checked(["docker", "exec", API, "python", "-c", API_PROBE], timeout=45, show_output=False)
    checked(["docker", "exec", WORKER, "python", "-c", WORKER_PROBE, uuid.uuid4().hex],
            timeout=95, show_output=False)


def deploy(project: str, candidate: str, image_id: str, timeout: int, *, recovering: bool,
           rollback_config: Path | None = None) -> None:
    compose = ["docker", "compose", "-p", project, "-f", "compose.yaml"]
    env = {"GENEXAM_WORKER_IMAGE": candidate, "GENEXAM_API_IMAGE": candidate}
    running = WORKER if recovering else API
    rollback = None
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
        if rollback_config is not None:
            rollback = prepare_rollback(project, candidate, rollback_config, database)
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
        # Default to forward recovery. An explicitly verified same-schema
        # rollback can restore the prior images while submissions stay paused.
        mark_maintenance("forward-only")
        stop(WORKER)

    try:
        create_verified_backup(database)
        if rollback is None:
            checked(compose + ["run", "--rm", "--no-deps", "--entrypoint", "python", "app",
                               "-m", "alembic", "upgrade", "head"],
                    env=env, timeout=180, show_output=False)
        elif database_revision(database) != rollback.revision:
            raise SystemExit("Database revision changed after draining")
        checked(compose + ["run", "--rm", "--no-deps", "--entrypoint", "python", "app",
                           "-c", API_PROBE], env=env, timeout=90, show_output=False)
        # Candidate API starts behind the same maintenance marker.
        promote(compose, env, image_id, image_id)
    except BaseException:
        if rollback is not None:
            try:
                rollback.restore(database)
                MAINTENANCE.unlink()
            except BaseException:
                print("Rollback failed. Submissions remain paused for forward recovery.")
                raise
            raise SystemExit("Candidate deployment failed. Previous API and worker restored and verified.") from None
        print("Deployment remains in maintenance. Correct the issue and re-run with --resume.")
        raise
    MAINTENANCE.unlink()
    print(f"DEPLOYED API and worker image={candidate}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drain-timeout", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="Forward-recover a suspended deployment")
    parser.add_argument("--rollback-compose", type=Path,
                        help="Previous local Compose file, for verified same-schema rollback")
    args = parser.parse_args()
    if args.drain_timeout < 1:
        parser.error("--drain-timeout must be positive")
    if args.rollback_compose and (args.resume or not args.rollback_compose.is_file()):
        parser.error("--rollback-compose requires an existing file and a new deployment")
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
        image_id = image_identity(candidate)
        deploy(project, candidate, image_id, args.drain_timeout, recovering=args.resume,
               rollback_config=args.rollback_compose)
    finally:
        RELEASE_LOCK.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
