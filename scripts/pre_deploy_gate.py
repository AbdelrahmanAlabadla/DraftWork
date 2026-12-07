"""Pre-deployment gate for DraftWork worker images.

Runs:
1. static/import checks for the refactored Validator architecture;
2. the fast production-path smoke suite (real orchestration, mocked LLMs);
3. builds a candidate worker image and verifies it contains the tested revision;
4. starts the candidate Celery worker on an isolated queue and confirms it
   becomes healthy without touching the production worker.

Use ``scripts/deploy_worker.py`` for protected deployment.  Plain
``docker compose up`` bypasses this gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MARKER = ROOT / "tmp" / "pre_deploy_candidate.json"
SMOKE_TESTS = [
    "tests/test_production_path_smoke.py",
    "tests/test_full_pipeline_mock.py::test_full_two_model_pipeline_real_validation_assembly_and_export",
    "tests/test_draftwork_40q_readonly_e2e.py::test_40q_mocked_end_to_end_pipeline",
    "tests/test_error_logging_and_checkpoint_safety.py::test_repair_coordinator_telemetry_path_calls_valid_recorder",
    "tests/test_independent_model_recovery.py::test_models_run_isolated_local_lifecycles_and_cross_model_runs_after",
    "tests/test_independent_model_recovery.py::test_single_model_cross_model_recovery_does_not_shadow_model_helper",
    "tests/test_independent_model_recovery.py::test_one_cross_model_target_completes_targeted_recovery_and_final_scan",
    "tests/test_independent_model_recovery.py::test_two_model_cross_model_targets_run_concurrently_and_merge",
    "tests/test_exam_bfe29ab579f1_regressions.py::test_batched_candidate_gate_rejects_only_the_conflicting_candidate",
    "tests/test_multi_validator.py::test_missing_validator_request_record_is_reconstructed_from_authoritative_exam",
    "tests/test_repair_manifest.py::test_missing_slot_manifest_derives_question_type_without_nameerror",
    "tests/test_catalog_batch_reliability.py::test_adjacent_uuid_transposition_is_canonicalized_to_allowed_evidence",
    "tests/test_planner_v2.py::test_duplicate_fitb_slot_repairs_from_unused_bank_entry",
    "tests/test_recovery_v3.py::test_recovery_strategy_schema_accepts_variation_and_rejects_invented_strategy",
    "tests/test_backup_recovery_integration.py::test_switch_variation_keeps_task_and_applies_alternate_spec",
    "tests/test_backup_recovery_integration.py::test_rejected_variation_is_skipped_without_blacklisting_whole_task",
    "tests/test_backup_recovery_integration.py::test_exhausted_repair_plan_is_reassessed_to_task_switch",
    "tests/test_multi_repair.py::test_fitb_invalid_word_bank_routes_to_options_repair",
    "tests/test_multi_repair.py::test_numeric_mcq_repair_routes_option_answer_and_certificate",
    "tests/test_multi_repair.py::test_definition_unit_repair_routes_answer_and_certificate",
    "tests/test_multi_repair.py::test_essay_wrong_variation_routes_certificate_dependency",
    "tests/test_fitb_two_stage.py::test_repaired_distractor_rebuilds_shared_word_bank_without_stale_terms",
    "tests/test_static_check.py",
    "tests/test_graph_pipeline_integration.py::test_state_graph_preserves_contracts_through_recovery_lifecycles",
    "tests/test_graph_pipeline_integration.py::test_resume_router_keeps_durable_plan_and_partial_questions",
    "tests/test_pipeline_completion_and_versioned_repair.py::test_cancelled_job_schedules_no_validation_or_recovery_work",
]
from scripts.deployment_output import read_identifier, run

IMAGE_REPO = "genexam-worker"
def source_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = sorted(
        [
            *(ROOT / "app").rglob("*.py"),
            *(ROOT / "migrations").rglob("*.py"), *(ROOT / "migrations").rglob("*.sql"),
            *(path for path in (ROOT / "FrontEnd").rglob("*") if path.is_file()),
            *(path for path in (ROOT / "scripts").glob("*.py") if not path.name.startswith("live_")),
            ROOT / "compose.yaml", ROOT / "requirements-dev.txt",
            ROOT / "alembic.ini", ROOT / ".dockerignore", ROOT / "requirements.txt",
            ROOT / "Dockerfile",
        ]
    )
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"GATE FAILED: {message}")


def static_checks() -> None:
    result = run([sys.executable, str(ROOT / "scripts" / "static_check.py")])
    require(result.returncode == 0, "static/import checks failed")


def smoke_tests(extra_tests: list[str] | None = None) -> None:
    result = run([
        sys.executable, "-m", "pytest", *SMOKE_TESTS, *(extra_tests or []),
        "-q", "-rs", "-p", "no:cacheprovider",
    ])
    require(result.returncode == 0, "production-path smoke tests failed")


def build_candidate(fingerprint: str, tag: str | None = None) -> str:
    commit = read_identifier(["git", "rev-parse", "HEAD"], r"[0-9a-f]{40}")
    tag = tag or f"{IMAGE_REPO}:smoke-{fingerprint[:12]}"
    result = run([
        "docker", "build", "--platform", "linux/amd64",
        "--build-arg", f"GIT_COMMIT={commit}",
        "--build-arg", f"SOURCE_FINGERPRINT={fingerprint}",
        "-t", tag, ".",
    ])
    require(result.returncode == 0, "candidate image build failed")
    return tag


def verify_image(tag: str, fingerprint: str, commit: str | None = None) -> None:
    require(re.fullmatch(r"[0-9a-f]{64}", fingerprint) is not None,
            "expected source fingerprint is not a SHA-256 digest")
    probe = (
        "import os, sys\n"
        "if os.environ.get('APP_SOURCE_FINGERPRINT') != sys.stdin.read():\n"
        "    sys.exit(78)\n"
        "import app.online.validator, app.online.validation.orchestrator, "
        "app.online.validation.recovery, app.online.independent_recovery, "
        "app.online.graph, app.jobs.celery_app"
    )
    result = run(
        ["docker", "run", "--rm", "--network", "none", "-i", "--entrypoint", "python", tag, "-c", probe],
        input_text=fingerprint, show_output=False, timeout=45,
    )
    require(result.returncode != 78, "candidate image source fingerprint does not match tested source")
    require(result.returncode == 0, "candidate image verification container failed")
    if commit is not None:
        require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "invalid expected Git commit")
        identity = run(
            ["docker", "run", "--rm", "--network", "none", "--read-only", "-i",
             "--entrypoint", "python", tag, "-c",
             "import importlib.util, os, sys; from pathlib import Path; "
             "sys.exit(78 if os.environ.get('APP_GIT_COMMIT') != sys.stdin.read() else "
             "1 if importlib.util.find_spec('pytest') or any(Path(p).exists() "
             "for p in ('.env','.env.production','.git','.github','tests','docs','scripts')) else 0)"],
            input_text=commit, show_output=False, timeout=30,
        )
        require(identity.returncode != 78, "candidate image Git commit does not match tested revision")
        require(identity.returncode == 0, "candidate contains development files or failed identity checks")
    print("Candidate image fingerprint and imports verified")


def verify_candidate_worker(tag: str, fingerprint: str) -> None:
    nonce = uuid.uuid4().hex
    name = f"genexam-worker-smoke-{nonce}"
    network = f"genexam-smoke-{nonce}"
    queue = f"smoke-{nonce}"
    broker = f"{name}-redis"
    image = read_identifier(
        ["docker", "inspect", "--format", "{{.Image}}", "genexam-redis"], r"sha256:[0-9a-f]{64}",
    )
    started = run(["docker", "network", "create", "--internal", network])
    require(started.returncode == 0, "cannot create isolated candidate network")
    try:
        redis = run(["docker", "run", "-d", "--name", broker, "--network", network,
                     image])
        require(redis.returncode == 0, "cannot start isolated smoke broker")
        common = ["--network", network, "-e", "APP_ENV=test", "-e",
                  f"CELERY_BROKER_URL=redis://{broker}:6379/0",
                  "-e", "REDIS_SHARED_DB0=true", "-e", "CELERY_REDIS_KEY_PREFIX=draftwork-smoke:",
                  "-e", "DEPLOYMENT_SMOKE_ONLY=1"]
        worker = run(["docker", "run", "-d", "--name", name, *common,
                      "--entrypoint", "celery", tag, "-A",
                      "app.jobs.celery_app:celery_app", "worker", "--loglevel=WARNING",
                      "--pool=solo", "--concurrency=1", "-Q", queue])
        require(worker.returncode == 0, "isolated candidate worker did not start")
        probe = (
            "import os,sys,time; from redis import Redis; "
            "from app import config; from app.jobs.celery_app import celery_app; "
            "r=Redis.from_url(os.environ['CELERY_BROKER_URL']); "
            "celery_app.send_task('genexam.deployment_smoke', args=[sys.argv[2]], queue=sys.argv[1]); "
            "deadline=time.monotonic()+60\n"
            "while time.monotonic()<deadline:\n"
            " if r.get(config.broker_key('deployment-smoke:'+sys.argv[2])) == sys.argv[2].encode(): sys.exit(0)\n"
            " time.sleep(0.5)\n"
            "sys.exit(1)"
        )
        result = run(["docker", "run", "--rm", *common, "--entrypoint", "python",
                      tag, "-c", probe, queue, nonce], timeout=75, show_output=False)
        require(result.returncode == 0, "isolated candidate did not complete its smoke task")
        print(f"Candidate worker completed isolated smoke task: {fingerprint[:12]}")
    finally:
        run(["docker", "rm", "-f", name, broker], show_output=False)
        run(["docker", "network", "rm", network], show_output=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-only", action="store_true")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--skip-image", action="store_true")
    parser.add_argument("--build-verified-image", metavar="TAG",
                        help="Build and verify an image after the offline suite in CI")
    parser.add_argument(
        "--extra-test", action="append", default=[],
        help="Additional test node (used only to verify the gate itself).",
    )
    args = parser.parse_args()
    if shutil.which("docker") is None:
        raise SystemExit("GATE FAILED: docker is required")
    if args.build_verified_image:
        if args.tests_only or args.static_only or args.skip_image or args.extra_test:
            parser.error("--build-verified-image is a standalone action")
        fingerprint = source_fingerprint()
        commit = read_identifier(["git", "rev-parse", "HEAD"], r"[0-9a-f]{40}")
        verify_image(build_candidate(fingerprint, args.build_verified_image), fingerprint, commit)
        return 0
    static_checks()
    if args.static_only:
        print("GATE PASS (static only)")
        return 0
    smoke_tests(args.extra_test)
    if args.tests_only:
        print("GATE PASS (tests only)")
        return 0
    fingerprint = source_fingerprint()
    if args.skip_image:
        print(f"GATE PASS (image skipped) fingerprint={fingerprint}")
        return 0
    tag = build_candidate(fingerprint)
    verify_image(tag, fingerprint, read_identifier(["git", "rev-parse", "HEAD"], r"[0-9a-f]{40}"))
    verify_candidate_worker(tag, fingerprint)
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({
        "image": tag, "fingerprint": fingerprint, "tested_at": time.time(),
    }), encoding="utf-8")
    print(f"GATE PASS image={tag} fingerprint={fingerprint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
