# Pre-Deployment Smoke Gate

## Environment and internal services

Use `.env.production.example` as the template for an untracked `.env.production`.
Inject provider, database, Redis and application secrets through the deployment
platform. Run Compose with `--env-file .env.production` so it uses the
production settings for interpolation and for the API, worker and migrations.
Use `DATABASE_URL` for the application's normal database connection.
`DOCKER_DATABASE_URL` is an optional Compose override for deployments where
containers need a different hostname. The PostgreSQL endpoint must be reachable
from the containers, and production requires TLS for remote PostgreSQL.
Retain `127.0.0.1` in both `ALLOWED_HOSTS` and `FORWARDED_ALLOW_IPS` for the
container readiness probe. Append only the actual ingress proxy addresses to
`FORWARDED_ALLOW_IPS`.

Set the same high-entropy `REDIS_PASSWORD` for Redis, the API and the worker.
The default Compose stack keeps Redis on the project network. Use that network
only for trusted services. For local tools that run outside Docker, add
`-f compose.yaml -f compose.local.yaml` to the Compose command to publish Redis
on your machine's loopback interface.

## Protected command

```bash
python scripts/deploy_worker.py
```

This is the only supported worker release path. It runs the full gate, then
promotes the exact candidate image and verifies the running worker's source
fingerprint.

## Fast developer checks

```bash
python scripts/static_check.py          # imports + AST undefined/shadow checks
python scripts/pre_deploy_gate.py --tests-only   # static + smoke tests (~20s)
```

## Full gate

```bash
python scripts/pre_deploy_gate.py
```

The full gate:

1. Compiles/imports the production modules and checks for undefined names and
   helper shadowing (`scripts/static_check.py`).
2. Runs the fast production-path smoke suite: real validator orchestration,
   Repair telemetry, single- and two-model cross-model recovery, duplicate
   batching, canonical-request reconstruction, missing-slot manifest, graph
   routing, cancellation, assembly, persistence/export handoff.
3. Computes a SHA-256 fingerprint of `app/**/*.py`, `requirements.txt`, and
   `Dockerfile`.
4. Builds `genexam-worker:smoke-<fingerprint>` with the fingerprint and git
   commit embedded.
5. Starts that candidate image and verifies its `APP_SOURCE_FINGERPRINT`
   matches the tested source.
6. Starts an isolated candidate Celery worker on queue `smoke-<uuid>` (no beat,
   solo pool), waits for its health check, then removes it. The production
   worker is never touched.

## Why the fingerprint matters

Host tests alone are insufficient because the worker runs a baked image. The
candidate image carries `APP_SOURCE_FINGERPRINT`; the gate refuses to continue if
the image and host source differ. `scripts/deploy_worker.py` re-checks the
running container after promotion.

## Candidate isolation

- Queue: unique `smoke-*` queue, so no production job is consumed.
- No `--beat`; no scheduled production work.
- Embeddings forced to CPU and no CUDA requirement.
- Container is removed in a `finally` block.

## Unprotected paths

There is no CI workflow in this repository, so the following still bypass the
gate:

```bash
docker compose build worker
docker compose up -d worker
```

Do not use them for releases. A CI job (when added) should run
`python scripts/pre_deploy_gate.py` and deploy only from its candidate tag.
Ordinary application (`app`) deployments are outside this worker gate.

## Docker build context

`.dockerignore` excludes `.venv`, `data`, `artifacts`, `reports`, `backups`,
forensic folders, `tests`, `tmp`, and archives. Keeping the context small is
required for a fast gate; the ARG/ENV fingerprint block is placed after the pip
install layer so source changes do not invalidate dependency caching.
