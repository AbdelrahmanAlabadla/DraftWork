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
5. Starts that candidate image with networking disabled. It compares
   `APP_SOURCE_FINGERPRINT` against the expected SHA-256 inside the container.
   The release gate reads the exit status, so log redaction cannot change
   the comparison.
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
- The isolated task checks worker execution without calling OpenRouter or another paid provider. The worker uses a local tokenizer and does not request a GPU.
- Container is removed in a `finally` block.

## CI and coordinated releases

GitHub Actions runs the offline suite, migrates a temporary database, builds the production image, and runs dependency and secret scans. The production image build uses `python scripts/pre_deploy_gate.py --build-verified-image genexam:ci` to embed the source fingerprint and run the same verification as the local gate. Use that command with the release tag when preparing a production image after tests pass. Azure deployment is manual. For a local release, use the coordinated deployment path in `scripts/deploy_worker.py` to gate submissions, drain jobs, verify a backup, apply migrations, test candidate services, and verify promotion. A direct Compose build or restart bypasses those release steps. The regular API and worker container commands check the database against their bundled Alembic heads before starting, so a direct restart with a mismatched schema fails at startup. The manual migration service remains explicitly invoked and the startup check does not apply migrations.

Production requires `OPENROUTER_API_KEY` for document embeddings. Keep it in the deployed secrets configuration. The default embedder uses 64 texts per request and up to 20 concurrent requests per worker process.

For a same-schema local release, pass `--rollback-compose <previous-compose-file>` to `scripts/deploy_worker.py`. Use the Compose file that started the previous services. The deployment pins both previous image IDs and keeps their effective environment in process memory. It permits restoration only when the database revision and the previous and candidate account-retention code match. If candidate verification fails, the script restores both services and reopens submissions after their readiness and task probes pass. Schema changes and interrupted deployments continue to use forward recovery.

## Docker build context

`.dockerignore` excludes `.venv`, `data`, `artifacts`, `reports`, `backups`,
forensic folders, `tests`, `tmp`, and archives. Keeping the context small is
required for a fast gate; the ARG/ENV fingerprint block is placed after the pip
install layer so source changes do not invalidate dependency caching.
