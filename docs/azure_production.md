# DraftWork on Azure Container Apps

Use one Linux AMD64 image digest for the API, worker and manual migration job.
Build from the reviewed commit in a clean checkout with
`python scripts/pre_deploy_gate.py --build-verified-image draftwork:release`.
Run the full test suite with `requirements-dev.txt`. The production image uses
`requirements.txt` and copies only the runtime source, frontend and migrations.
Record the Git commit, source fingerprint, scanned image ID and registry digest
in the release record.

## Redis and PostgreSQL

Azure Managed Redis exposes database 0 only. Set `REDIS_SHARED_DB0=true`,
`CELERY_REDIS_KEY_PREFIX=draftwork:celery:` and `RATE_LIMIT_PREFIX=rl:v1`
consistently across all replicas. Use authenticated URLs for both clients:

```text
rediss://:<URL-encoded-password>@<managed-redis-host>:10000/0?ssl_cert_reqs=required&ssl_check_hostname=true
```

Inject the full URLs through Key Vault-backed Container Apps secrets.
Configure noeviction and supported persistence on the managed service.
Confirm the actual eviction setting in the Azure control plane before opening
traffic, since a managed endpoint can restrict configuration commands.
Verify enqueue, consume, acknowledge, worker restart recovery, and concurrent
limiter counters on the selected tier. Use a non-clustered policy where
available. Kombu uses multi-key operations, so another clustering policy
requires a separate compatibility test. Redis client authentication currently
uses a password from the URL. An Entra-only Redis endpoint requires token
acquisition and refresh support in both clients.

An existing Redis broker cannot be switched to a new key prefix while work is
pending. Stop submissions, drain both ready and unacknowledged messages and
check PostgreSQL for unfinished jobs before switching both applications.
Changing the limiter database or prefix starts fresh counters. Retain
PostgreSQL backups and verify a restore before each schema upgrade. Use
`sslmode=verify-full` with the managed PostgreSQL hostname and trusted root CA.

## Ingress and identity

Enable HTTPS ingress on port 8000 for FastAPI. Set explicit `ALLOWED_HOSTS`,
`CORS_ALLOW_ORIGINS`, `CLERK_AUTHORIZED_PARTIES`, secure `__Host-` cookies
and production Clerk keys. Verify Google sign-in, same-origin sign-out and the
signed erasure webhook. Disable Clerk-native self-deletion so users go through
DraftWork's erasure workflow.

Set `FORWARDED_ALLOW_IPS` only after confirming the actual ingress peers or
trusted proxy CIDR. The image defaults to loopback. Azure appends a hop to
`X-Forwarded-For`. Verify the effective client IP with and without a
user-supplied header and validate HTTPS detection, redirects, HSTS, and origin
checks together. Keep API rate limiting in Enforcement mode and CSP in
Report-Only mode. Check the chosen ingress path with a 100 MiB upload and
realistic export latency inside the documented 240-second HTTP timeout.

Use managed identity for ACR pull and for Key Vault secret references. Verify
private DNS and outbound access for PostgreSQL, Redis, Key Vault, storage,
Clerk, and the configured AI providers. Restrict secrets per workload.

## Storage, probes, and worker lifecycle

Mount the same Azure Files share at `/app/data` on the API and worker and
use `STORAGE_BACKEND=local` and `LOCAL_STORAGE_ROOT=/app/data/storage`.
It holds original PDFs and processing artifacts, processed document and
Assessment Catalog caches, and legacy compatibility data. Confirm that UID
10001 can create, read, atomically replace, and delete files across both apps.
Keep Chromium scratch and temporary working files on per-replica storage.
For historical data, restore the database and storage snapshot together and
reapply the erasure journal before opening access.

Configure Azure HTTP liveness and readiness checks for `/health/live` and
`/health/ready`. Readiness checks database, Redis, and writable file storage.
Verify the probe's Host and scheme work with TrustedHost and HTTPS middleware.
Use an explicit worker health strategy and keep one worker replica while Beat
is embedded. Give Beat writable per-replica schedule storage. Keep worker
ingress disabled. Drain active, reserved and queued work before revision
overlap or shutdown. Avoid multiple schedulers. If scaling workers later,
separate Beat into a singleton workload. Verify that termination behavior and
Redis visibility timeout preserve long-running jobs during interruption.

Run `alembic upgrade head` in one manual job using the same image digest and
dedicated migration credentials. Run `alembic current --check-heads` before
starting the new API and worker. When overriding their startup, supply
container arguments so the image's Alembic head guard remains active for
Uvicorn and Celery. The local coordinated Compose script is a reference for
maintenance, backup, migration and promotion. Azure needs an equivalent
release procedure and a verified forward recovery path.

## Azure references

- [Managed Redis migration and database support](https://learn.microsoft.com/azure/redis/migrate/migrate-basic-standard-premium-understand)
- [Managed Redis settings](https://learn.microsoft.com/azure/redis/configure)
- [Container Apps ingress](https://learn.microsoft.com/azure/container-apps/ingress-overview)
- [Container Apps storage](https://learn.microsoft.com/azure/container-apps/storage-mounts)
- [Container Apps health probes](https://learn.microsoft.com/azure/container-apps/health-probes)
- [Azure PostgreSQL TLS](https://learn.microsoft.com/azure/postgresql/flexible-server/how-to-connect-tls-ssl)
