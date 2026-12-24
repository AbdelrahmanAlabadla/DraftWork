# Unified pipeline rollout

New document ingestion uses V3 by default. Set `V3_OFFLINE_ENABLED=false` on the ingestion worker environment to select legacy chunking for new documents. Existing published indexes remain associated with their stored artifact version and retrieval IDs.

## Checkpoint boundary

This release uses `slot-generation-typed-v3`, `calibrated-typed-v6`, and `plan-v14-typed-checkpoint`. The generation entry point rejects incompatible unfinished checkpoints before running the graph. Finish active jobs on the build that created them. Completed documents and exams remain available through their existing read and export paths.

## Deploy after draining

1. Record the current API and worker image digests, database revision, and configuration. Keep the previous images available.
2. Pause new uploads, generation, replay, and benchmark submissions from public, administrative, and scheduled entry points. Keep the old workers and recovery processes available to finish work already accepted.
3. Wait for zero queued, running, or retrying jobs and zero queued or running benchmarks. Check the broker for ready, scheduled, and reserved work. If the drain times out or cannot be verified, keep the previous release in place.
4. Replace the API and workers together. Perform the normal migration-head and readiness checks with submissions paused. Verify broker connectivity, matching release identities, and an existing document and completed exam read or export.
5. Re-enable submissions after the checks pass. Monitor ingestion completion, cache hits, checkpoint-version errors, queue age, and provider failures.

## Storage and rollout scope

This release adds no database migration or mandatory reindex. V3 versions new processed artifacts separately. Existing generated exams and published document indexes retain their stored IDs. Preserve old cache artifacts needed by published documents, subject to the normal retention policy.

## Rollback

To switch new ingestion back to the legacy engine, set `V3_OFFLINE_ENABLED=false` and restart the ingestion workers as a coordinated configuration change. Published V3 documents retain their existing indexes. To roll back the full application, pause and drain the active release first, then restore the previous API and worker images together. Confirm readiness and review the behavior of the previous frontend against the legacy flat projection before reopening submissions.

The repository's `scripts/deploy_worker.py` checks the database drain and coordinates replacement. Verify submission controls and broker state in the deployment environment before using it.
