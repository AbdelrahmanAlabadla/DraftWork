# Azure paired backup and recovery

Use PostgreSQL point-in-time recovery with a snapshot of the `draftwork-data` Azure Files share. Track Redis persistence recovery separately.

## Scheduled capture

Run daily during a quiet window from a restricted automation identity. Keep the schedule disabled until the billing and operational review is complete.

1. Pause operations that can add, delete, or replace persisted files. Let accepted jobs finish. Require two successful drain checks and stop the capture if a worker or broker cannot be checked.
2. Take the file-share snapshot. Record its Azure UTC timestamp as the PostgreSQL recovery target, along with the source identities and current migration head. Keep writes paused through the capture. A timestamp alone does not prove consistency.
3. Check that the snapshot can be listed and that PostgreSQL retains the timestamp within its recovery window. Record a success or failure event without credentials or customer content. Resume writes even if capture fails and mark any partial pair unusable.
4. Keep six daily pairs inside the current seven-day PostgreSQL recovery window. Review expiration against the database's actual earliest restore time. Preserve incident and drill checkpoints separately under the applicable retention policy. Enable automated expiration only after reviewing the policy.
5. Alert when a scheduled capture fails, a pair has only one side, or the newest verified point is more than 26 hours old. Rehearse a paired restore in isolation quarterly and after major storage or schema changes. Record restore time and reference-integrity results.

## Restore and validate

Restore PostgreSQL to a new private server and copy the paired snapshot to an isolated share. Never attach a recovery drill to the production broker. Check stored source and structure paths, exact retrieval IDs, and populated exam and answer exports. Test loss of either dependency independently and both together. Reconcile relationships between database rows and files before approving cutover.

For a real incident, preserve current copies before any replacement. Consider switching only the failed dependency when the surviving side is compatible with the recovery point. Otherwise restore the pair. A restore can omit writes after the selected point. Obtain approval before directing production to the restored resources.
