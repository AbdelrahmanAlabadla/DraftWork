# Erasure recovery and historical storage

## Clerk delivery

After release approval, subscribe a Clerk instance-specific endpoint to `user.deleted` at `/webhooks/clerk` and configure its `CLERK_WEBHOOK_SIGNING_SECRET` on the API. Keep delivery retries and alerts enabled. The API verifies the signature and timestamp against the original bytes and acknowledges only after committing the account digest. Duplicate events converge on the same intent. A committed intent blocks session claims, account creation, and new account jobs. Existing jobs can reach a terminal state before the worker erases the account. A Clerk-originated erasure avoids sending another identity deletion to Clerk.

Inspect the age and count of pending rows in `clerk_erasure_intents` and `data_erasures`. Alert on overdue rows without exporting subjects, storage keys, or payloads to log collectors. Clerk's replay window for `user.deleted` is seven days. If delivery cannot be recovered, verify the identity status in Clerk and reconcile the missing event through an approved operator process. [Clerk webhook delivery](https://clerk.com/docs/guides/development/webhooks/overview)

## Restoring a database or storage backup

The application commits erasure intents and receipts to PostgreSQL. Completed receipts retain stable account digests or owner and asset identifiers, plus the minimal storage manifest, for `ERASURE_RECEIPT_RETENTION_DAYS` after completion. The default is 90 days. Align this period with the oldest database and storage snapshots that can be restored. Keep encrypted PostgreSQL WAL or an equivalent independently recoverable erasure journal through the last acknowledged deletion before recovery. A periodic journal export alone can leave a gap after its last capture. Confirm the recovery point before restoring access.

1. Quarantine the restored database and storage, with no public traffic and no ordinary workers. Restore into a database with a distinct name and migrate to the current schema. Retain the original database or recover the latest journal into a separate source database.
2. Point `ERASURE_JOURNAL_SOURCE_DSN` at the latest verified journal with read-only credentials. Point `ERASURE_RESTORE_TARGET_DSN` at the isolated target, then run `python -m scripts.replay_erasure_journal`. The dry run exercises ownership checks and rolls the transaction back. Investigate any missing provenance, changed ownership, active job, schema error, or recovery-point gap before proceeding.
3. Run the same command with `--apply` to replay into the target. It reinstates Clerk fences, removes resurrected exam and document rows, and queues file work. Drain upstream intents and artifact erasures with the recovery worker against the **restored** storage, then verify both pending counts and target access. Pending DraftWork-originated requests can still require the originally authorized Clerk deletion. Preserve the latest journal and restrict access to it like a backup.
4. Resume traffic only after reconciling all post-snapshot erasures. If the latest journal is unavailable, or the snapshot predates available receipts, keep the restore quarantined and reconcile against the remaining authorized records before serving it.

The isolated rehearsal used `pg_dump` before erasure and `pg_restore` into a separate database. The dry run preserved the restored rows. Applying the journal fenced the erased account, removed the restored document, kept the unrelated account, and drained the replayed queue. No identity API was called.

## Clerk user self-deletion

For each DraftWork Clerk instance, open **User & authentication → User model → User permissions** and turn off **Allow users to delete their accounts**. Verify the permission is disabled for existing as well as new users. DraftWork's Delete Account page sends the confirmed request to its authenticated erasure endpoint. The Clerk appearance setting hides its in-app danger section for UI consistency. The Clerk permission blocks Frontend API self-deletion and applies outside DraftWork's UI, including the Account Portal. Keep the signed `user.deleted` webhook active for administrator-initiated Clerk deletions. [Clerk user permissions](https://clerk.com/docs/guides/configure/auth-strategies/sign-up-sign-in-options#user-model)
