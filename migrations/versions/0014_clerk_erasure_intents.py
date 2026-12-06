"""Record upstream deletions and retain minimal receipts for restore replay."""
from alembic import op

revision = "0014_clerk_erasure_intents"
down_revision = "0013_data_erasure"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE clerk_erasure_intents (
            account_digest TEXT PRIMARY KEY,
            next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMPTZ
        );
        CREATE INDEX clerk_erasure_intents_pending_idx
            ON clerk_erasure_intents (next_attempt_at) WHERE completed_at IS NULL;
        ALTER TABLE data_erasures
            ADD COLUMN owner_user_id UUID,
            ADD COLUMN target_kind TEXT CHECK (target_kind IN ('account', 'document', 'exam', 'restore_artifacts')),
            ADD COLUMN target_id TEXT,
            ADD COLUMN restore_manifest JSONB NOT NULL DEFAULT '{}'::jsonb;
    """)


def downgrade() -> None:
    raise RuntimeError("This downgrade would remove account fences and restore receipts")
