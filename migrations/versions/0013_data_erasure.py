"""Persist retryable data-erasure work independently of the rows it removes."""
from alembic import op

revision = "0013_data_erasure"
down_revision = "0012_account_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE data_erasures (
            id UUID PRIMARY KEY,
            account_digest TEXT UNIQUE,
            clerk_user_id TEXT,
            artifacts JSONB NOT NULL,
            next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMPTZ
        );
        CREATE INDEX data_erasures_pending_idx ON data_erasures (next_attempt_at)
            WHERE completed_at IS NULL;
        CREATE INDEX documents_sha256_idx ON documents (sha256);
    """)


def downgrade() -> None:
    raise RuntimeError("Complete outstanding data erasures before rolling back this migration")
