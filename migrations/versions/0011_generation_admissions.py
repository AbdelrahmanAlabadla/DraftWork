"""Persist public generation admission independently of job retention."""
from alembic import op

revision = "0011_generation_admissions"
down_revision = "0010_account_legal"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE generation_admissions (
            job_id UUID PRIMARY KEY,
            clerk_user_id TEXT NOT NULL REFERENCES users(clerk_user_id) ON DELETE CASCADE,
            admitted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            refunded BOOLEAN NOT NULL DEFAULT FALSE,
            idempotency_key TEXT,
            request_hash TEXT
        )
    """)
    op.execute("""
        CREATE INDEX generation_admissions_by_account
        ON generation_admissions (clerk_user_id, admitted_at)
    """)
    op.execute("""
        CREATE UNIQUE INDEX generation_admissions_idempotency
        ON generation_admissions (clerk_user_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL
    """)


def downgrade() -> None:
    op.execute("DROP TABLE generation_admissions")
