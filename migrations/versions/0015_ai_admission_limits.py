"""Persist ingestion admissions and classify generation retry allowances."""

from alembic import op

revision = "0015_ai_admission_limits"
down_revision = "0014_clerk_erasure_intents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE ingestion_admissions (
            job_id UUID PRIMARY KEY,
            clerk_user_id TEXT NOT NULL REFERENCES users(clerk_user_id) ON DELETE CASCADE,
            admitted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    op.execute("CREATE INDEX ingestion_admissions_by_account ON ingestion_admissions (clerk_user_id, admitted_at)")
    op.execute("""
        ALTER TABLE generation_admissions
            ADD COLUMN paid_refund BOOLEAN NOT NULL DEFAULT FALSE,
            ADD COLUMN paid_retry BOOLEAN NOT NULL DEFAULT FALSE
    """)


def downgrade() -> None:
    op.execute("ALTER TABLE generation_admissions DROP COLUMN paid_retry, DROP COLUMN paid_refund")
    op.execute("DROP TABLE ingestion_admissions")
