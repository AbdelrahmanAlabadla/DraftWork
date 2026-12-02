"""Persist legal confirmations and dismissal preference by Clerk account."""
from alembic import op

revision = "0010_account_legal"
down_revision = "0009_evaluation_analytics_benchmarks"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE account_legal (
            clerk_user_id TEXT PRIMARY KEY REFERENCES users(clerk_user_id) ON DELETE CASCADE,
            terms_version TEXT,
            terms_at TIMESTAMPTZ,
            privacy_version TEXT,
            privacy_at TIMESTAMPTZ,
            copyright_version TEXT,
            copyright_at TIMESTAMPTZ,
            ai_disclaimer_version TEXT
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE account_legal")
