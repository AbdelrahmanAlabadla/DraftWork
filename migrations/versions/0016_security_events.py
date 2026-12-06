"""Store aggregate security decisions without request or account data."""
from alembic import op

revision = "0016_security_events"
down_revision = "0015_ai_admission_limits"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE security_events (
            batch_id uuid NOT NULL,
            occurred_at timestamptz NOT NULL,
            category text NOT NULL CHECK (category IN (
                'auth_failed', 'authorization_denied', 'rate_limited'
            )),
            reason_code text NOT NULL,
            event_count bigint NOT NULL CHECK (event_count > 0),
            PRIMARY KEY (batch_id, occurred_at, category, reason_code)
        );
        CREATE INDEX security_events_occurred_at_idx ON security_events (occurred_at);
    """)


def downgrade() -> None:
    op.drop_table("security_events")
