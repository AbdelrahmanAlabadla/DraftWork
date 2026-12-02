"""Detach durable sources and their index provenance from browser sessions."""
from alembic import op

revision = "0012_account_documents"
down_revision = "0011_generation_admissions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE documents ADD COLUMN user_id UUID REFERENCES users(id) ON DELETE RESTRICT;
        UPDATE documents d SET user_id = s.user_id FROM sessions s WHERE d.session_id = s.id;
        CREATE INDEX documents_account_created_idx ON documents (user_id, created_at DESC);
        ALTER TABLE documents ALTER COLUMN session_id DROP NOT NULL;
        ALTER TABLE documents DROP CONSTRAINT documents_session_id_fkey;
        ALTER TABLE documents ADD CONSTRAINT documents_session_id_fkey
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL;
        ALTER TABLE document_chunks DROP CONSTRAINT document_chunks_session_id_fkey;
        ALTER TABLE document_chunks ADD CONSTRAINT document_chunks_session_id_fkey
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL;
        ALTER TABLE jobs ALTER COLUMN session_id DROP NOT NULL;
        ALTER TABLE jobs DROP CONSTRAINT jobs_session_id_fkey;
        ALTER TABLE jobs ADD CONSTRAINT jobs_session_id_fkey
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL;
    """)


def downgrade() -> None:
    raise RuntimeError("Downgrading document ownership would risk deleting retained documents")
