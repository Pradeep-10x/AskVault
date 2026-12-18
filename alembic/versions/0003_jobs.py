"""Keep dispatch state with each document and recover stranded uploads."""

from alembic import op

revision = "0003_jobs"
down_revision = "0002_index_revision"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE documents ADD COLUMN job_id uuid,
            ADD COLUMN dispatch_at timestamptz,
            ADD COLUMN attempts bigint NOT NULL DEFAULT 0,
            ADD COLUMN failure_kind varchar(32),
            ADD COLUMN replaces_id uuid,
            ADD COLUMN version bigint NOT NULL DEFAULT 1
    """)
    op.execute("CREATE INDEX ix_documents_dispatch_at ON documents(dispatch_at)")
    op.execute("""UPDATE documents SET job_id=gen_random_uuid(), dispatch_at=now()
                  WHERE status='PROCESSING' AND deleted_at IS NULL""")


def downgrade() -> None:
    for column in ("job_id", "dispatch_at", "attempts", "failure_kind", "replaces_id", "version"):
        op.drop_column("documents", column)
