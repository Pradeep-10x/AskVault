"""Keep retired originals available to citations during the retention window."""

import sqlalchemy as sa

from alembic import op

revision = "0006_retired_versions"
down_revision = "0005_turns"


def upgrade() -> None:
    op.add_column("documents", sa.Column("retired_at", sa.DateTime(timezone=True)))
    op.execute("""
        UPDATE documents AS old
        SET retired_at = old.deleted_at
        WHERE old.deleted_at IS NOT NULL
            AND EXISTS (SELECT 1 FROM documents AS new
                        WHERE new.replaces_id = old.id AND new.status = 'READY')
    """)


def downgrade() -> None:
    op.drop_column("documents", "retired_at")
