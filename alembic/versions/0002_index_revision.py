"""Version cached search results alongside the project index."""

import sqlalchemy as sa
from alembic import op

revision = "0002_index_revision"
down_revision = "0001_initial_schema"


def upgrade() -> None:
    op.add_column("projects", sa.Column("index_revision", sa.BigInteger(), nullable=False, server_default="0"))


def downgrade() -> None:
    op.drop_column("projects", "index_revision")
