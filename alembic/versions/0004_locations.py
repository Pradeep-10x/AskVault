"""Record page and cleaned-text positions on new passages."""

import sqlalchemy as sa
from alembic import op

revision = "0004_locations"
down_revision = "0003_jobs"


def upgrade() -> None:
    op.add_column("chunks", sa.Column("location", sa.JSON()))


def downgrade() -> None:
    op.drop_column("chunks", "location")
