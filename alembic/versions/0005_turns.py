"""Keep turn order stable and allow owners to flag unsupported answers."""

from alembic import op

revision = "0005_turns"
down_revision = "0004_locations"


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN sequence bigint, ADD COLUMN unsupported boolean NOT NULL DEFAULT false")
    op.execute("""
        WITH ordered AS (
            SELECT id, row_number() OVER (
                PARTITION BY conversation_id ORDER BY created_at,
                CASE WHEN lower(role)='user' THEN 0 ELSE 1 END, id
            ) AS n FROM messages
        )
        UPDATE messages SET sequence=ordered.n FROM ordered WHERE messages.id=ordered.id
    """)
    op.execute("ALTER TABLE messages ALTER COLUMN sequence SET NOT NULL")
    op.create_unique_constraint("uq_message_position", "messages", ["conversation_id", "sequence"])


def downgrade() -> None:
    op.drop_column("messages", "sequence")
    op.drop_column("messages", "unsupported")
