"""Durable story memories (facts, goals, traits, summaries) and provenance.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-03

The sqlite-vec index over these rows is deliberately NOT created here: a
virtual table needs the extension loaded on the connecting handle, and a
migration must also run under a plain sqlite shell. The index is derived
data, created at startup by app.story.memory_service.ensure_index() and
rebuildable at any time from `memories.embedding`.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "memories",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "story_id",
            sa.Integer(),
            sa.ForeignKey("stories.id", ondelete="CASCADE"),
            index=True,
        ),
        sa.Column("kind", sa.String(16), nullable=False, server_default="fact"),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("importance", sa.Integer(), nullable=False, server_default="5"),
        sa.Column("pinned", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("source", sa.String(12), nullable=False, server_default="model"),
        sa.Column(
            "turn_id",
            sa.Integer(),
            sa.ForeignKey("story_turns.id", ondelete="SET NULL"),
            index=True,
            nullable=True,
        ),
        sa.Column("dedupe_key", sa.String(160), nullable=False, server_default=""),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("embedding_model", sa.String(191), nullable=True),
        sa.Column("embedding_dim", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("story_id", "dedupe_key", name="uq_memory_story_identity"),
    )


def downgrade() -> None:
    op.drop_table("memories")
