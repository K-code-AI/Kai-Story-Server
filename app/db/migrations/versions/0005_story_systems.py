"""Worlds, lore entries, character library; story links + VN groundwork.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-03
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "worlds",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("rules", sa.Text(), nullable=True),
        sa.Column("tech_level", sa.String(120), nullable=True),
        sa.Column("magic_level", sa.String(120), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "lore_entries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("world_id", sa.Integer(), sa.ForeignKey("worlds.id", ondelete="CASCADE"), index=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("content", sa.Text(), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=True),
        sa.Column("pinned", sa.Boolean(), nullable=True),
    )
    op.create_table(
        "characters",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("personality", sa.Text(), nullable=True),
        sa.Column("appearance", sa.Text(), nullable=True),
        sa.Column("greeting", sa.Text(), nullable=True),
        sa.Column("example_dialogs", sa.Text(), nullable=True),
        sa.Column("stats", sa.JSON(), nullable=True),
        sa.Column("portrait_ref", sa.String(500), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=True),
        sa.Column("source", sa.String(16), nullable=True),
        sa.Column("source_meta", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    with op.batch_alter_table("stories") as batch_op:
        batch_op.add_column(sa.Column("world_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("character_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("genre", sa.String(60), nullable=True))
        batch_op.add_column(sa.Column("cover_image", sa.String(500), nullable=True))
        batch_op.create_foreign_key(
            "fk_stories_world", "worlds", ["world_id"], ["id"], ondelete="SET NULL"
        )
        batch_op.create_foreign_key(
            "fk_stories_character", "characters", ["character_id"], ["id"], ondelete="SET NULL"
        )
        batch_op.create_index("ix_stories_world_id", ["world_id"])
        batch_op.create_index("ix_stories_character_id", ["character_id"])


def downgrade() -> None:
    with op.batch_alter_table("stories") as batch_op:
        batch_op.drop_index("ix_stories_character_id")
        batch_op.drop_index("ix_stories_world_id")
        batch_op.drop_constraint("fk_stories_character", type_="foreignkey")
        batch_op.drop_constraint("fk_stories_world", type_="foreignkey")
        batch_op.drop_column("cover_image")
        batch_op.drop_column("genre")
        batch_op.drop_column("character_id")
        batch_op.drop_column("world_id")
    op.drop_table("characters")
    op.drop_table("lore_entries")
    op.drop_table("worlds")
