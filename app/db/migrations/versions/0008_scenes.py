"""Chapters and scenes: turns grouped into something a client can point at.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-03

The rows below give every story that already exists a Chapter 1 with one open
scene holding its turns, so an old save opens on "Chapter 1" like a new one.
The authority for missing structure is still app.story.scenes.ensure_outline(),
which runs when a turn is played: a story that slipped through gains its first
chapter on the next turn instead of erroring, which is why the backfill here is
a convenience and not a guarantee.

Every step is guarded by what the database already holds. SQLite does not roll
its DDL back with the rest of a failed migration here — a run that died
halfway left `chapters` and `stories.tags` behind — so a second run has to
finish the job rather than ask a person to drop tables by hand.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0008"
down_revision: Union[str, None] = "0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _bind():
    return op.get_bind()


def _tables() -> set[str]:
    return set(sa.inspect(_bind()).get_table_names())


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(_bind()).get_columns(table)}


def upgrade() -> None:
    _create_chapters()
    _create_scenes()
    _add_columns()
    _backfill()


def _create_chapters() -> None:
    if "chapters" in _tables():
        return
    op.create_table(
        "chapters",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "story_id",
            sa.Integer(),
            sa.ForeignKey("stories.id", ondelete="CASCADE"),
            index=True,
        ),
        sa.Column("position", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("title", sa.String(200), nullable=False, server_default="Chapter 1"),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="open"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("story_id", "position", name="uq_chapter_story_position"),
    )


def _create_scenes() -> None:
    if "scenes" in _tables():
        return
    op.create_table(
        "scenes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "story_id",
            sa.Integer(),
            sa.ForeignKey("stories.id", ondelete="CASCADE"),
            index=True,
        ),
        sa.Column(
            "chapter_id",
            sa.Integer(),
            sa.ForeignKey("chapters.id", ondelete="CASCADE"),
            index=True,
        ),
        sa.Column("position", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("title", sa.String(200), nullable=True),
        sa.Column("location", sa.String(200), nullable=True),
        sa.Column("background_ref", sa.String(500), nullable=True),
        sa.Column("portrait_ref", sa.String(500), nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="open"),
        sa.Column("opened_at_seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("chapter_id", "position", name="uq_scene_chapter_position"),
    )


def _add_columns() -> None:
    if "tags" not in _columns("stories"):
        op.add_column("stories", sa.Column("tags", sa.JSON(), nullable=True))
    # A plain integer, not an inline FOREIGN KEY: SQLite cannot alter a table
    # to add a constraint, and the batch-mode rewrite would copy the whole
    # transcript to add a link we can maintain in code. The ORM still declares
    # the FK for fresh databases, and nothing in Kai deletes a scene — chapters
    # only go when the story does, and that cascades to turns.
    if "scene_id" not in _columns("story_turns"):
        op.add_column("story_turns", sa.Column("scene_id", sa.Integer(), nullable=True))
    indexed = {i["name"] for i in sa.inspect(_bind()).get_indexes("story_turns")}
    if "ix_story_turns_scene_id" not in indexed:
        op.create_index("ix_story_turns_scene_id", "story_turns", ["scene_id"])


def _backfill() -> None:
    """One chapter and one scene per pre-existing story, each guarded so a
    resumed run cannot create a second Chapter 1."""
    op.execute(
        """
        INSERT INTO chapters (story_id, position, title, status, created_at)
        SELECT s.id, 1, 'Chapter 1',
               CASE WHEN s.status = 'archived' THEN 'closed' ELSE 'open' END,
               s.created_at
        FROM stories s
        WHERE NOT EXISTS (SELECT 1 FROM chapters c WHERE c.story_id = s.id)
        """
    )
    op.execute(
        """
        INSERT INTO scenes
            (story_id, chapter_id, position, status, opened_at_seq, created_at)
        SELECT c.story_id, c.id, 1, ch.status, 0, c.created_at
        FROM chapters c
        JOIN stories ch ON ch.id = c.story_id
        WHERE NOT EXISTS (SELECT 1 FROM scenes x WHERE x.chapter_id = c.id)
        """
    )
    op.execute(
        """
        UPDATE story_turns
        SET scene_id = (
            SELECT s.id FROM scenes s
            WHERE s.story_id = story_turns.story_id AND s.position = 1
        )
        WHERE scene_id IS NULL
          AND EXISTS (
            SELECT 1 FROM scenes s2 WHERE s2.story_id = story_turns.story_id
          )
        """
    )


def downgrade() -> None:
    indexed = {i["name"] for i in sa.inspect(_bind()).get_indexes("story_turns")}
    if "ix_story_turns_scene_id" in indexed:
        op.drop_index("ix_story_turns_scene_id", table_name="story_turns")
    if "scene_id" in _columns("story_turns"):
        op.drop_column("story_turns", "scene_id")
    if "tags" in _columns("stories"):
        op.drop_column("stories", "tags")
    op.drop_table("scenes")
    op.drop_table("chapters")
