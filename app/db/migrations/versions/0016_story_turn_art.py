"""The transcript keeps its pictures.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-18

A story read as text, picture, answer, text, picture — but the pictures had
one slot and were forgotten the moment a newer one landed, so the history
showed words with no drawings between them. Each turn now keeps the list of
pictures filed for it (`art`, a list of {"ref", "slot"}), stamped by
attach() on the turn being drawn for, and the play screen draws them under
the words they belong to.

Turns written before this migration have no pictures listed: their renders
live on the scene and story rows still, and the slot above the transcript
keeps showing the newest of them.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0016"
down_revision: Union[str, None] = "0015"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    if "art" not in _columns("story_turns"):
        op.add_column("story_turns", sa.Column("art", sa.JSON(), nullable=True))


def downgrade() -> None:
    if "art" in _columns("story_turns"):
        with op.batch_alter_table("story_turns") as batch_op:
            batch_op.drop_column("art")
