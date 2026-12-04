"""Stories draw their own scenes unless somebody says otherwise.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-04

Between-turn art is the difference between a story that has pictures and a
story where somebody remembers to press a button every scene, so the default
has to be the one a first-time player sees working. It is also a per-story
switch rather than a global one: a text-only story someone is keeping in the
background should not spend the GPU every turn, and a household running an
LLM on the same card needs a place to say "words first" for one story without
turning the illustration pipeline off for the others.

`server_default` is what an existing row gets, and it is `1` deliberately — a
story played before this column existed was drawn on demand, and the person who
played it asked for pictures every scene by hand. Turning that into a switch
that starts off would quietly take the pictures away.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0010"
down_revision: Union[str, None] = "0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    if "auto_art" not in _columns("stories"):
        op.add_column(
            "stories",
            sa.Column("auto_art", sa.Boolean(), nullable=False, server_default="1"),
        )


def downgrade() -> None:
    if "auto_art" in _columns("stories"):
        with op.batch_alter_table("stories") as batch_op:
            batch_op.drop_column("auto_art")
