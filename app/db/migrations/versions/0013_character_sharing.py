"""A character can be shared the way a story is.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-04

The shelf took stories from the start of M5 and stopped there, which left the
one thing players actually trade — a character card — with nowhere to go. You
could import her from a PNG, and then she lived in one account forever.

`published` and `published_at` are the same pair `stories` got, for the same
reasons: sharing is a decision somebody makes, and taking a card down should not
erase that it was ever up. `forked_from` is the difference between the two
tables worth naming. A story fork borrows a *premise* and writes its own turns,
so the pointer is about credit; a character "fork" is a copy of the card that
the reader now owns outright, so the pointer is credit *and* the reason the copy
can never be a pointer itself — an added character that still referenced the
author's row would let a stranger edit her by playing with her.

Defaults are the shape of a card that was typed by hand: not shared, never
shared, borrowed from nothing. Every existing row means exactly what it meant
before this revision."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0013"
down_revision: Union[str, None] = "0012"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_ADDED = {
    "published": lambda: sa.Column(
        "published", sa.Boolean(), nullable=False, server_default="0"
    ),
    "published_at": lambda: sa.Column(
        "published_at", sa.DateTime(timezone=True), nullable=True
    ),
    "forked_from": lambda: sa.Column("forked_from", sa.Integer(), nullable=True),
}

_FK = "fk_characters_forked_from"


def _columns() -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns("characters")}


def _indexes() -> set[str]:
    return {i["name"] for i in sa.inspect(op.get_bind()).get_indexes("characters")}


def upgrade() -> None:
    have = _columns()
    for name in ("published", "published_at"):
        if name not in have:
            op.add_column("characters", _ADDED[name]())
    if "forked_from" not in have:
        # SQLite cannot ALTER a constraint into a table that already exists, and
        # batch mode can only move a constraint it can name — so the pointer is
        # added as a plain column and the foreign key is then created with a
        # name of its own.
        with op.batch_alter_table(
            "characters",
            naming_convention={"fk": "fk_%(table_name)s_%(column_0_name)s"},
        ) as batch_op:
            batch_op.add_column(_ADDED["forked_from"]())
            batch_op.create_foreign_key(
                _FK, "characters", ["forked_from"], ["id"], ondelete="SET NULL"
            )
    if "ix_characters_forked_from" not in _indexes():
        op.create_index(
            "ix_characters_forked_from", "characters", ["forked_from"]
        )


def downgrade() -> None:
    have = _columns()
    if "ix_characters_forked_from" in _indexes():
        op.drop_index("ix_characters_forked_from", table_name="characters")
    if have:
        with op.batch_alter_table(
            "characters",
            naming_convention={"fk": "fk_%(table_name)s_%(column_0_name)s"},
        ) as batch_op:
            for name in reversed(list(_ADDED)):
                if name in have:
                    batch_op.drop_column(name)
