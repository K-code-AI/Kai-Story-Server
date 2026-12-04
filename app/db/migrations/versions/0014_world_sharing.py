"""A setting can be shared the way a card is.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-04

The shelf took stories, then characters, and stopped — which left the third
thing a table actually hands across it, the world somebody spent a month
writing rules for, with nowhere to go but a JSON file in a group chat.

Three columns, and the interesting part is what is *not* here: nothing new on
`lore_entries`. Sharing a setting means copying its entries into the reader's
world as ordinary rows, which is only possible because the lorebook import had
already made an entry a thing with behaviour of its own — trigger words, order,
an off switch — rather than a paragraph in a text blob. A book whose lore had
still been one string would have needed a parallel table to be shared at all.

`forked_from` is credit and the reason a copy cannot be a pointer: an added
world that still referenced the author's rows would let a stranger switch off
somebody else's rules by tidying their own. Defaults are a world typed by hand —
not shared, never shared, borrowed from nothing — so every existing row means
exactly what it meant before this revision."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0014"
down_revision: Union[str, None] = "0013"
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

_FK = "fk_worlds_forked_from"


def _columns() -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns("worlds")}


def _indexes() -> set[str]:
    return {i["name"] for i in sa.inspect(op.get_bind()).get_indexes("worlds")}


def upgrade() -> None:
    have = _columns()
    for name in ("published", "published_at"):
        if name not in have:
            op.add_column("worlds", _ADDED[name]())
    if "forked_from" not in have:
        # Same shape as 0013: SQLite cannot ALTER a constraint into a table that
        # already exists, and batch mode can only move a constraint it can name.
        with op.batch_alter_table(
            "worlds",
            naming_convention={"fk": "fk_%(table_name)s_%(column_0_name)s"},
        ) as batch_op:
            batch_op.add_column(_ADDED["forked_from"]())
            batch_op.create_foreign_key(
                _FK, "worlds", ["forked_from"], ["id"], ondelete="SET NULL"
            )
    if "ix_worlds_forked_from" not in _indexes():
        op.create_index("ix_worlds_forked_from", "worlds", ["forked_from"])


def downgrade() -> None:
    have = _columns()
    if "ix_worlds_forked_from" in _indexes():
        op.drop_index("ix_worlds_forked_from", table_name="worlds")
    if have:
        with op.batch_alter_table(
            "worlds",
            naming_convention={"fk": "fk_%(table_name)s_%(column_0_name)s"},
        ) as batch_op:
            for name in reversed(list(_ADDED)):
                if name in have:
                    batch_op.drop_column(name)
