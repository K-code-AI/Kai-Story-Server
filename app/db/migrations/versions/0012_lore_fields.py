"""A lore entry carries what brought it here.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-04

Kai's own lore entries were title, text and a pin. SillyTavern's are not: an
entry has the words that trigger it, a flag saying it is a standing rule of the
world rather than a thing that might come up, an on/off switch, an insertion
order, a scan depth, and about fifteen knobs whose behaviour lives inside ST's
own scan loop. Importing a real book into the old shape would have flattened all
of that into prose — a 300-entry book arriving as 300 always-candidates, every
one of them competing for the same 2,000 characters of context, the opposite of
what the author's trigger words meant.

So the columns are the behaviour, not the trivia: `keys` (what summons it),
`constant` (always in context), `enabled` (a disabled entry is kept and never
sent — the author's decision, not ours to delete), `sort_order` (the book's own
order; `order` is reserved in SQL), `position` and `depth` kept as the file
wrote them without interpretation, and `source_meta` for the knobs Kai can
record but not act on.

`worlds.source_meta` is the same argument one level up: provenance for the book
as a whole, so re-importing a file can point at the world it already made
instead of quietly creating a second copy of a setting.

Every default is the shape of a hand-written entry, because that is what every
existing row is: no keys, not constant, enabled, order 100. An upgrade changes
what an imported book can say and nothing at all about what a player typed by
hand last week.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0012"
down_revision: Union[str, None] = "0011"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_ADDED = {
    "keys": lambda: sa.Column("keys", sa.JSON(), nullable=True),
    "constant": lambda: sa.Column(
        "constant", sa.Boolean(), nullable=False, server_default="0"
    ),
    "enabled": lambda: sa.Column(
        "enabled", sa.Boolean(), nullable=False, server_default="1"
    ),
    "sort_order": lambda: sa.Column(
        "sort_order", sa.Integer(), nullable=False, server_default="100"
    ),
    "position": lambda: sa.Column("position", sa.String(16), nullable=True),
    "depth": lambda: sa.Column("depth", sa.Integer(), nullable=True),
    "source_meta": lambda: sa.Column("source_meta", sa.JSON(), nullable=True),
}


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    have = _columns("lore_entries")
    for name, build in _ADDED.items():
        if name not in have:
            op.add_column("lore_entries", build())
    if "source_meta" not in _columns("worlds"):
        op.add_column("worlds", sa.Column("source_meta", sa.JSON(), nullable=True))


def downgrade() -> None:
    have = _columns("lore_entries")
    with op.batch_alter_table("lore_entries") as batch_op:
        for name in reversed(list(_ADDED)):
            if name in have:
                batch_op.drop_column(name)
    if "source_meta" in _columns("worlds"):
        with op.batch_alter_table("worlds") as batch_op:
            batch_op.drop_column("source_meta")
