"""A story stays private until its author puts it on the shelf.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-04

Discovery is the loop the whole client is shaped around — browse a grid of
covered tiles, start one, see what somebody else made — and it is also the one
place where this server holds one person's private writing next to another's.
So the flag is a column with a default of *off*, and the migration that adds it
cannot accidentally share a single existing story the way a default of `1`
would: a household where one account is a partner and one is a stranger upgrades
with every story still private, and the owner of each decides, per story, that
the title and the premise are theirs to show.

`forked_from` records descent, not access. A fork is a story of the reader's own
that happens to have started from somebody's card; the pointer is there to be
credited, and it is `SET NULL` on delete because the credit should survive the
original being thrown away — you still know whose tale you branched from.

`published_at` is stamped on every publish rather than only the first, because
the browse grid sorts by it and putting a story back out after a week of edits
is a fresh appearance, not a correction. It survives an unpublish: "shared on
the 2nd, taken down on the 3rd" is a thing the author is allowed to know about
their own work.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0011"
down_revision: Union[str, None] = "0010"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    have = _columns("stories")
    if "published" not in have:
        op.add_column(
            "stories",
            sa.Column("published", sa.Boolean(), nullable=False, server_default="0"),
        )
    if "published_at" not in have:
        op.add_column(
            "stories",
            sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        )
    if "forked_from" not in have:
        op.add_column(
            "stories",
            sa.Column("forked_from", sa.Integer(), nullable=True),
        )
        op.create_index(
            "ix_stories_forked_from", "stories", ["forked_from"], unique=False
        )


def downgrade() -> None:
    have = _columns("stories")
    if "ix_stories_forked_from" in {
        i["name"] for i in sa.inspect(op.get_bind()).get_indexes("stories")
    }:
        op.drop_index("ix_stories_forked_from", table_name="stories")
    with op.batch_alter_table("stories") as batch_op:
        if "forked_from" in have:
            batch_op.drop_column("forked_from")
        for name in ("published_at", "published"):
            if name in have:
                batch_op.drop_column(name)
