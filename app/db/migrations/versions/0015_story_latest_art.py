"""The story row keeps its newest picture.

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-18

The play screen showed the scene's first render and nothing newer: a cover
or a portrait filed after it appeared on the shelf only, so the two pages
disagreed about which picture a story had, and the player read the older
one as stale. The job registry that knows the order of renders lives in
memory and forgets on every restart, so the answer belongs on the row:
`latest_art_ref` and `latest_art_slot`, stamped by attach() whenever a
finished picture is filed for a story.

Existing stories get their cover as the newest picture, which is the true
state of almost all of them — a cover is drawn once, late in a story's
first evening, and nothing else has been filed since.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0015"
down_revision: Union[str, None] = "0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    if "latest_art_ref" not in _columns("stories"):
        op.add_column("stories", sa.Column("latest_art_ref", sa.String(500), nullable=True))
        op.add_column("stories", sa.Column("latest_art_slot", sa.String(20), nullable=True))
        op.execute(
            "update stories set latest_art_ref = cover_image, latest_art_slot = 'cover' "
            "where cover_image is not null"
        )


def downgrade() -> None:
    if "latest_art_ref" in _columns("stories"):
        with op.batch_alter_table("stories") as batch_op:
            batch_op.drop_column("latest_art_slot")
            batch_op.drop_column("latest_art_ref")
