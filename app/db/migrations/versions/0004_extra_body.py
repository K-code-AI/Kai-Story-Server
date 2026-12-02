"""model_profiles.extra_body — verbatim request-body fields.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("model_profiles") as batch_op:
        batch_op.add_column(sa.Column("extra_body", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("model_profiles") as batch_op:
        batch_op.drop_column("extra_body")
