"""The model library: one row per distinct model content, one per place it lives.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-03

The catalogue keys on a checksum rather than a filename on purpose: the same
weights reached twice (a wizard download and a folder someone dropped in) have
different names and identical bytes, and an admin counting disk space needs the
truth about content, not about paths. Locations are `<root>:<relative>` refs
because a model root is expected to move to a second drive, and a table of
absolute paths is exactly the thing nobody can rewrite safely.

Guarded like every migration here: SQLite does not roll DDL back, so a run that
died halfway has to be finishable rather than require someone to drop tables.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0009"
down_revision: Union[str, None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _tables() -> set[str]:
    return set(sa.inspect(op.get_bind()).get_table_names())


def upgrade() -> None:
    if "model_assets" not in _tables():
        op.create_table(
            "model_assets",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("checksum", sa.String(64), nullable=False),
            sa.Column("format", sa.String(32), nullable=False, server_default="unknown"),
            sa.Column("engines", sa.JSON(), nullable=True),
            sa.Column("display_name", sa.String(200), nullable=True),
            sa.Column("family", sa.String(64), nullable=True),
            sa.Column("quant", sa.String(32), nullable=True),
            sa.Column("size_bytes", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("inspected", sa.Boolean(), nullable=False, server_default="0"),
            sa.Column("notes", sa.JSON(), nullable=True),
            sa.Column("meta", sa.JSON(), nullable=True),
            sa.Column("decensor", sa.JSON(), nullable=True),
            sa.Column("publisher", sa.String(120), nullable=True),
            sa.Column("safety_filter", sa.Boolean(), nullable=False, server_default="0"),
            sa.Column("guarded_base", sa.Boolean(), nullable=False, server_default="0"),
            sa.Column("refusal_risk_note", sa.Text(), nullable=True),
            sa.Column("tier", sa.String(32), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint("checksum", name="uq_model_asset_checksum"),
        )
        op.create_index("ix_model_assets_checksum", "model_assets", ["checksum"])
        op.create_index("ix_model_assets_format", "model_assets", ["format"])
        op.create_index("ix_model_assets_guarded", "model_assets", ["guarded_base"])
        op.create_index("ix_model_assets_tier", "model_assets", ["tier"])

    if "model_files" not in _tables():
        op.create_table(
            "model_files",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "asset_id",
                sa.Integer(),
                sa.ForeignKey("model_assets.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("ref", sa.String(500), nullable=False),
            sa.Column("root", sa.String(32), nullable=False),
            sa.Column("origin", sa.String(16), nullable=False, server_default="scan"),
            sa.Column("source_repo", sa.String(200), nullable=True),
            sa.Column("source_revision", sa.String(120), nullable=True),
            sa.Column("source_file", sa.String(200), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint("ref", name="uq_model_file_ref"),
        )
        op.create_index("ix_model_files_asset_id", "model_files", ["asset_id"])
        op.create_index("ix_model_files_root", "model_files", ["root"])


def downgrade() -> None:
    tables = _tables()
    if "model_files" in tables:
        op.drop_table("model_files")
    if "model_assets" in tables:
        op.drop_table("model_assets")
