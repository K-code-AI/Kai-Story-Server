"""AI layer: providers, model profiles, task routing, presets.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ai_providers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("base_url", sa.String(length=256), nullable=True),
        sa.Column("secret_name", sa.String(length=64), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        op.f("ix_ai_providers_name"), "ai_providers", ["name"], unique=True
    )

    op.create_table(
        "model_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("provider_id", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.String(length=191), nullable=False),
        sa.Column("family", sa.String(length=64), nullable=True),
        sa.Column("caps", sa.JSON(), nullable=True),
        sa.Column("params", sa.JSON(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("last_probe", sa.JSON(), nullable=True),
        sa.Column("probed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["provider_id"], ["ai_providers.id"], ondelete="CASCADE"),
    )
    op.create_index(op.f("ix_model_profiles_provider_id"), "model_profiles", ["provider_id"])

    op.create_table(
        "task_assignments",
        sa.Column("task", sa.String(length=32), primary_key=True),
        sa.Column("profile_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["profile_id"], ["model_profiles.id"], ondelete="CASCADE"),
    )
    op.create_index(op.f("ix_task_assignments_profile_id"), "task_assignments", ["profile_id"])

    op.create_table(
        "presets",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=64), unique=True, nullable=False),
        sa.Column("task", sa.String(length=32), nullable=True),
        sa.Column("params", sa.JSON(), nullable=True),
        sa.Column("is_system", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("presets")
    op.drop_index(op.f("ix_task_assignments_profile_id"), table_name="task_assignments")
    op.drop_table("task_assignments")
    op.drop_index(op.f("ix_model_profiles_provider_id"), table_name="model_profiles")
    op.drop_table("model_profiles")
    op.drop_index(op.f("ix_ai_providers_name"), table_name="ai_providers")
    op.drop_table("ai_providers")
