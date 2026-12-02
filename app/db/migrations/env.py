"""Alembic environment — engine supplied by the app at startup, or built
from KAI_HOME when invoked from the CLI."""

from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.db.models import Base

config = context.config


def _target_metadata():
    return Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=_target_metadata(),
        literal_binds=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = config.attributes.get("configure_engine")
    if engine is None:
        cfg_section = config.get_section(config.config_ini_section) or {}
        if not cfg_section.get("sqlalchemy.url"):
            from app.core.config import get_settings

            s = get_settings()
            cfg_section["sqlalchemy.url"] = f"sqlite:///{s.db_path}"
        connectable = engine_from_config(
            cfg_section, prefix="sqlalchemy.", poolclass=pool.NullPool
        )
    else:
        connectable = engine

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=_target_metadata(),
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
