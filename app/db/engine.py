"""SQLite engine + session factory (sync SQLAlchemy; single-server workload)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

log = logging.getLogger("kai.db")

# sqlite-vec is an optional accelerator, not a dependency of the schema:
# "unknown" until the first connection tries to load it, then ready|unavailable.
_VEC_STATE = "unknown"


def vec_state() -> str:
    return _VEC_STATE


def _load_vec(dbapi_conn) -> bool:  # noqa: ANN001
    global _VEC_STATE
    if _VEC_STATE == "unavailable":
        return False
    try:
        dbapi_conn.enable_load_extension(True)
        import sqlite_vec

        sqlite_vec.load(dbapi_conn)
        dbapi_conn.enable_load_extension(False)
    except Exception as exc:  # blocked extension loading, missing wheel, odd build
        _VEC_STATE = "unavailable"
        log.warning("sqlite-vec unavailable, memory retrieval will scan in python: %s", exc)
        return False
    _VEC_STATE = "ready"
    return True


def make_engine(db_path: Path) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=10000")
        cur.close()
        # Extensions are per-connection, so every pooled handle gets one try.
        _load_vec(dbapi_conn)

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
