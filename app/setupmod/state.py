"""Setup wizard state machine (BUILD_PLAN §2c, steps 1–3 in M0).

State is derived, never duplicated:
  storage_ok   — user explicitly chose all roots (storage.json chosen flags)
  admin_ok     — at least one enabled admin user exists
  complete     — explicit flag, settable once storage_ok and admin_ok

Steps 4–7 (AI / ComfyUI / memory / play) will extend this same shape in
M1/M4/M5 without changing what exists.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Setting, User

SETUP_COMPLETE_KEY = "setup_complete"


def is_complete(db: Session) -> bool:
    row = db.get(Setting, SETUP_COMPLETE_KEY)
    return bool(row and row.value is True)


def set_complete(db: Session, value: bool) -> None:
    row = db.get(Setting, SETUP_COMPLETE_KEY)
    if row is None:
        db.add(Setting(key=SETUP_COMPLETE_KEY, value=value))
    else:
        row.value = value
    db.commit()


def has_admin(db: Session) -> bool:
    stmt = select(User.id).where(User.role == "admin", User.disabled.is_(False)).limit(1)
    return db.execute(stmt).first() is not None


def wizard_status(db: Session, storage_roots_ok: bool) -> dict:
    admin_ok = has_admin(db)
    complete = is_complete(db)
    return {
        "setup_complete": complete,
        "steps": {
            "storage": {"done": storage_roots_ok, "required": True},
            "admin": {"done": admin_ok, "required": True},
            "ai": {"done": False, "required": False, "milestone": "M1"},
            "images": {"done": False, "required": False, "milestone": "M4"},
            "play": {"done": complete, "required": True},
        },
    }
