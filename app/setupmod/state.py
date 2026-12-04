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


def wizard_status(db: Session, storage_roots_ok: bool, images: dict | None = None) -> dict:
    """The wizard as it stands right now.

    `images` arrives from the caller because the honest answer — is a picture
    engine answering? — lives outside the database, and a step that reports a
    stored guess would tell someone their pictures are ready when the engine is
    switched off. Absent means not looked, which is its own answer.
    """
    admin_ok = has_admin(db)
    complete = is_complete(db)
    images_step = {"done": False, "required": False, "looked": False}
    if images is not None:
        images_step = {
            "done": bool(images.get("done")),
            "required": False,
            "looked": True,
            "outcome": images.get("outcome"),
            "skipped": bool(images.get("skipped")),
            "connected": bool(images.get("connected")),
            "repairable": bool(images.get("repairable")),
        }
    return {
        "setup_complete": complete,
        "steps": {
            "storage": {"done": storage_roots_ok, "required": True},
            "admin": {"done": admin_ok, "required": True},
            "ai": {"done": False, "required": False, "milestone": "M1"},
            "images": images_step,
            "play": {"done": complete, "required": True},
        },
    }
