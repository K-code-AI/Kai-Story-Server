"""Character library API — reusable characters across stories.

`stats` stays free-form here; the rules validator (M2b) interprets it.
`source_meta` round-trips card extensions so PNG import/export (M2d) is
lossless even for fields we don't model.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.auth.deps import CurrentUser, Db
from app.core.errors import forbidden, not_found
from app.db.models import Character

router = APIRouter(prefix="/characters", tags=["characters"])

_FIELDS = (
    "name", "summary", "personality", "appearance", "greeting",
    "example_dialogs", "stats", "tags",
)


class CharacterIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    summary: str | None = Field(default=None, max_length=20000)
    personality: str | None = Field(default=None, max_length=20000)
    appearance: str | None = Field(default=None, max_length=20000)
    greeting: str | None = Field(default=None, max_length=4000)
    example_dialogs: str | None = Field(default=None, max_length=20000)
    stats: dict = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=20)


def _get_visible_character(db, user, character_id: int) -> Character:
    character = db.get(Character, character_id)
    if character is None:
        raise not_found("character_not_found", "No such character")
    if user.role != "admin" and character.owner_id != user.id:
        raise forbidden("not_your_character", "This character belongs to another player")
    return character


def _character_out(c: Character) -> dict:
    return {
        "id": c.id,
        "name": c.name,
        "summary": c.summary,
        "personality": c.personality,
        "appearance": c.appearance,
        "greeting": c.greeting,
        "example_dialogs": c.example_dialogs,
        "stats": c.stats or {},
        "portrait_ref": c.portrait_ref,
        "tags": c.tags or [],
        "source": c.source,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


@router.get("")
def list_characters(user: CurrentUser, db: Db) -> dict:
    q = select(Character).order_by(Character.updated_at.desc())
    if user.role != "admin":
        q = q.where(Character.owner_id == user.id)
    return {"characters": [_character_out(c) for c in db.scalars(q).all()]}


@router.post("", status_code=201)
def create_character(body: CharacterIn, user: CurrentUser, db: Db) -> dict:
    character = Character(owner_id=user.id, **body.model_dump())
    db.add(character)
    db.commit()
    return _character_out(character)


@router.get("/{character_id}")
def get_character(character_id: int, user: CurrentUser, db: Db) -> dict:
    return _character_out(_get_visible_character(db, user, character_id))


@router.put("/{character_id}")
def update_character(
    character_id: int, body: CharacterIn, user: CurrentUser, db: Db
) -> dict:
    character = _get_visible_character(db, user, character_id)
    for field in _FIELDS:
        setattr(character, field, getattr(body, field))
    db.commit()
    return _character_out(character)


@router.delete("/{character_id}")
def delete_character(character_id: int, user: CurrentUser, db: Db) -> dict:
    character = _get_visible_character(db, user, character_id)
    db.delete(character)
    db.commit()
    return {"ok": True}
