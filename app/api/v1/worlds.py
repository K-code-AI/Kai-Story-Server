"""Worlds API — reusable settings with GM rules and lore entries.

Visibility mirrors stories: owners manage their own worlds, admins see all.
Lore travels with the world (cascaded) and is budgeted into context by the
engine (pinned entries first), never dumped whole.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.auth.deps import CurrentUser, Db
from app.core.errors import forbidden, not_found
from app.db.models import LoreEntry, World

router = APIRouter(prefix="/worlds", tags=["worlds"])


class WorldIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=20000)
    rules: str | None = Field(default=None, max_length=20000)
    tech_level: str | None = Field(default=None, max_length=120)
    magic_level: str | None = Field(default=None, max_length=120)
    tags: list[str] = Field(default_factory=list, max_length=20)


class LoreIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(default="", max_length=20000)
    tags: list[str] = Field(default_factory=list, max_length=20)
    pinned: bool = False


def _get_visible_world(db, user, world_id: int) -> World:
    world = db.get(World, world_id)
    if world is None:
        raise not_found("world_not_found", "No such world")
    if user.role != "admin" and world.owner_id != user.id:
        raise forbidden("not_your_world", "This world belongs to another player")
    return world


def _lore_out(e: LoreEntry) -> dict:
    return {
        "id": e.id,
        "title": e.title,
        "content": e.content,
        "tags": e.tags or [],
        "pinned": bool(e.pinned),
    }


def _world_out(w: World, lore: list[LoreEntry] | None = None) -> dict:
    return {
        "id": w.id,
        "name": w.name,
        "description": w.description,
        "rules": w.rules,
        "tech_level": w.tech_level,
        "magic_level": w.magic_level,
        "tags": w.tags or [],
        "created_at": w.created_at.isoformat(),
        "updated_at": w.updated_at.isoformat(),
        "lore": [_lore_out(e) for e in (lore if lore is not None else w.lore)],
    }


@router.get("")
def list_worlds(user: CurrentUser, db: Db) -> dict:
    q = select(World).order_by(World.updated_at.desc())
    if user.role != "admin":
        q = q.where(World.owner_id == user.id)
    rows = db.scalars(q).all()
    # counts without loading lore bodies
    return {
        "worlds": [
            {**_world_out(w, lore=[]), "lore_count": len(w.lore)} for w in rows
        ]
    }


@router.post("", status_code=201)
def create_world(body: WorldIn, user: CurrentUser, db: Db) -> dict:
    world = World(
        owner_id=user.id,
        name=body.name,
        description=body.description,
        rules=body.rules,
        tech_level=body.tech_level,
        magic_level=body.magic_level,
        tags=body.tags,
    )
    db.add(world)
    db.commit()
    return _world_out(world)


@router.get("/{world_id}")
def get_world(world_id: int, user: CurrentUser, db: Db) -> dict:
    return _world_out(_get_visible_world(db, user, world_id))


@router.put("/{world_id}")
def update_world(world_id: int, body: WorldIn, user: CurrentUser, db: Db) -> dict:
    world = _get_visible_world(db, user, world_id)
    for field in ("name", "description", "rules", "tech_level", "magic_level", "tags"):
        setattr(world, field, getattr(body, field))
    db.commit()
    return _world_out(world)


@router.delete("/{world_id}")
def delete_world(world_id: int, user: CurrentUser, db: Db) -> dict:
    world = _get_visible_world(db, user, world_id)
    db.delete(world)
    db.commit()
    return {"ok": True}


# -- lore entries -------------------------------------------------------


@router.post("/{world_id}/lore", status_code=201)
def add_lore(world_id: int, body: LoreIn, user: CurrentUser, db: Db) -> dict:
    world = _get_visible_world(db, user, world_id)
    entry = LoreEntry(
        world_id=world.id,
        title=body.title,
        content=body.content,
        tags=body.tags,
        pinned=body.pinned,
    )
    db.add(entry)
    db.commit()
    return _lore_out(entry)


@router.put("/{world_id}/lore/{entry_id}")
def update_lore(
    world_id: int, entry_id: int, body: LoreIn, user: CurrentUser, db: Db
) -> dict:
    world = _get_visible_world(db, user, world_id)
    entry = db.get(LoreEntry, entry_id)
    if entry is None or entry.world_id != world.id:
        raise not_found("lore_not_found", "No such lore entry")
    entry.title = body.title
    entry.content = body.content
    entry.tags = body.tags
    entry.pinned = body.pinned
    db.commit()
    return _lore_out(entry)


@router.delete("/{world_id}/lore/{entry_id}")
def delete_lore(world_id: int, entry_id: int, user: CurrentUser, db: Db) -> dict:
    world = _get_visible_world(db, user, world_id)
    entry = db.get(LoreEntry, entry_id)
    if entry is None or entry.world_id != world.id:
        raise not_found("lore_not_found", "No such lore entry")
    db.delete(entry)
    db.commit()
    return {"ok": True}
