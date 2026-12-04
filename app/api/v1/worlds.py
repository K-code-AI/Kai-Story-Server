"""Worlds API — reusable settings with GM rules and lore entries.

Visibility mirrors stories: owners manage their own worlds, admins see all.
Lore travels with the world (cascaded) and is budgeted into context by the
engine (pinned and standing entries first, then a keyed entry whose word is in
the scene), never dumped whole.

An imported lorebook goes through the same two calls as a character card:
`POST /worlds/import` reads the file and says what it holds — including which
knobs Kai will not act on — and `POST /worlds/import/confirm` is the moment a
person agrees. A 300-entry book is somebody else's writing, and the alternative
is a world full of rules the player never read.

A world can also go the other way, out to the rest of the house: `/publish` puts
the setting on the shelf and `/unpublish` takes it down. That is the character
rule, not the story rule — a setting has no transcript to keep, and its rules and
lore are the thing you would want from another player — so the whole thing
travels, entries and their trigger words included, and only the provenance of the
author's file stays home. See `app/story/discovery.py`.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.v1.cards import _decode_b64
from app.auth.deps import CurrentUser, Db
from app.core.errors import ApiError, conflict, forbidden, not_found
from app.db.models import LoreEntry, World
from app.io_adapters import lorebooks
from app.story import discovery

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
    # The words that put this entry in front of Kai. Empty means background:
    # it travels whenever there is room, which is what an entry meant before
    # keys existed, and every hand-written entry still reads that way.
    keys: list[str] = Field(default_factory=list, max_length=40)
    constant: bool = False
    enabled: bool = True
    sort_order: int = Field(default=100, ge=-1000, le=10_000)


def _get_visible_world(db, user, world_id: int) -> World:
    world = db.get(World, world_id)
    if world is None:
        raise not_found("world_not_found", "No such world")
    if user.role != "admin" and world.owner_id != user.id:
        raise forbidden("not_your_world", "This world belongs to another player")
    return world


def _lore_out(e: LoreEntry) -> dict:
    meta = e.source_meta if isinstance(e.source_meta, dict) else {}
    return {
        "id": e.id,
        "title": e.title,
        "content": e.content,
        "tags": e.tags or [],
        "pinned": bool(e.pinned),
        "keys": e.keys or [],
        "constant": bool(e.constant),
        "enabled": e.enabled is not False,
        "sort_order": e.sort_order if e.sort_order is not None else 100,
        # Kept as the file wrote them, and shown as they were: Kai places every
        # entry in the setting block whatever the number says.
        "position": e.position,
        "depth": e.depth,
        # Names, not values: a page should be able to say "this came from a
        # field Kai does not act on" without shipping the field.
        "unmodelled": sorted(str(key) for key in meta),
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
        # Out on the shelf right now. A library where you cannot see what
        # strangers can read is a privacy problem you learn about afterwards.
        "published": bool(w.published),
        "published_at": w.published_at.isoformat() if w.published_at else None,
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
    world = _get_visible_world(db, user, world_id)
    # `origin` on the detail page only, never per list row: the shelf is what a
    # cast list is for, and whose book a setting came from is a thing you read
    # once you are standing in front of it.
    return {**_world_out(world), "origin": discovery.world_credit(db, world)}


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


@router.post("/{world_id}/publish")
def publish_world(world_id: int, user: CurrentUser, db: Db) -> dict:
    """Put a setting on the shelf for everybody in the house.

    The answer quotes `WORLD_SHARED_WORDS` rather than the page paraphrasing it,
    so the sentence under the button and the thing the server did cannot drift
    apart — and with a world there is genuinely a lot to say: the rules, every
    lore entry, and the trigger words that decide when each one is spoken.
    """
    world = discovery.publish_world(db, _get_visible_world(db, user, world_id))
    db.commit()
    db.refresh(world)
    return {**_world_out(world, lore=[]), "message": discovery.WORLD_SHARED_WORDS}


@router.delete("/{world_id}/publish")
def unpublish_world(world_id: int, user: CurrentUser, db: Db) -> dict:
    """Take it down. Copies other players already made are not recalled — see
    `discovery.add_shared_world` for why a borrowed setting is theirs now."""
    world = discovery.unpublish_world(db, _get_visible_world(db, user, world_id))
    db.commit()
    db.refresh(world)
    return {
        **_world_out(world, lore=[]),
        "message": "Taken down. Only you can find it now.",
    }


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
        keys=body.keys,
        constant=body.constant,
        enabled=body.enabled,
        sort_order=body.sort_order,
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
    entry.keys = body.keys
    entry.constant = body.constant
    entry.enabled = body.enabled
    entry.sort_order = body.sort_order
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


# -- importing a lorebook -------------------------------------------------


class LoreImportIn(BaseModel):
    """A World Info file or a card that carries one, base64'd into JSON.

    Base64 rather than multipart for the same reason as a card file: multipart
    would cost another dependency in a server people run on a laptop.
    """

    file_b64: str = Field(min_length=1)
    filename: str | None = Field(default=None, max_length=250)


class LoreConfirmIn(BaseModel):
    token: str = Field(min_length=8, max_length=64)
    world_id: int | None = Field(
        default=None, description="Add the entries to a world you already have"
    )
    force: bool = Field(default=False, description="Import even if this book is already here")


PENDING_TTL_SECONDS = 900
MAX_PENDING = 16
SAMPLE_ENTRIES = 5


@dataclass
class _PendingBook:
    owner_id: int
    book: lorebooks.Book
    fingerprint: str
    filename: str | None
    expires: float


_pending: dict[str, _PendingBook] = {}


@router.post("/import", status_code=201)
def import_lorebook(body: LoreImportIn, user: CurrentUser, db: Db) -> dict:
    """Read a lorebook and say what is in it. Creates nothing yet."""
    raw = _decode_b64(body.file_b64)
    try:
        book = lorebooks.parse_lorebook(raw)
    except lorebooks.LorebookError as exc:
        # A file that is not a lorebook is an ordinary 400 with a reason, not a
        # stack trace: people send us saves, presets and images.
        raise ApiError(exc.code, exc.message, 400) from exc
    fingerprint = _fingerprint(book)
    duplicate = _find_duplicate(db, user, fingerprint)
    _prune_pending()
    token = secrets.token_urlsafe(16)
    _pending[token] = _PendingBook(
        owner_id=user.id,
        book=book,
        fingerprint=fingerprint,
        filename=body.filename,
        expires=time.monotonic() + PENDING_TTL_SECONDS,
    )
    return {
        "token": token,
        "expires_in": PENDING_TTL_SECONDS,
        "is_duplicate": duplicate is not None,
        "duplicate_of": {"id": duplicate.id, "name": duplicate.name} if duplicate else None,
        "preview": _preview(book),
    }


@router.post("/import/confirm", status_code=201)
def confirm_import(body: LoreConfirmIn, user: CurrentUser, db: Db) -> dict:
    """Turn a previewed lorebook into lore entries."""
    # Look before taking. Popping first would let anybody who guesses a token
    # destroy another player's preview, which is a way to lose work without
    # ever being able to use it.
    entry = _pending.get(body.token)
    if entry is None or entry.expires < time.monotonic():
        raise not_found("import_expired", "That preview expired. Send the file again.")
    if user.role != "admin" and entry.owner_id != user.id:
        raise ApiError("not_your_import", "This preview belongs to another player", 403)

    if body.world_id is None:
        duplicate = _find_duplicate(db, user, entry.fingerprint)
        if duplicate is not None and not body.force:
            # Keep the preview: "import it anyway" arrives with this same token,
            # and nobody should have to re-upload a file in order to say yes.
            raise conflict(
                "duplicate_world",
                f"'{duplicate.name}' from this exact book is already in your worlds",
            )
    _pending.pop(body.token, None)

    if body.world_id is None:
        # An admin confirming on somebody's behalf leaves the book with the
        # person who uploaded it, the same way a card does.
        world = World(
            owner_id=entry.owner_id if user.role == "admin" else user.id,
            source_meta={},
            **lorebooks.world_fields(entry.book),
        )
        db.add(world)
        db.flush()
    else:
        # Appending into a world the player already owns is the common case
        # after fixing a book, and it asks nothing of the duplicate rule: their
        # own world, their own decision, entry by entry below.
        world = _get_visible_world(db, user, body.world_id)

    existing = {(e.title, e.content) for e in world.lore}
    added = 0
    skipped = 0
    for draft in entry.book.entries:
        if (draft.title, draft.content) in existing:
            skipped += 1
            continue
        existing.add((draft.title, draft.content))
        db.add(LoreEntry(world_id=world.id, **lorebooks.lore_fields(draft)))
        added += 1

    meta = dict(world.source_meta or {})
    meta.update(
        {
            "fingerprint": entry.fingerprint,
            "origin": entry.book.origin,
            "filename": entry.filename,
            "unacted": list(entry.book.unacted),
        }
    )
    world.source_meta = meta
    db.commit()
    # The entries went in as their own rows, so the world on this session still
    # remembers the lore list it had before the import — which for a brand new
    # world is nothing at all. Read it back rather than answer with an empty book.
    db.refresh(world)

    out = _world_out(world)
    out["imported"] = {
        "entries": added,
        "already_there": skipped,
        "origin": entry.book.origin,
        "unacted": list(entry.book.unacted),
        "warnings": list(entry.book.warnings),
    }
    return out


def _preview(book: lorebooks.Book) -> dict:
    """What the file holds, including the parts Kai will not honour."""
    return {
        "origin": book.origin,
        "name": book.name,
        "description": book.description,
        "tags": book.tags,
        "entries": len(book.entries),
        "constants": book.constants,
        "keyed": book.keyed,
        "disabled": book.disabled,
        "scan_depth": book.scan_depth,
        "token_budget": book.token_budget,
        "sample": [
            {
                "title": e.title,
                "keys": e.keys,
                "constant": e.constant,
                "enabled": e.enabled,
                "characters": len(e.content),
            }
            for e in book.entries[:SAMPLE_ENTRIES]
        ],
        "unacted": list(book.unacted),
        "warnings": list(book.warnings),
    }


def _fingerprint(book: lorebooks.Book) -> str:
    """Identity of a book's content, for duplicate detection.

    Name plus every entry's title and text, in the book's own order. Two
    exports of one edited book differ, which is right: they are different books.
    """
    core = {
        "name": book.name.strip().lower(),
        "entries": [[e.title, e.content] for e in book.entries],
    }
    return hashlib.sha256(
        json.dumps(core, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def _find_duplicate(db, user, fingerprint: str) -> World | None:
    q = select(World)
    if user.role != "admin":
        q = q.where(World.owner_id == user.id)
    for candidate in db.scalars(q):
        meta = candidate.source_meta or {}
        if meta.get("fingerprint") == fingerprint:
            return candidate
    return None


def _prune_pending() -> None:
    now = time.monotonic()
    for token in [t for t, e in _pending.items() if e.expires < now]:
        _pending.pop(token, None)
    while len(_pending) >= MAX_PENDING:
        oldest = min(_pending, key=lambda t: _pending[t].expires)
        _pending.pop(oldest, None)
