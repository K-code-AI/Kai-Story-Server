"""Bringing a whole folder in: one upload, one manifest, one decision.

The single-file importers answer a question about one file. Somebody leaving
another front-end is not holding one file — they are holding a zip of a
`characters/` folder and a `worlds/` folder, ninety things, several of which are
not cards. A folder does not fit a flow built to refuse one file at a time: if
the forty-first file is a duplicate, 409-ing the whole upload and making the
person find and delete it is not safety, it is chores.

So the archive flow trades one refusal for one *manifest*. Preview reads every
member and answers with a row per importable thing and a reason per thing it
passed over — a picture with no card in it, a book with no entries, a preset
Kai has no reader for — and confirm brings in everything that is not already in
the library, in one transaction, saying what arrived. `force` covers the
duplicates: a folder exported twice is one decision, not ninety.

Identity is deliberately the *same function* the single-file import computes
(hence the imports below rather than a copy): "you already have this" has to
mean one thing whether the card came through the door it came through, or a
person who imported a card last week and now uploads the folder it lived in
gets a duplicate library.

Nothing here writes a file to disk under a name from the archive: a member
becomes a row, and the portrait is stored under a digest the way a single card's
is. See `app/io_adapters/archive.py` for the byte-level guards.
"""

from __future__ import annotations

import base64
import binascii
import secrets
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.v1.cards import _find_duplicate as find_character
from app.api.v1.cards import _fingerprint as card_fingerprint
from app.api.v1.cards import _store_portrait
from app.api.v1.worlds import _find_duplicate as find_world
from app.api.v1.worlds import _fingerprint as book_fingerprint
from app.auth.deps import CurrentUser, Db
from app.core.errors import ApiError, conflict, not_found
from app.db.models import Character, LoreEntry, World
from app.io_adapters import archive, cards, lorebooks

router = APIRouter(prefix="/migration", tags=["migration"])

PENDING_TTL_SECONDS = 900
# Previews of folders hold parsed books and portrait bytes, so this is smaller
# than the single-file store on purpose: ten of them is a person's whole library
# sitting in memory.
MAX_PENDING = 8
# A confirm answer lists what arrived. A page does not need two thousand rows to
# say that, and the count is the part a person reads.
MAX_REPORTED = 60

MAX_UPLOAD_BYTES = archive.MAX_ARCHIVE_BYTES


class ArchiveImportIn(BaseModel):
    """A zip of cards and lorebooks, base64'd into JSON — same shape as a card."""

    file_b64: str = Field(min_length=1)
    filename: str | None = Field(default=None, max_length=250)


class ArchiveConfirmIn(BaseModel):
    token: str = Field(min_length=8, max_length=64)
    force: bool = Field(
        default=False,
        description="Bring in the ones that are already in the library as well",
    )


@dataclass
class _PendingArchive:
    owner_id: int
    filename: str | None
    items: list[archive.Item]
    skipped: list[dict]
    expires: float


@dataclass
class Tally:
    """What one confirm call did, counted as it goes."""

    characters: int = 0
    worlds: int = 0
    lore_entries: int = 0
    created: list[dict] = field(default_factory=list)


_pending: dict[str, _PendingArchive] = {}


@router.post("/import", status_code=201)
def import_archive(body: ArchiveImportIn, user: CurrentUser, db: Db) -> dict:
    """Read a folder and say what is in it. Creates nothing yet."""
    raw = _decode_b64(body.file_b64)
    try:
        members, skipped = archive.read_archive(raw)
        items, unimportable = archive.plan(members)
    except archive.ArchiveError as exc:
        raise ApiError(exc.code, exc.message, 400) from exc

    # Duplicates are a column here, not a refusal: the person is deciding about a
    # folder, and the count of what is already in the library is part of that.
    # `seen` is threaded through because a folder can repeat itself — the same
    # card in `characters/` and again in `backup/` is one card, and importing it
    # twice is how a migration leaves a library you have to clean by hand.
    seen: dict[str, set[str]] = {"character": set(), "world": set()}
    rows = [_manifest_row(db, user, item, seen) for item in items]
    skipped = skipped + unimportable
    _prune_pending()
    token = secrets.token_urlsafe(16)
    _pending[token] = _PendingArchive(
        owner_id=user.id,
        filename=body.filename,
        items=items,
        skipped=skipped,
        expires=time.monotonic() + PENDING_TTL_SECONDS,
    )
    counts = _counts(rows, skipped)
    return {
        "token": token,
        "expires_in": PENDING_TTL_SECONDS,
        "archive": body.filename,
        "counts": counts,
        "items": rows,
        "skipped": skipped[:MAX_REPORTED],
        "skipped_total": len(skipped),
    }


@router.post("/import/confirm", status_code=201)
def confirm_import(body: ArchiveConfirmIn, user: CurrentUser, db: Db, request: Request) -> dict:
    """Bring the folder in. Everything that is not already here, or nothing."""
    entry = _pending.get(body.token)
    if entry is None or entry.expires < time.monotonic():
        raise not_found("import_expired", "That preview expired. Send the file again.")
    if user.role != "admin" and entry.owner_id != user.id:
        raise ApiError("not_your_import", "This preview belongs to another player", 403)

    owner_id = entry.owner_id if user.role == "admin" else user.id
    tally = Tally()
    already = 0
    # Decided part by part, not item by item: a card that carries its book can
    # have a card you already own and a book you do not, and refusing the pair
    # loses the half you came for. A repeat *inside* the folder is skipped either
    # way — `force` means "the library already has it, bring it again", not "give
    # me two".
    seen: dict[str, set[str]] = {"character": set(), "world": set()}

    for item in entry.items:
        if item.card is not None:
            fp = card_fingerprint(item.card)
            if fp in seen["character"] or (
                find_character(db, user, fp) is not None and not body.force
            ):
                already += 1
            else:
                seen["character"].add(fp)
                _add_character(request, db, owner_id, item, entry.filename, tally)
        if item.lore is not None:
            fp = book_fingerprint(item.lore)
            if fp in seen["world"] or (
                find_world(db, user, fp) is not None and not body.force
            ):
                already += 1
            else:
                seen["world"].add(fp)
                carried = item.name if item.card is not None else None
                _add_world(db, owner_id, item, entry.filename, tally, owner_of=carried)

    if not tally.characters and not tally.worlds:
        # Every row was already in the library. This is a 409 and not a success,
        # because a page that says "imported 0" next to a green tick has taught
        # the person that the button does nothing.
        raise conflict(
            "nothing_imported",
            "Everything in this folder is already in your library."
            + ("" if already else " Nothing in it was something Kai could bring in."),
        )

    db.commit()
    _pending.pop(body.token, None)
    return {
        "characters": tally.characters,
        "worlds": tally.worlds,
        "lore_entries": tally.lore_entries,
        "already_there": already,
        "passed_over": len(entry.skipped),
        "created": tally.created[:MAX_REPORTED],
        "created_total": len(tally.created),
        "message": _summary(tally, already, len(entry.skipped)),
    }


# ------------------------------------------------------------------ creating


def _add_character(
    request: Request,
    db,
    owner_id: int,
    item: archive.Item,
    archive_name: str | None,
    tally: Tally,
) -> None:
    doc = item.card
    assert doc is not None  # set by classify
    fields = cards.character_fields(doc)
    portrait = _store_portrait(request, item.image, fields["name"])
    character = Character(
        owner_id=owner_id,
        **fields,
        portrait_ref=portrait,
        source_meta={
            **cards.source_meta_for(doc, portrait=portrait),
            "fingerprint": card_fingerprint(doc),
            "filename": item.path,
            "archive": archive_name,
        },
    )
    db.add(character)
    db.flush()
    tally.characters += 1
    tally.created.append({"name": character.name, "kind": "character", "id": character.id})


def _add_world(
    db,
    owner_id: int,
    item: archive.Item,
    archive_name: str | None,
    tally: Tally,
    owner_of: str | None = None,
) -> None:
    """A lorebook, as a world of its own.

    Its own row and not a field on the character, because it is a lorebook: it
    can be attached to any story, shared on the shelf, and edited entry by entry.
    When a card carried it, `owner_of` says which, and that goes in provenance.
    """
    book = item.lore
    assert book is not None
    world = _new_world(db, owner_id, book, archive_name, item.path, owner_of=owner_of)
    added = _add_entries(db, world, book)
    tally.worlds += 1
    tally.lore_entries += added
    row = {"name": world.name, "kind": "world", "id": world.id, "entries": added}
    if owner_of:
        # So the answer to "where did this world come from" is on the row and not
        # in a folder somebody deleted after the import.
        row["carried_by"] = owner_of
    tally.created.append(row)


def _new_world(
    db,
    owner_id: int,
    book: lorebooks.Book,
    archive_name: str | None,
    path: str,
    owner_of: str | None = None,
) -> World:
    world = World(
        owner_id=owner_id,
        source_meta={},
        **lorebooks.world_fields(book),
    )
    db.add(world)
    db.flush()
    meta = dict(world.source_meta or {})
    meta.update(
        {
            "fingerprint": book_fingerprint(book),
            "origin": book.origin,
            "filename": path,
            "archive": archive_name,
            "unacted": list(book.unacted),
            # Which card carried this book, when one did. Provenance inside the
            # archive, so "where did this world come from" has an answer a month
            # later when the folder is long gone.
            **({"carried_by": owner_of} if owner_of else {}),
        }
    )
    world.source_meta = meta
    return world


def _add_entries(db, world: World, book: lorebooks.Book) -> int:
    """The book, as rows. Exact repeats inside one book are one entry."""
    existing: set[tuple[str, str]] = set()
    added = 0
    for draft in book.entries:
        key = (draft.title, draft.content)
        if key in existing:
            continue
        existing.add(key)
        db.add(LoreEntry(world_id=world.id, **lorebooks.lore_fields(draft)))
        added += 1
    return added


# ------------------------------------------------------------------- answers


def _manifest_row(db, user, item: archive.Item, seen: dict[str, set[str]]) -> dict:
    """One row per importable thing, with the verdict a person reads.

    The verdict is per *part*: a card that carries its lorebook can be a card you
    already own and a book you have never seen, and that is not one decision.
    """
    row = item.counts()
    duplicates = []
    for part, doc, finder, fingerprint in _parts(item):
        fp = fingerprint(doc)
        if fp in seen[part]:
            duplicates.append({"kind": part, "name": row["name"], "where": "this folder"})
        else:
            found = finder(db, user, fp)
            if found is not None:
                duplicates.append(
                    {"kind": part, "id": found.id, "name": found.name, "where": "your library"}
                )
        seen[part].add(fp)
    row["duplicates"] = duplicates
    parts = 1 if item.card is None or item.lore is None else 2
    row["already_here"] = len(duplicates) == parts
    return row


def _parts(item: archive.Item):
    """(what it is, the document, how to look it up) for each half of an item."""
    if item.card is not None:
        yield "character", item.card, find_character, card_fingerprint
    if item.lore is not None:
        yield "world", item.lore, find_world, book_fingerprint


def _counts(rows: list[dict], skipped: list[dict]) -> dict:
    """What will arrive, counted over the parts that are not already here."""
    characters = worlds = lore_entries = 0
    for row in rows:
        duplicates = {d["kind"] for d in row["duplicates"]}
        if "character" in row["kind"] and "character" not in duplicates:
            characters += 1
        if "world" in row["kind"] and "world" not in duplicates:
            worlds += 1
            lore_entries += row.get("entries", 0)
    return {
        "characters": characters,
        "worlds": worlds,
        "lore_entries": lore_entries,
        "already_here": sum(1 for row in rows if row["already_here"]),
        "passed_over": len(skipped),
    }


def _summary(tally: Tally, already: int, passed_over: int) -> str:
    """What arrived, in the order a person cares about it."""
    parts = []
    if tally.characters:
        parts.append(f"{tally.characters} characters")
    if tally.worlds:
        parts.append(f"{tally.worlds} worlds ({tally.lore_entries} lore entries)")
    line = "Brought in " + " and ".join(parts) if parts else "Brought in nothing"
    if already:
        # "already here", not "already in your library": a repeat inside the
        # folder being uploaded was counted too, and saying library would be a
        # sentence about a place those copies never were.
        line += f"; left {already} you already had alone"
    if passed_over:
        line += f"; {passed_over} files were not cards or books"
    return line + "."


def _decode_b64(text: str) -> bytes:
    # Check the encoded length before decoding: turning a 400 MB string into
    # bytes to find out it is too big spends the memory we are protecting.
    if len(text) > MAX_UPLOAD_BYTES * 4 // 3 + 8:
        raise ApiError(
            "file_too_large", f"Archive is larger than {MAX_UPLOAD_BYTES} bytes", 413
        )
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApiError("invalid_base64", "file_b64 is not valid base64", 400) from exc


def _prune_pending() -> None:
    now = time.monotonic()
    for token in [t for t, e in _pending.items() if e.expires < now]:
        _pending.pop(token, None)
    while len(_pending) >= MAX_PENDING:
        oldest = min(_pending, key=lambda t: _pending[t].expires)
        _pending.pop(oldest, None)
