"""Character card import and export over HTTP.

Import is two calls on purpose: `POST /characters/import` reads the file and
returns what we found — including the fields Kai will not act on and whether
the same card is already in the library — and `POST /characters/import/confirm`
is the moment a person agrees to it. A card is someone else's file, and the
alternative is silently creating characters from whatever was uploaded.

The preview token lives in this process's memory, not the database. It is
valid for minutes and carries the bytes we already read; persisting it would
leave rows that outlive the file they point at, for a token whose whole job is
one page of one session. Losing it to a restart costs a re-upload.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.v1.characters import _character_out, _get_visible_character
from app.auth.deps import CurrentUser, Db
from app.core.errors import ApiError, conflict, not_found
from app.db.models import Character, World
from app.io_adapters import cards, png
from app.storage.roots import StorageError

router = APIRouter(prefix="/characters", tags=["cards"])

EXPORT_FORMATS = ("png-card-v3", "png-card-v2", "json")

PENDING_TTL_SECONDS = 900
MAX_PENDING = 32
MAX_UPLOAD_BYTES = png.MAX_FILE_BYTES


class CardImportIn(BaseModel):
    """A card file, base64'd into JSON.

    Base64 rather than multipart because multipart needs another dependency
    in a server we ask people to run on a laptop, and the cost is 33% more
    bytes on a request that goes to localhost.
    """

    file_b64: str = Field(min_length=1)
    filename: str | None = Field(default=None, max_length=250)


class CardConfirmIn(BaseModel):
    token: str = Field(min_length=8, max_length=64)
    force: bool = Field(default=False, description="Import even if the card is already in the library")
    kind: Literal["character", "scenario"] | None = Field(
        default=None,
        description="Override what the card was detected as; absent keeps the detection",
    )


@dataclass
class _Pending:
    owner_id: int
    doc: cards.CardDoc
    image: bytes | None
    fingerprint: str
    filename: str | None
    expires: float


_pending: dict[str, _Pending] = {}


# ------------------------------------------------------------------- import


@router.post("/import", status_code=201)
async def import_card(body: CardImportIn, user: CurrentUser, db: Db) -> dict:
    """Read a card file and say what is in it. Creates nothing yet."""
    raw = _decode_b64(body.file_b64)
    doc, image = _read_card(raw, body.filename)
    fingerprint = _fingerprint(doc)
    kind = cards.detect_kind(doc)
    if kind == cards.KIND_SCENARIO:
        duplicate = _find_duplicate_world(db, user, fingerprint)
    else:
        duplicate = _find_duplicate(db, user, fingerprint)
    _prune_pending()
    token = secrets.token_urlsafe(16)
    _pending[token] = _Pending(
        owner_id=user.id,
        doc=doc,
        image=image,
        fingerprint=fingerprint,
        filename=body.filename,
        expires=time.monotonic() + PENDING_TTL_SECONDS,
    )
    return {
        "token": token,
        "expires_in": PENDING_TTL_SECONDS,
        "is_duplicate": duplicate is not None,
        "duplicate_of": {"id": duplicate.id, "name": duplicate.name} if duplicate else None,
        "preview": doc.preview(),
    }


@router.post("/import/confirm", status_code=201)
def confirm_import(
    body: CardConfirmIn, user: CurrentUser, db: Db, request: Request
) -> dict:
    """Turn a previewed card into a library entry.

    Where it lands depends on what the card is: a character card becomes a
    cast character, a world/scenario card becomes a World. The preview said
    which; this is where that answer is kept.
    """
    # Peek, do not take. Popping here would mean a wrong guess at a token — and
    # tokens are guessable-nothing only if nobody tries — destroys a preview that
    # belonged to somebody else, and a duplicate refusal below would destroy the
    # very token "import it anyway" is about to come back with.
    entry = _pending.get(body.token)
    if entry is None or entry.expires < time.monotonic():
        raise not_found("import_expired", "That preview expired. Send the file again.")
    if user.role != "admin" and entry.owner_id != user.id:
        raise ApiError("not_your_import", "This preview belongs to another player", 403)

    # The player saw the detection and may have said otherwise; that answer
    # wins over the guess, because it is the only one made with full information.
    kind = body.kind or cards.detect_kind(entry.doc)
    owner = entry.owner_id if user.role == "admin" else user.id
    card_report = {
        "spec": entry.doc.spec,
        "unacted": entry.doc.unacted,
        "warnings": list(entry.doc.warnings),
    }

    if kind == cards.KIND_SCENARIO:
        duplicate = _find_duplicate_world(db, user, entry.fingerprint)
        if duplicate is not None and not body.force:
            raise conflict(
                "duplicate_world",
                f"'{duplicate.name}' from this exact card is already in the library",
            )
        _pending.pop(body.token, None)
        portrait = _store_portrait(request, entry.image, cards.world_fields(entry.doc)["name"])
        world = World(
            owner_id=owner,
            **cards.world_fields(entry.doc),
            source_meta={
                **cards.source_meta_for(entry.doc, portrait=portrait),
                "kind": kind,
                "fingerprint": entry.fingerprint,
                "filename": entry.filename,
            },
        )
        db.add(world)
        db.commit()
        return {
            "id": world.id,
            "name": world.name,
            "kind": kind,
            "card": {**card_report, "replaced_duplicate_id": duplicate.id if duplicate else None},
        }

    duplicate = _find_duplicate(db, user, entry.fingerprint)
    if duplicate is not None and not body.force:
        # The preview survives this answer on purpose: "import it anyway" is the
        # same token, and a person should not have to re-upload a file to say yes.
        raise conflict(
            "duplicate_character",
            f"'{duplicate.name}' from this exact card is already in the library",
        )
    _pending.pop(body.token, None)

    fields = cards.character_fields(entry.doc)
    portrait = _store_portrait(request, entry.image, fields["name"])
    character = Character(
        owner_id=owner,
        **fields,
        portrait_ref=portrait,
        source_meta={
            **cards.source_meta_for(entry.doc, portrait=portrait),
            "kind": kind,
            "fingerprint": entry.fingerprint,
            "filename": entry.filename,
        },
    )
    db.add(character)
    db.commit()
    out = _character_out(character)
    out["kind"] = kind
    out["card"] = {**card_report, "replaced_duplicate_id": duplicate.id if duplicate else None}
    return out


# ------------------------------------------------------------------- export


@router.get("/{character_id}/export")
def export_character(
    character_id: int,
    user: CurrentUser,
    db: Db,
    request: Request,
    format: str = "png-card-v3",
) -> Response:
    """Hand back a character as a card another application can open."""
    if format not in EXPORT_FORMATS:
        raise ApiError(
            "unsupported_format",
            f"Unknown export format '{format}'",
            400,
            {"supported": list(EXPORT_FORMATS)},
        )
    character = _get_visible_character(db, user, character_id)
    safe_name = _safe_filename(character.name)

    if format == "json":
        doc = cards.build_doc(character, cards.SPEC_V3)
        return Response(
            content=cards.encode_payload(doc),
            media_type="application/json",
            headers=_attachment(f"{safe_name}.json"),
        )

    spec = cards.SPEC_V3 if format == "png-card-v3" else cards.SPEC_V2
    doc = cards.build_doc(character, spec)
    return Response(
        content=cards.png_with_card(_portrait_bytes(request, character), doc, spec),
        media_type="image/png",
        headers=_attachment(f"{safe_name}.png"),
    )


# ------------------------------------------------------------------ helpers


def _decode_b64(text: str) -> bytes:
    # Check the encoded length first: decoding a 400 MB string to discover it
    # is too large would use the memory we are trying to protect.
    if len(text) > MAX_UPLOAD_BYTES * 4 // 3 + 8:
        raise ApiError("file_too_large", f"File is larger than {MAX_UPLOAD_BYTES} bytes", 413)
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApiError("invalid_base64", "file_b64 is not valid base64", 400) from exc


def _read_card(raw: bytes, filename: str | None) -> tuple[cards.CardDoc, bytes | None]:
    """Parse the upload. Returns the card and the PNG it came in, if any."""
    name = (filename or "").lower()
    if png.is_png(raw):
        try:
            return cards.card_from_png(raw), raw
        except (cards.CardError, png.PngError) as exc:
            # A broken file is an ordinary 400, not a 500: a truncated
            # download is the caller's problem, not an exception in our logs.
            raise ApiError(exc.code, exc.message, 400) from exc
    if name.endswith(".png"):
        raise ApiError("not_a_png", "A .png file has to start with a PNG signature", 400)
    try:
        return cards.decode_payload(raw), None
    except (cards.CardError, png.PngError) as exc:
        raise ApiError(exc.code, exc.message, 400) from exc


def _prune_pending() -> None:
    now = time.monotonic()
    for token in [t for t, e in _pending.items() if e.expires < now]:
        _pending.pop(token, None)
    while len(_pending) >= MAX_PENDING:
        oldest = min(_pending, key=lambda t: _pending[t].expires)
        _pending.pop(oldest, None)


def _fingerprint(doc: cards.CardDoc) -> str:
    """Identity of a card's content, for duplicate detection.

    Name plus the text the card is actually made of. Two files of the same
    character with different art share a fingerprint, which is the point: the
    person is asking whether they already own this character.
    """
    data = doc.data
    core = {
        "name": str(data.get("name") or "").strip().lower(),
        "description": str(data.get("description") or "").strip(),
        "personality": str(data.get("personality") or "").strip(),
        "first_mes": str(data.get("first_mes") or "").strip(),
    }
    return hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _find_duplicate(db, user, fingerprint: str) -> Character | None:
    q = select(Character).where(Character.source.like("card%"))
    if user.role != "admin":
        q = q.where(Character.owner_id == user.id)
    for candidate in db.scalars(q):
        meta = candidate.source_meta or {}
        if meta.get("fingerprint") == fingerprint:
            return candidate
    return None


def _find_duplicate_world(db, user, fingerprint: str) -> World | None:
    """The same card as a world: re-importing it says 'you already have this'."""
    q = select(World)
    if user.role != "admin":
        q = q.where(World.owner_id == user.id)
    for candidate in db.scalars(q):
        meta = candidate.source_meta or {}
        if meta.get("fingerprint") == fingerprint:
            return candidate
    return None


def _store_portrait(request: Request, image: bytes | None, name: str) -> str | None:
    """Keep the picture that came with the card, so export can reuse it.

    Takes the bytes and not the pending preview, because a folder import has
    the same picture and no reason to look like a single-file preview.
    """
    image = image if image is not None else cards.placeholder_png(name)
    digest = hashlib.sha256(image).hexdigest()[:16]
    ref = f"data:cards/{digest}.png"
    try:
        dest = request.app.state.storage_roots.resolve(ref)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(image)
    except (StorageError, OSError):
        # A card without its art is still a card. Losing the portrait is
        # reported by the missing ref, not by a failed import.
        return None
    return ref


def _portrait_bytes(request: Request, character: Character) -> bytes:
    if character.portrait_ref:
        try:
            path = request.app.state.storage_roots.resolve(character.portrait_ref)
            if path.is_file() and png.is_png(data := path.read_bytes()):
                return data
        except (StorageError, OSError):
            pass
    return cards.placeholder_png(character.name)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("._")
    return (cleaned or "character")[:60]


def _attachment(filename: str) -> dict[str, str]:
    return {"Content-Disposition": f'attachment; filename="{filename}"'}
