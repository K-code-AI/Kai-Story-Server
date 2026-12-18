"""Character Card V1 / V2 / V3: read, write, and keep what we do not understand.

Two rules drive this whole module, and both come from the specs themselves.

1. *Unknown data is not trash.* `extensions` and any field we have no column
   for are carried verbatim through import → store → export. Kai is one
   application among many that will open this card, and the cheap way to lose
   a creator's work is to normalise it on the way past.
2. *Say what you could not represent.* A card can carry a system prompt, an
   embedded lorebook and asset files that Kai does not act on. Silent
   inaction would make the card behave differently here than in SillyTavern
   with nothing to show for it, so import returns a report of exactly which
   fields are stored-but-unused.

V3 wins over V2 when a PNG carries both, per the V3 spec; exporting V3 content
as V2 backfills the `chara` chunk and stamps the warning the spec asks for.
Chunk keywords are matched case-insensitively and exactly, which is what the
files in the wild and every other reader do.

The oldest cards in a folder predate all three specs: they are Tavern's own
character object, where the name is `char_name`, the conversation its owner was
having is filed inside the card as `chat`, and `world_book` carries the setting
the character makes sense in. Kai reads the name from whichever spelling the
file uses, keeps the rest of the object verbatim, and says out loud how many
messages came along in it — a card that silently loses somebody's story is
indistinguishable from one that never had a story to lose.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass, field
from typing import Any

from app.io_adapters import png

SPEC_V1 = "chara_card_v1"
SPEC_V2 = "chara_card_v2"
SPEC_V3 = "chara_card_v3"
SUPPORTED_SPECS = (SPEC_V1, SPEC_V2, SPEC_V3)

CHUNK_V2 = "chara"
CHUNK_V3 = "ccv3"

MAX_CARD_JSON = 8 * 1024 * 1024
MAX_STRING = 100_000
MAX_LIST = 64
MAX_NAME = 120

BACKFILL_WARNING = (
    "This character card is Character Card V3, but it is loaded as a "
    "Character Card V2. Please use a Character Card V3 compatible "
    "application to use this character card properly."
)

LEGACY_NAME_WARNING = (
    "An old Tavern card: its name is filed under `char_name`, the spelling "
    "Tavern used before the character card spec picked `name`."
)

# Fields the card spec defines that Kai's engine does not act on. They are
# stored, they survive export, and they are reported — they are not silently
# turned into prompt text, because a card's system_prompt would override the
# engine's contract and break the JSON reply we parse.
UNACTED_FIELDS = (
    "system_prompt",
    "post_history_instructions",
    "alternate_greetings",
    "group_only_greetings",
    "character_book",
    "assets",
    "creator_notes_multilingual",
    # Tavern wrote its own card object before any card spec existed, and that
    # object hangs a little more off the character than the spec ever did.
    "char_word",
    "talkativeness",
    "avatar",
    "avatar_style",
    "category",
    "world_book",
    "chat",
    "last_msg",
)

# V3-only keys, kept for the export report.
V3_ONLY_FIELDS = (
    "nickname",
    "creators",
    "assets",
    "source",
    "group_only_greetings",
    "creation_date",
    "modification_date",
    "creator_notes_multilingual",
)


# The oldest Tavern card spells its character's name `char_name` and files the
# conversation the owner was having inside the card itself.
LEGACY_NAME_FIELD = "char_name"

# A card is either a single character (a 1-on-1 to talk with) or a world /
# scenario (a place to play in). detect_kind() tells them apart, and the
# import confirms differently: characters land in the cast, worlds in the
# library of settings.
KIND_CHARACTER = "character"
KIND_SCENARIO = "scenario"

# Tags that mark a world card on the card sites (Athesh-style).
_SCENARIO_TAGS = {"scenario", "simulator", "world", "sandbox"}
# Description phrasing world cards use: the card IS the world and runs it.
_SCENARIO_PHRASES = (
    "you control all npcs",
    "rpg world",
    "world simulator",
    "living fantasy rpg world",
)


class CardError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass
class CardDoc:
    """A card as it arrived, plus what we had to say about it."""

    spec: str
    spec_version: str
    data: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    source_chunk: str = ""
    # The spec this card was authored as. Export changes `spec`, and "was the
    # original V3" is what decides whether a V2 downgrade needs a warning.
    origin_spec: str = ""

    def __post_init__(self) -> None:
        if not self.origin_spec:
            self.origin_spec = self.spec

    @property
    def unacted(self) -> list[str]:
        return [f for f in UNACTED_FIELDS if self.data.get(f) not in (None, "", [], {})]

    def as_object(self) -> dict[str, Any]:
        return {"spec": self.spec, "spec_version": self.spec_version, "data": self.data}

    def preview(self) -> dict[str, Any]:
        """What a person needs in order to decide whether to import this."""
        data = self.data
        return {
            "spec": self.spec,
            "spec_version": self.spec_version,
            "name": _card_name(data),
            "nickname": _text(data, "nickname"),
            "creator": _text(data, "creator"),
            "character_version": _text(data, "character_version"),
            "summary": _text(data, "description")[:600],
            "personality": _text(data, "personality")[:400],
            "greeting": _text(data, "first_mes")[:600],
            "tags": _list(data, "tags"),
            "kind": detect_kind(self),
            "unacted": self.unacted,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------- json layer


def decode_payload(raw: bytes | str) -> CardDoc:
    """base64(text) or raw JSON text or dict → CardDoc."""
    if isinstance(raw, dict):
        return _from_object(raw, source_chunk="json")
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = raw
    text = text.strip()
    if not text:
        raise CardError("empty_card", "The card payload is empty")
    candidate = text
    if text[0] not in "{[":  # base64 payloads never start with JSON punctuation
        try:
            candidate = base64.b64decode(text, validate=True).decode("utf-8", errors="replace")
        except (binascii.Error, ValueError) as exc:
            raise CardError("undecodable_card", "Card payload is neither JSON nor base64") from exc
    if len(candidate) > MAX_CARD_JSON:
        raise CardError("card_too_large", f"Card JSON is larger than {MAX_CARD_JSON} bytes")
    try:
        obj = json.loads(candidate)
    except ValueError as exc:
        raise CardError("invalid_json", f"Card JSON does not parse: {exc}") from exc
    if not isinstance(obj, dict):
        raise CardError("invalid_card", "Card JSON is not an object")
    return _from_object(obj, source_chunk="json")


def encode_payload(doc: CardDoc, spec: str | None = None) -> bytes:
    """The JSON string that goes into a chunk or a .json file."""
    out = doc.as_object()
    if spec:
        # Convert even when the envelope already matches: writing a V3 card as
        # V2 carries the spec's warning, and that has to happen on the way out
        # no matter which envelope the caller started from.
        out = _convert(out, spec, doc)
    return json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _from_object(obj: dict[str, Any], *, source_chunk: str) -> CardDoc:
    spec_raw = obj.get("spec")
    warnings: list[str] = []

    if isinstance(spec_raw, str) and spec_raw.startswith("chara_card_v3"):
        spec = SPEC_V3
    elif isinstance(spec_raw, str) and spec_raw.startswith("chara_card_v2"):
        spec = SPEC_V2
    elif isinstance(spec_raw, str) and spec_raw.startswith("chara_card_v1"):
        spec = SPEC_V1
    elif isinstance(obj.get("data"), dict):
        # An envelope without a usable spec tag. Accept it — the V3 spec says
        # a newer spec must not be rejected — but say so.
        spec = SPEC_V3 if _looks_v3(obj["data"]) else SPEC_V2
        warnings.append("spec_missing_assumed_" + spec.rsplit("_", 1)[-1])
    else:
        spec = SPEC_V1  # a bare TavernCardV1: name/description/… at top level

    data = obj.get("data") if isinstance(obj.get("data"), dict) else obj
    data = _clean_data(data)

    version = obj.get("spec_version")
    version = str(version) if version is not None else ("1.0" if spec == SPEC_V1 else "")
    if version:
        try:
            if float(version) > 3.0:
                warnings.append("spec_newer_than_supported")
        except ValueError:
            warnings.append("spec_version_unreadable")
    if spec == SPEC_V1:
        warnings.append("v1_card_no_metadata")
    if LEGACY_NAME_FIELD in data and not _text(data, "name"):
        # Nothing else in this object says who the character is, so without the
        # fallback below the library would gain "Unnamed character" next to the
        # dozen names the person could see in the file.
        warnings.append(LEGACY_NAME_WARNING)
    carried = _chat_size(data)
    if carried:
        warnings.append(_chat_warning(carried))

    return CardDoc(
        spec=spec,
        spec_version=version or "1.0",
        data=data,
        warnings=warnings,
        source_chunk=source_chunk,
        origin_spec=spec,
    )


def _looks_v3(data: dict[str, Any]) -> bool:
    return any(k in data for k in V3_ONLY_FIELDS)


def _clean_data(data: dict[str, Any]) -> dict[str, Any]:
    """Shape-only cleanup. Values we do not recognise are kept, never dropped."""
    out = dict(data)
    for key in ("name", "description", "personality", "scenario", "first_mes", "mes_example",
                "creator_notes", "system_prompt", "post_history_instructions", "creator",
                "character_version", "nickname"):
        if key in out:
            out[key] = _coerce_string(out.get(key))
    for key in ("alternate_greetings", "group_only_greetings", "tags", "creators", "source"):
        if key in out:
            out[key] = _coerce_list(out.get(key))
    if "extensions" in out and not isinstance(out["extensions"], dict):
        out["extensions"] = {}
    return out


def _coerce_string(value: Any) -> str:
    if isinstance(value, str):
        return value[:MAX_STRING]
    if value is None:
        return ""
    if isinstance(value, (int, float, bool)):
        return str(value)[:MAX_STRING]
    return ""


def _coerce_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_coerce_string(v) for v in value[:MAX_LIST] if isinstance(v, (str, int, float)) or v is None]


def _convert(out: dict[str, Any], spec: str, doc: CardDoc) -> dict[str, Any]:
    """Envelope change only: the data travels intact in both directions."""
    data = dict(out["data"])
    if spec == SPEC_V2:
        # V2 has no creator_notes semantics for backfill, but the V3 spec asks
        # for an explicit warning here, so the reader is told, not tricked.
        note = _text(data, "creator_notes")
        if doc.origin_spec == SPEC_V3 and BACKFILL_WARNING not in note:
            data["creator_notes"] = (note + "\n\n" if note else "") + BACKFILL_WARNING
        return {"spec": SPEC_V2, "spec_version": "2.0", "data": data}
    if spec == SPEC_V3:
        return {"spec": SPEC_V3, "spec_version": "3.0", "data": data}
    return out


# ---------------------------------------------------------------- png layer


def card_from_png(data: bytes) -> CardDoc:
    """Read the card out of a PNG. V3 wins when both chunks are present."""
    entries = {key: value for key, value in png.data_chunks_text(data)}
    # Keywords are matched case-insensitively and exactly, which is what every
    # other reader does: files out of the wild arrive as `Chara` as often as
    # `chara`, and a plain prefix match would grab the V3 asset chunks
    # (`chara-ext-asset_:…`) that share the beginning of the name.
    lowered = {key.lower(): value for key, value in entries.items()}
    v3 = lowered.get(CHUNK_V3)
    v2 = lowered.get(CHUNK_V2)
    if v3:
        try:
            return _decode_chunk(v3, CHUNK_V3)
        except CardError as exc:
            if not v2:
                raise
            doc = _decode_chunk(v2, CHUNK_V2)
            doc.warnings.append(f"ccv3_unreadable:{exc.code}")
            return doc
    if v2:
        return _decode_chunk(v2, CHUNK_V2)
    raise CardError("no_card_in_png", "This PNG has no character card in it")


def _decode_chunk(value: bytes, chunk_name: str) -> CardDoc:
    doc = decode_payload(value)
    doc.source_chunk = chunk_name
    return doc


def png_with_card(base: bytes, doc: CardDoc, spec: str = SPEC_V3) -> bytes:
    """Write a card into a PNG, backfilling the other chunk as the specs ask."""
    if spec not in (SPEC_V2, SPEC_V3):
        raise CardError("unsupported_spec", f"Cannot write a card as {spec}")
    payload = base64.b64encode(encode_payload(doc, spec))
    out = png.set_text(base, CHUNK_V3 if spec == SPEC_V3 else CHUNK_V2, payload)
    if spec == SPEC_V3:
        # A V3-only PNG is unreadable to every V2 front end. Backfill so the
        # card still works for the tools that have not caught up.
        backfill = base64.b64encode(encode_payload(doc, SPEC_V2))
        out = png.set_text(out, CHUNK_V2, backfill)
    else:
        out = png.set_text(out, CHUNK_V3, None)  # stale V3 copy must not linger
    return out


def placeholder_png(name: str) -> bytes:
    return png.blank_png(seed=name or "kai", size=256)


# ------------------------------------------------------------- field mapping


def detect_kind(doc: CardDoc) -> str:
    """Character card (1-on-1 chat) or world/scenario card (RPG to play in).

    World cards say so: a 'Scenario'/'Simulator' tag, or description text
    where the card itself is the world ('You control all NPCs…'). Everything
    else is a character.
    """
    tags = {t.strip().casefold() for t in _list(doc.data, "tags")}
    if tags & _SCENARIO_TAGS:
        return KIND_SCENARIO
    blob = f"{_text(doc.data, 'description')}\n{_card_name(doc.data)}".casefold()
    if any(phrase in blob for phrase in _SCENARIO_PHRASES):
        return KIND_SCENARIO
    return KIND_CHARACTER


def character_fields(doc: CardDoc) -> dict[str, Any]:
    """The columns Kai owns. Everything else stays in `source_meta`."""
    data = doc.data
    tags = [t for t in _list(data, "tags") if t][:20]
    return {
        "name": (_card_name(data) or "Unnamed character")[:MAX_NAME],
        "summary": _text(data, "description") or None,
        "personality": _text(data, "personality") or None,
        "appearance": None,
        "greeting": _text(data, "first_mes") or None,
        "example_dialogs": _text(data, "mes_example") or None,
        "tags": tags,
        "source": {SPEC_V3: "card_v3", SPEC_V2: "card_v2", SPEC_V1: "card_v1"}[doc.spec],
    }


def world_fields(doc: CardDoc) -> dict[str, Any]:
    """The World row's columns for a scenario card: the card IS the setting.

    The description is the world itself; the card's `scenario` field, where
    one exists, is the opening situation and lands in `rules` — the GM note —
    rather than being thrown away.
    """
    data = doc.data
    tags = [t for t in _list(data, "tags") if t][:20]
    return {
        "name": (_card_name(data) or "Unnamed world")[:200],
        "description": _text(data, "description") or None,
        "rules": _text(data, "scenario") or None,
        "tags": tags,
    }


def source_meta_for(doc: CardDoc, portrait: str | None = None) -> dict[str, Any]:
    """What we keep so export can hand back what we were given."""
    return {
        "spec": doc.spec,
        "spec_version": doc.spec_version,
        "card": doc.data,
        "unacted": doc.unacted,
        "warnings": list(doc.warnings),
        "portrait": portrait,
    }


def build_doc(character, spec: str = SPEC_V3) -> CardDoc:
    """Rebuild a card from a stored character.

    The stored card is the base and the live columns are the overlay, so an
    edit made in Kai lands in the exported card while fields Kai does not
    model come back exactly as they went in.
    """
    meta = character.source_meta or {}
    data: dict[str, Any] = dict(meta.get("card") or {})
    data["name"] = character.name
    if LEGACY_NAME_FIELD in data:
        # Editing the name here must not leave the old spelling behind telling a
        # different story: a card with two names has no way to say which one is
        # current, and the tools that read `char_name` read only that.
        data[LEGACY_NAME_FIELD] = character.name
    data["description"] = character.summary or ""
    data["personality"] = character.personality or ""
    data["first_mes"] = character.greeting or ""
    data["mes_example"] = character.example_dialogs or ""
    if character.tags:
        data["tags"] = [str(t) for t in character.tags]
    data.setdefault("scenario", "")
    data.setdefault("creator_notes", "")
    data.setdefault("alternate_greetings", [])
    data.setdefault("extensions", {})
    return CardDoc(
        spec=spec if spec in (SPEC_V2, SPEC_V3) else SPEC_V3,
        spec_version="2.0" if spec == SPEC_V2 else "3.0",
        data=data,
        warnings=list(meta.get("warnings") or []),
        source_chunk=str(meta.get("spec") or ""),
        origin_spec=str(meta.get("spec") or SPEC_V3),
    )


# ------------------------------------------------------------------ helpers


def card_name(doc: "CardDoc") -> str:
    """The card's own character name, capped for a manifest row."""
    return _card_name(doc.data)[:120]


def _card_name(data: dict[str, Any]) -> str:
    """The character's name, in whichever spelling this card uses.

    The two are tried in order, never merged: a card that has both is read by
    its `name`, because that is the field the spec defines and the one every
    other application will read.
    """
    return _text(data, "name") or _text(data, LEGACY_NAME_FIELD)


def _chat_size(data: dict[str, Any]) -> int:
    """How many messages this card is carrying, if it carries any."""
    chat = data.get("chat")
    if isinstance(chat, list):
        return len(chat)
    if isinstance(chat, dict):
        return len(chat)
    return 0


def _chat_warning(messages: int) -> str:
    return (
        f"This card carries a chat log of {messages} "
        f"{'message' if messages == 1 else 'messages'}. Kai imports the "
        "character, not the conversation, so that history stays in the file."
    )


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _list(data: dict[str, Any], key: str) -> list[str]:
    value = data.get(key)
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str)]
