"""SillyTavern World Info files and character books, read into Kai's worlds.

Kai's lore model is deliberately smaller than SillyTavern's: an entry has a
title, its text, the words that trigger it, an "always in context" flag and an
order. A real lorebook file carries about twenty more knobs whose meaning lives
inside ST's own scan loop — regex keys, sticky and cooldown timers, per-entry
token budgets, vector recall, entry groups. Two rules keep this honest:

* nothing is thrown away. Every field we do not act on stays on the entry as
  ``source_meta``, the same way an imported character card keeps the fields Kai
  has nowhere to put.
* nothing is silently dropped either. ``Book.unacted`` names, in a person's
  words, which knobs Kai will not honour, so they learn what changed about
  their book at the moment they import it instead of ten turns later when a
  rule is missing from the game.

Positions are kept exactly as the file wrote them and never interpreted. ST's
numeric positions describe insertion points in *its* prompt layout, and Kai
sends lore inside one setting block; guessing which number meant what would be
a claim about somebody else's file that we cannot check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

MAX_LOREBOOK_BYTES = 8 * 1024 * 1024
MAX_ENTRIES = 2_000
TITLE_CHARS = 200
DESCRIPTION_CHARS = 20_000

# The key a Kai-written book uses for the facts the World Info format has no
# field for. Unknown root keys are ignored by every other reader, which is what
# makes it safe to keep our own data in somebody else's file instead of losing
# it or pretending it is one of theirs.
KAI_FILE_KEY = "x-kai"

# Fields we read into Kai's own columns. Anything else on an entry is kept as
# source_meta and, when it is a knob with behaviour attached, reported.
_CONSUMED = {
    "uid",
    "entry_id",
    "id",
    "comment",
    "name",
    "title",
    "content",
    "key",
    "keys",
    "keysecondary",
    "secondary_keys",
    "constant",
    "constants",
    "disable",
    "enabled",
    "order",
    "insertion_order",
    "position",
    "depth",
}

# A knob Kai does not act on, and the sentence that says so. Matched against
# the field name as the file spelled it.
UNACTED: tuple[tuple[tuple[str, ...], str], ...] = (
    (("use_regex", "use_regex_secondary", "useRegex"), "keys asked for regular expressions"),
    (("vectorized", "vectorize"), "entries were marked for vector recall"),
    (("sticky", "cooldown", "delay", "delay_until_recursion", "delayUntilRecursion"),
     "entries carried sticky or cooldown timers"),
    (("tokenBudget", "token_budget"), "entries set their own token budget"),
    (("probability", "useProbability", "use_probability", "role"),
     "entries rolled a probability or asked for a message role"),
    (("group", "group_override", "group_relative_depth"), "entries belonged to a group"),
    (("selective", "selectiveLogic", "selective_logic", "match_whole_words", "case_sensitive"),
     "entries asked for stricter key matching"),
    (("keysecondary", "secondary_keys"), "entries had secondary (AND) trigger words"),
    (("excludeRecursion", "recursive_scanning", "addMemo", "effect"),
     "entries used recursion or memo settings"),
)


class LorebookError(Exception):
    """A file that is not a lorebook, or is too big to read. An ordinary 400."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class EntryDraft:
    """One lore entry as Kai will store it."""

    title: str
    content: str
    keys: list[str] = field(default_factory=list)
    secondary: list[str] = field(default_factory=list)
    constant: bool = False
    enabled: bool = True
    sort_order: int = 100
    position: str | None = None
    depth: int | None = None
    source_meta: dict = field(default_factory=dict)


@dataclass
class Book:
    """A whole lorebook: what it is called, and what it holds."""

    name: str
    description: str | None = None
    entries: list[EntryDraft] = field(default_factory=list)
    scan_depth: int | None = None
    token_budget: int | None = None
    tags: list[str] = field(default_factory=list)
    origin: str = "world-info"
    unacted: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Facts a Kai-written file carries that the World Info format has no field
    # for. Empty for every file that did not come out of Kai.
    kai: dict = field(default_factory=dict)

    @property
    def constants(self) -> int:
        return sum(1 for e in self.entries if e.constant)

    @property
    def keyed(self) -> int:
        return sum(1 for e in self.entries if e.keys)

    @property
    def disabled(self) -> int:
        return sum(1 for e in self.entries if not e.enabled)


def parse_lorebook(payload: bytes | str | dict | list) -> Book:
    """Read a World Info file, a character book, or a card that carries one.

    A dict may arrive already decoded — a book lifted out of a card has no bytes
    of its own left to re-read — and is taken as the JSON it is.

    Raises LorebookError rather than returning an empty book for a file that is
    not a lorebook at all: "0 entries" is a reasonable answer about an empty
    book and a terrible answer about somebody's save file.
    """
    if isinstance(payload, dict):
        return _book_from_doc(payload)
    if isinstance(payload, list):
        raise LorebookError("not_a_lorebook", "A lorebook is a JSON object")
    too_big = f"Lorebook is larger than {MAX_LOREBOOK_BYTES} bytes"
    if isinstance(payload, str):
        if len(payload.encode("utf-8", "ignore")) > MAX_LOREBOOK_BYTES:
            raise LorebookError("file_too_large", too_big)
        text = payload
    else:
        if len(payload) > MAX_LOREBOOK_BYTES:
            raise LorebookError("file_too_large", too_big)
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LorebookError("not_text", "This file is not UTF-8 text") from exc
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise LorebookError("not_json", "This file is not JSON") from exc
    if not isinstance(doc, dict):
        raise LorebookError("not_a_lorebook", "A lorebook is a JSON object")
    return _book_from_doc(doc)


# ------------------------------------------------------------------- parsing


def _book_from_doc(doc: dict) -> Book:
    card = None
    inner = doc
    origin = "world-info"
    if isinstance(doc.get("character_book"), dict):
        inner = doc["character_book"]
        card = doc
        origin = "character_book"
    elif isinstance(doc.get("world_book"), dict):
        # Tavern's own card object, the one that predates `character_book`.
        inner = doc["world_book"]
        card = doc
        origin = "world_book"
    elif isinstance(doc.get("world_info"), dict):
        # Some exports wrap the book in a "world_info" key.
        inner = doc["world_info"]
    elif isinstance(doc.get("data"), dict) and isinstance(doc["data"].get("character_book"), dict):
        # A V2 card that keeps its book under "data".
        inner = doc["data"]["character_book"]
        card = doc["data"]
        origin = "character_book"

    raw_entries = _entry_list(inner)
    if raw_entries is None:
        seen = ", ".join(sorted(str(key) for key in list(doc)[:8])) or "nothing"
        raise LorebookError(
            "not_a_lorebook",
            "This JSON has no entries, no character_book and no world_info. "
            f"Top-level keys: {seen}",
        )
    if len(raw_entries) > MAX_ENTRIES:
        raise LorebookError(
            "too_many_entries",
            f"This book has {len(raw_entries)} entries; Kai imports {MAX_ENTRIES} at a time",
        )

    book = Book(name=_book_name(inner, card), origin=origin)
    book.description = _text(inner.get("description")) or _text(inner.get("note"))
    book.scan_depth = _int_or_none(inner.get("scan_depth"))
    book.token_budget = _int_or_none(inner.get("token_budget"))
    book.tags = _tags(inner)
    own = doc.get(KAI_FILE_KEY)
    if not isinstance(own, dict) and inner is not doc:
        own = inner.get(KAI_FILE_KEY)
    if isinstance(own, dict):
        # A file Kai wrote: the world-level facts that World Info has no field
        # for come back rather than being re-typed by hand.
        book.kai = dict(own)

    counts: dict[str, int] = {}
    skipped = 0
    blank = 0
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, dict):
            skipped += 1
            continue
        draft, touched = _entry(raw, index)
        for knob in touched:
            counts[knob] = counts.get(knob, 0) + 1
        if not draft.content.strip():
            blank += 1
        book.entries.append(draft)

    if skipped:
        book.warnings.append(f"{skipped} entries were skipped: not objects")
    if blank:
        book.warnings.append(
            f"{blank} entries have no text. Kai keeps them so their trigger words"
            " survive a re-export"
        )
    book.unacted = _unacted_lines(counts)
    if book.scan_depth:
        book.warnings.append(
            f"the book asks for a scan depth of {book.scan_depth}; Kai scans the"
            " turns it keeps in context"
        )
    return book


def _unacted_lines(counts: dict[str, int]) -> list[str]:
    """One sentence per knob class that actually appeared, with its count."""
    lines: list[str] = []
    for knobs, sentence in UNACTED:
        hits = sum(counts.pop(knob, 0) for knob in knobs)
        if hits:
            lines.append(f"{hits} {sentence}; Kai does not act on them")
    if counts:
        lines.append(
            f"{sum(counts.values())} settings Kai has no equivalent for: "
            + ", ".join(sorted(counts))
        )
    return lines


def _entry_list(inner: dict) -> list | None:
    """Entries as a list, from either spellings of the file's shape."""
    entries = inner.get("entries")
    if isinstance(entries, dict):
        def sort_key(item):
            try:
                return (0, int(item[0]), item[0])
            except (TypeError, ValueError):
                return (1, 0, item[0])

        return [entries[k] for k, _ in sorted(entries.items(), key=sort_key)]
    if isinstance(entries, list):
        return entries
    return None


def _entry(raw: dict, index: int) -> tuple[EntryDraft, list[str]]:
    uid = raw.get("uid", raw.get("entry_id", raw.get("id", index)))
    title = _text(raw.get("comment") or raw.get("name") or raw.get("title"))
    draft = EntryDraft(
        title=(title or f"Entry {uid}")[:TITLE_CHARS],
        content=_text(raw.get("content")),
        keys=_keys(raw.get("keys") if raw.get("keys") is not None else raw.get("key")),
        secondary=_keys(
            raw.get("secondary_keys")
            if raw.get("secondary_keys") is not None
            else raw.get("keysecondary")
        ),
        constant=_truthy(raw.get("constant")) or _truthy(raw.get("constants")),
        # World Info says what is off; a character book says what is on.
        enabled=(
            not _truthy(raw.get("disable"))
            if "disable" in raw
            else _truthy(raw.get("enabled"), default=True)
        ),
        sort_order=_int_or_none(raw.get("order", raw.get("insertion_order"))) or 100,
        position=None if raw.get("position") is None else str(raw.get("position"))[:16],
        depth=_int_or_none(raw.get("depth")),
    )
    leftover = {key: value for key, value in raw.items() if key not in _CONSUMED}
    # Secondary keys are the one field with a meaning Kai understands, a place in
    # the file, and nowhere in Kai to act: the engine triggers on `keys` alone.
    # So the AND-half of the file stays on the entry for the way back out, and
    # the import says plainly that it is not honoured here.
    for key in ("keysecondary", "secondary_keys"):
        if raw.get(key):
            leftover[key] = raw[key]
    draft.source_meta = leftover
    touched = [key for key in leftover if key not in {"extensions", "extra_metadata"}]
    return draft, touched


def _book_name(inner: dict, card: dict | None) -> str:
    name = _text(inner.get("world_name")) or _text(inner.get("name"))
    if not name and card is not None:
        # An old Tavern card calls its character `char_name`, and a book that
        # came inside a card is named after it or it is impossible to find.
        card_name = _text(card.get("name")) or _text(card.get("char_name"))
        name = f"{card_name} lore" if card_name else ""
    return (name or "Imported world")[:TITLE_CHARS]


def _tags(inner: dict) -> list[str]:
    extra = inner.get("extra_metadata")
    sources = [inner.get("tags")]
    if isinstance(extra, dict):
        sources.append(extra.get("tags"))
    for source in sources:
        if isinstance(source, list):
            found = [_text(tag).strip()[:40] for tag in source if _text(tag).strip()][:20]
            if found:
                return found
    return []


# -------------------------------------------------------------------- fields


def world_fields(book: Book) -> dict:
    """The World row's own columns. Lore is not rules, so rules stay empty.

    A file Kai wrote is the one exception, and not a contradiction: those rules
    were written here, in Kai's own key, and dropping them on the way back in
    would make an export→import round trip lose the part of a world you cannot
    recover from its entries.
    """
    fields = {
        "name": book.name[:TITLE_CHARS],
        "description": _clip(book.description, DESCRIPTION_CHARS),
        "tags": list(book.tags)[:20],
    }
    for column, key in (("rules", "rules"), ("tech_level", "tech_level"),
                        ("magic_level", "magic_level")):
        value = _text(book.kai.get(key)).strip()
        fields[column] = _clip(value, DESCRIPTION_CHARS) or None if column == "rules" else (value[:120] or None)
    return fields


def lore_fields(draft: EntryDraft) -> dict:
    """The LoreEntry row's columns for one draft entry."""
    return {
        "title": draft.title,
        "content": draft.content,
        "keys": list(draft.keys),
        "constant": draft.constant,
        "enabled": draft.enabled,
        "sort_order": draft.sort_order,
        "position": draft.position,
        "depth": draft.depth,
        "source_meta": dict(draft.source_meta),
        # A triggered entry is not "important"; a constant one is closer to it,
        # and pinning stays the player's own decision.
        "pinned": False,
        "tags": [],
    }


# ------------------------------------------------------------------- helpers


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _clip(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    return value[:limit] or None


def _keys(value) -> list[str]:
    """Trigger words, from a list or from a comma-separated string.

    A v1 World Info entry keeps `key` as one string that may hold several words
    separated by commas; v2 made it a list. Both mean the same thing.
    """
    if value is None:
        return []
    items = value if isinstance(value, list) else str(value).split(",")
    out: list[str] = []
    for item in items:
        word = _text(item).strip()
        if word and word not in out:
            out.append(word[:60])
    return out[:40]


def _truthy(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none")
    return bool(value)


def _int_or_none(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return None
