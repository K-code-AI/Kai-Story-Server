"""A whole SillyTavern folder in one upload: what is safe to read, and what is in it.

Somebody leaving another front-end does not have one file. They have a
`characters/` folder, a `worlds/` folder, a `User/` directory somebody zipped
without looking, and a `.DS_Store`. Reading that folder is the difference
between "we support import" and a person actually arriving with the library they
already built — so this module's job is to be the narrow door a stranger's
archive walks through: it never writes a path, it never trusts a header, and it
says what it could not read instead of dropping it quietly.

Two rules hold the safety half:

* **A member is a byte string, never a file.** Nothing here is written to disk
  under a name from the archive, which is what makes zip-slip physically
  impossible rather than filtered. The name is still checked, because it is
  shown to a person in a manifest and because `../../.ssh/id_rsa` in a list is
  either a lie or a probe, and an archive that contains one is not an archive of
  character cards.
* **A header is a claim, not a size.** The declared total is refused before
  anything is inflated, and each member is then read with a hard cap that stops
  even when the entry promised to be small — the classic bomb is a few kilobytes
  of zip that becomes three gigabytes of zeros, and the only defence that works
  is to stop counting bytes at the cap.

The other half is judgement about content. A file Kai cannot read is named with
a reason ("a picture with no card in it"), and a file Kai *can* read is reported
by the name inside it, not by its path, because the manifest is a person deciding
whether these are the things they meant.
"""

from __future__ import annotations

import io
import json
import re
import stat
import zipfile
from dataclasses import dataclass, field

from app.io_adapters import cards, lorebooks, png

# The upload, compressed. A folder of cards and books is tens of megabytes; a
# hundred is somebody's model weights by accident.
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
# What all its members claim to expand to, summed before a byte is inflated.
MAX_TOTAL_BYTES = 256 * 1024 * 1024
# A member bigger than this is not a card or a book: every adapter we have caps
# at 8 MB, so reading it would only be spending time on a file we will refuse.
MAX_MEMBER_BYTES = 8 * 1024 * 1024
MAX_MEMBERS = 2_000

# Things a folder accumulates around the files a person means to send.
_IGNORED_NAMES = {"ds_store", "thumbs.db", "desktop.ini", "picasa.ini"}
_IGNORED_PREFIXES = ("__macosx/", "@eadir/", ".trash/", ".ds/")
_PICTURE_SUFFIXES = (".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".ico")
_ARCHIVE_SUFFIXES = (".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz")
_CARD_SUFFIXES = (".json", ".card", ".png")

_CARD_SPECS = ("chara_card_v2", "chara_card_v3")


class ArchiveError(Exception):
    """A file that is not an archive, or is one Kai will not open. An ordinary 400."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Member:
    """One file out of the archive, already read and already capped."""

    path: str
    data: bytes

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def suffix(self) -> str:
        return ("." + self.name.rsplit(".", 1)[-1].lower()) if "." in self.name else ""


@dataclass
class Item:
    """Something Kai can bring in, and the two things it might be made of."""

    path: str
    name: str
    kind: str
    size: int
    card: cards.CardDoc | None = None
    lore: lorebooks.Book | None = None
    image: bytes | None = None
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        """The numbers a manifest row is made of."""
        out: dict = {"path": self.path, "name": self.name, "kind": self.kind, "size": self.size}
        if self.card is not None:
            out["spec"] = self.card.spec
        if self.lore is not None:
            out["entries"] = len(self.lore.entries)
            out["constants"] = self.lore.constants
            out["keyed"] = self.lore.keyed
            out["disabled"] = self.lore.disabled
        if self.notes:
            out["notes"] = list(self.notes)
        return out


# ------------------------------------------------------------------ the door


def read_archive(raw: bytes) -> tuple[list[Member], list[dict]]:
    """Every readable member of a zip, plus the ones that were passed over.

    Raises `ArchiveError` only for a file that is not an archive Kai will open at
    all. A single unreadable member is a line in `skipped`, because the usual
    shape of a real folder is ninety good files and one thing no parser has ever
    seen, and a person should not have to find and delete it to get their cards.
    """
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise ArchiveError(
            "archive_too_large", f"Archive is larger than {MAX_ARCHIVE_BYTES} bytes"
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, OSError) as exc:
        # Not a zip: a tar, a renamed folder, or a file that never finished
        # downloading. Said plainly, because the next question is always "why".
        raise ArchiveError("not_a_zip", "This file is not a .zip archive") from exc

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_MEMBERS:
            raise ArchiveError(
                "archive_too_many_files",
                f"This archive holds more than {MAX_MEMBERS} files. Send it in parts.",
            )
        declared = sum(i.file_size for i in infos)
        if declared > MAX_TOTAL_BYTES:
            raise ArchiveError(
                "archive_expands_too_much",
                "This archive claims to expand past "
                f"{MAX_TOTAL_BYTES} bytes, which is not a folder of text files",
            )

        members: list[Member] = []
        skipped: list[dict] = []
        for info in infos:
            try:
                path = _safe_path(info.filename)
            except ArchiveError:
                # One entry with a climbing path is enough to say what this
                # archive is, and reading the rest of it would be a favour to
                # nobody.
                raise
            if info.is_dir():
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                # We never dereference one, so it is harmless here — and it is
                # still not a file we can import, and its name is a promise
                # about a file that is not in the archive.
                skipped.append({"path": path, "reason": "a link to something outside the archive"})
                continue
            data = _read_member(archive, info, path, skipped)
            if data is not None:
                members.append(Member(path=path, data=data))
    return members, skipped


def _safe_path(name: str) -> str:
    """A member name Kai is willing to print, and would be willing to write.

    Nothing in this module writes files, so a climbing name cannot do what it is
    famous for. It still gets refused: the manifest shows these strings to a
    person, and an archive whose entries are paths into a home directory is not a
    folder of cards whatever else it might be.
    """
    text = name.replace("\\", "/")
    if "\x00" in text:
        raise ArchiveError("archive_path_escape", f"'{name}' is not a usable path")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ArchiveError("archive_path_escape", f"'{name}' is not a path inside the archive")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ArchiveError("archive_path_escape", f"'{name}' points outside the archive")
    return "/".join(parts)


def _read_member(archive: zipfile.ZipFile, info, path: str, skipped: list[dict]) -> bytes | None:
    if info.file_size > MAX_MEMBER_BYTES:
        skipped.append({"path": path, "reason": f"bigger than {MAX_MEMBER_BYTES} bytes"})
        return None
    try:
        with archive.open(info) as handle:
            # One byte past the cap: the header's size is a claim, and a member
            # that grows past what it promised is how a bomb announces itself.
            data = handle.read(MAX_MEMBER_BYTES + 1)
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        skipped.append({"path": path, "reason": f"could not be read ({exc.__class__.__name__})"})
        return None
    if len(data) > MAX_MEMBER_BYTES:
        skipped.append({"path": path, "reason": "bigger than its own header claimed"})
        return None
    return data


# ------------------------------------------------------------- what is in it


def classify(member: Member) -> tuple[Item | None, str | None]:
    """One member, as a thing to import or as a reason it is not one.

    A PNG is tried as a card before it is called a picture, because a card with
    art is the common case in a `characters/` folder and a folder of portraits
    with no cards in them is the second most common.
    """
    lowered = member.path.lower()
    if lowered.startswith(_IGNORED_PREFIXES):
        return None, "a folder another program left behind"
    if member.name.lower() in _IGNORED_NAMES:
        return None, "a file another program left behind"
    if member.name.startswith("._"):
        return None, "a copy another program left behind"
    if member.suffix in _ARCHIVE_SUFFIXES:
        # Opening an archive inside an archive would need this whole module
        # again, with the same caps, and a nested zip is how a caps bypass gets
        # written. Sending it on its own is one more click and a smaller risk.
        return None, "an archive inside the archive — send it on its own"
    if member.suffix in _PICTURE_SUFFIXES:
        return None, "a picture with no card in it"

    if member.suffix == ".png" or png.is_png(member.data):
        return _from_png(member)
    if member.suffix in _CARD_SUFFIXES or member.suffix == "":
        return _from_json(member)
    return None, f"a {member.suffix.lstrip('.') or 'file'} Kai has no reader for"


def _from_png(member: Member) -> tuple[Item | None, str | None]:
    if not png.is_png(member.data):
        return None, "a .png file with no PNG signature"
    try:
        doc = cards.card_from_png(member.data)
    except (cards.CardError, png.PngError):
        # A portrait without a card is not an error, it is a picture. The reason
        # a real card fails to parse is reported by the single-file import, where
        # a person is holding that one file; here it would bury the ninety good
        # ones in a message about one broken PNG.
        return None, "a picture with no card in it"
    name = _card_name(doc) or member.name
    item = Item(path=member.path, name=name, kind="character", size=len(member.data), card=doc)
    book = _book_inside(doc)
    if book is not None:
        item.lore = book
        item.kind = "character + world"
        item.notes.append(f"carries its lorebook ({len(book.entries)} entries)")
    return item, None


def _from_json(member: Member) -> tuple[Item | None, str | None]:
    try:
        doc = json.loads(member.data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, "not JSON text"
    if not isinstance(doc, dict):
        return None, "a JSON list or value, not a card or a book"

    # A card either says which spec it is or looks like one. The old Tavern
    # spelling of the name belongs in that second test for the same reason
    # `name` does: a carry object with a `world_book` in it reads as a book as
    # well, and the character is the thing a person went looking for.
    looks_like_card = str(doc.get("spec") or "") in _CARD_SPECS or (
        "first_mes" in doc and ("name" in doc or cards.LEGACY_NAME_FIELD in doc)
    )
    if looks_like_card:
        try:
            card = cards.decode_payload(member.data)
        except (cards.CardError, png.PngError) as exc:
            return None, f"a card Kai cannot read ({exc.message})"
        item = Item(
            path=member.path,
            name=_card_name(card) or member.name,
            kind="character",
            size=len(member.data),
            card=card,
        )
        book = _book_inside(card)
        if book is not None:
            item.lore = book
            item.kind = "character + world"
            item.notes.append(f"carries its lorebook ({len(book.entries)} entries)")
        return item, None

    try:
        book = lorebooks.parse_lorebook(member.data)
    except lorebooks.LorebookError:
        return None, "neither a character card nor a lorebook"
    if not book.entries:
        # An object that parses as a book with nothing in it is a settings file,
        # a preset, or a book somebody emptied. None of those are worth a row.
        return None, "a book with no entries in it"
    return (
        Item(
            path=member.path,
            name=book.name or member.name,
            kind="world",
            size=len(member.data),
            lore=book,
        ),
        None,
    )


def _book_inside(doc: cards.CardDoc) -> lorebooks.Book | None:
    """The lorebook carried inside a card, if it carries one.

    A Tavern card can bring its own world info, and it is the part of the card
    that is easiest to lose: the character arrives and the three hundred entries
    that made her world coherent do not.
    """
    if not any(isinstance(doc.data.get(key), dict) for key in ("character_book", "world_book")):
        return None
    try:
        return lorebooks.parse_lorebook(doc.data)
    except lorebooks.LorebookError:
        return None


def _card_name(doc: cards.CardDoc) -> str:
    # The card's own name beats the filename, and an old Tavern card spells it
    # `char_name` — the reader already knows which spelling this file uses.
    return cards.card_name(doc)


def plan(members: list[Member]) -> tuple[list[Item], list[dict]]:
    """Sort every member into something to bring in and a reason not to."""
    items: list[Item] = []
    skipped: list[dict] = []
    for member in members:
        item, reason = classify(member)
        if item is None:
            skipped.append({"path": member.path, "reason": reason or "nothing Kai can read"})
            continue
        items.append(item)
    return items, skipped
