"""Chunk-level PNG read/write — enough of ISO 15948 to carry a card.

Cards live in `tEXt` chunks, so this module does three things and nothing
else: walk a PNG's chunks with real CRC validation, read a keyword, and write
one back in place. It is deliberately not an image library — no decoding, no
recompression. A card import that re-encoded the picture would quietly
degrade somebody's art, and "your portrait came back blurrier" is not a bug a
user can forgive or we can even see.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from dataclasses import dataclass

SIGNATURE = b"\x89PNG\r\n\x1a\n"

# A card is metadata, not a video. These ceilings exist because the file is
# someone else's bytes: refuse the absurd before it costs us memory.
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_CHUNK_BYTES = 24 * 1024 * 1024

_KEYWORD_RE = re.compile(rb"^[!-~]{1,79}$")  # printable latin-1, PNG's own limit


class PngError(Exception):
    """Refuse a file, with a code the API can pass through."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class Chunk:
    type: str
    data: bytes

    @property
    def is_text(self) -> bool:
        return self.type == "tEXt"


def is_png(data: bytes) -> bool:
    return data[:8] == SIGNATURE


def encode_chunk(type_: str, payload: bytes) -> bytes:
    body = type_.encode("latin-1") + payload
    return (
        len(payload).to_bytes(4, "big")
        + body
        + zlib.crc32(body).to_bytes(4, "big")
    )


def chunks(data: bytes) -> list[Chunk]:
    """Every chunk in file order, CRC-checked. Raises rather than guessing."""
    if len(data) > MAX_FILE_BYTES:
        raise PngError("file_too_large", f"PNG is larger than {MAX_FILE_BYTES} bytes")
    if not is_png(data):
        raise PngError("not_a_png", "This is not a PNG file")

    out: list[Chunk] = []
    pos = len(SIGNATURE)
    index = 0
    while pos < len(data):
        if pos + 8 > len(data):
            raise PngError("truncated_png", f"Chunk header cut off at chunk {index}")
        length = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8].decode("latin-1")
        if length > MAX_CHUNK_BYTES:
            raise PngError("chunk_too_large", f"Chunk '{ctype}' is {length} bytes")
        end = pos + 8 + length + 4
        if end > len(data):
            raise PngError("truncated_png", f"Chunk '{ctype}' claims {length} bytes, file ends first")
        payload = data[pos + 8 : pos + 8 + length]
        crc = int.from_bytes(data[pos + 8 + length : end], "big")
        if crc != zlib.crc32(data[pos + 4 : pos + 8 + length]):
            raise PngError("bad_crc", f"CRC mismatch in chunk '{ctype}'")
        out.append(Chunk(ctype, payload))
        pos = end
        index += 1
        if ctype == "IEND":
            break
    if not out or out[-1].type != "IEND":
        raise PngError("truncated_png", "PNG has no IEND chunk")
    return out


def split_text(payload: bytes) -> tuple[str, bytes]:
    """tEXt payload → (keyword, value). Raises when the separator is missing."""
    keyword, sep, value = payload.partition(b"\x00")
    if not sep or not _KEYWORD_RE.match(keyword):
        raise PngError("bad_text_chunk", "Malformed tEXt chunk")
    return keyword.decode("latin-1"), value


def find_text(data: bytes, keyword: str) -> bytes | None:
    """Value of the first tEXt chunk with this keyword, or None."""
    target = keyword.encode("latin-1")
    for chunk in chunks(data):
        if not chunk.is_text:
            continue
        try:
            key, value = split_text(chunk.data)
        except PngError:
            continue  # one junk sidecar does not invalidate the card
        if key.encode("latin-1") == target:
            return value
    return None


def text_entries(data: bytes) -> dict[str, bytes]:
    """Every tEXt keyword in the file. Later duplicates win, as readers do."""
    entries: dict[str, bytes] = {}
    for chunk in data_chunks_text(data):
        entries[chunk[0]] = chunk[1]
    return entries


def data_chunks_text(data: bytes) -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    for chunk in chunks(data):
        if not chunk.is_text:
            continue
        try:
            out.append(split_text(chunk.data))
        except PngError:
            continue
    return out


def set_text(data: bytes, keyword: str, value: bytes | None) -> bytes:
    """Write (or, with value=None, remove) one tEXt keyword.

    Everything else is copied byte for byte, and the new chunk goes just
    before IEND: after the image data, so decoders that stop at PLTE or IDAT
    never see it, and in one predictable place so a card can be re-written
    without accumulating copies of itself on every save.
    """
    if not _KEYWORD_RE.match(keyword.encode("latin-1")):
        raise PngError("bad_keyword", f"Invalid tEXt keyword '{keyword}'")
    if value is not None and len(value) > MAX_CHUNK_BYTES:
        raise PngError("payload_too_large", "Card data is too large for one tEXt chunk")

    target = keyword.encode("latin-1")
    kept: list[bytes] = []
    for chunk in chunks(data):
        if chunk.is_text:
            try:
                key, _ = split_text(chunk.data)
            except PngError:
                kept.append(encode_chunk(chunk.type, chunk.data))
                continue
            if key.encode("latin-1") == target:
                continue  # drop the old copy; we write exactly one
        kept.append(encode_chunk(chunk.type, chunk.data))

    body = b"".join(kept[:-1])  # everything but IEND
    if value is not None:
        payload = target + b"\x00" + value
        return SIGNATURE + body + encode_chunk("tEXt", payload) + kept[-1]
    return SIGNATURE + body + kept[-1]


def blank_png(seed: str = "kai", size: int = 512) -> bytes:
    """A deterministic flat image, for exports of characters with no art.

    A card is supposed to be a PNG you can look at. Generating one here keeps
    export working without an image dependency and without pretending a JSON
    blob is a picture.
    """
    hue = hashlib.sha256(seed.encode("utf-8")).digest()
    top = (hue[0], hue[1], hue[2])
    bottom = (hue[3], hue[4], hue[5])
    rows = bytearray()
    for y in range(size):
        t = y / max(1, size - 1)
        pixel = bytes(
            int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)
        )
        rows.append(0)  # filter type: none
        rows.extend(pixel * size)
    return (
        SIGNATURE
        + encode_chunk("IHDR", size.to_bytes(4, "big") + size.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0]))
        + encode_chunk("IDAT", zlib.compress(bytes(rows), 6))
        + encode_chunk("IEND", b"")
    )
