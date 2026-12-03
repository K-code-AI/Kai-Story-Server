"""Tiny writers for model headers, so tests can make files that say things.

A GGUF's identity lives entirely in its header KV pairs and a safetensors' in
its tensor names, so a test can build a file that is *really* a LoRA or *really*
an embedding model in a few dozen bytes. Carrying multi-gigabyte fixtures would
make a wrong identification invisible; these make it a failed assertion.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _v(kind: int, value) -> bytes:
    if kind == 8:
        return _s(value)
    if kind == 4:
        return struct.pack("<I", value)
    if kind == 6:
        return struct.pack("<f", value)
    if kind == 7:
        return struct.pack("<?", value)
    if kind == 9:
        out = struct.pack("<I", 8) + struct.pack("<Q", len(value))
        return out + b"".join(_s(item) for item in value)
    raise AssertionError(f"the test writer has no case for GGUF type {kind}")


def gguf_bytes(pairs: list[tuple[str, int, object]], version: int = 3) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", version) + struct.pack("<Q", 0) + struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        out += _s(key) + struct.pack("<I", kind) + _v(kind, value)
    return bytes(out) + b"\x00" * 8


def write_gguf(
    directory: Path, name: str, pairs: list[tuple[str, int, object]], version: int = 3
) -> Path:
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gguf_bytes(pairs, version))
    return path


def write_safetensors(
    directory: Path, name: str, keys: list[str], meta: dict | None = None
) -> Path:
    header: dict = {k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    if meta:
        header["__metadata__"] = meta
    blob = json.dumps(header).encode("utf-8")
    body = blob if len(blob) % 8 == 0 else blob + b" " * (8 - len(blob) % 8)
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(body)) + body + b"\x00" * 2)
    return path
