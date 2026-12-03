"""What is this file, and which engine can load it.

Nothing here touches the database or the storage roots: give it a path and it
gives you an answer you can show an admin. That split matters because the rest
of the library (dedup, install status, the move wizard) is bookkeeping, while
*this* is the part that can be wrong in a way a person feels — a GGUF offered to
ComfyUI, a safety classifier offered as a story model, a quant labelled by
guesswork.

So the rule for this module is: read the file, and when the file will not say,
say that instead of guessing. A GGUF header and a safetensors header are both
small, cheap and unambiguous; a `.ckpt` pickle is none of those, and it is
reported as unread rather than dressed up as a checkpoint we inspected.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

# Formats the library recognises. Anything else is "unknown" and stays on disk.
FORMATS: tuple[str, ...] = (
    "gguf",
    "gguf-lora",
    "gguf-vision",
    "embedding",
    "lora",
    "vae",
    "text-encoder",
    "controlnet",
    "diffusion-checkpoint",
    "torch-archive",
    "unknown",
)

# Which engine can actually load each format. Deliberately narrow: the plan is
# explicit that we never imply everything loads everywhere.
ENGINES_BY_FORMAT: dict[str, tuple[str, ...]] = {
    "gguf": ("llamacpp",),
    "gguf-lora": ("llamacpp",),
    "gguf-vision": ("llamacpp",),
    "embedding": ("llamacpp",),
    "lora": ("comfyui",),
    "vae": ("comfyui",),
    "text-encoder": ("comfyui",),
    "controlnet": ("comfyui",),
    "diffusion-checkpoint": ("comfyui",),
    "torch-archive": (),
    "unknown": (),
}

# Extra honesty per format: things an admin must know before offering it.
CAVEATS_BY_FORMAT: dict[str, str] = {
    "gguf-vision": "a vision projector only works alongside the text model it was cut from",
    "gguf-lora": "an adapter: useless on its own, load it over its base model",
    "lora": "an adapter: useless on its own, load it over its base model",
    "vae": "not a model on its own; a decode stage for an image workflow",
    "text-encoder": "not a model on its own; a prompt-encoding stage for an image workflow",
    "controlnet": "not a model on its own; a conditioning stage for an image workflow",
    "torch-archive": "contents were not read: a pickle is only safe to load, not to list",
    "unknown": "unrecognised extension: nothing in Kai will offer this to an engine",
}

# GGUF `general.file_type` ids we can name. Unknown ids come back as `type17`
# rather than being mapped onto the nearest-looking quant.
# Extensions worth opening at all. Kept here rather than in the scanner so the
# Hugging Face file list can mark the same set and the two never disagree about
# what counts as weights.
MODEL_SUFFIXES: frozenset[str] = frozenset(
    {".gguf", ".safetensors", ".ckpt", ".pt", ".pth", ".bin"}
)

GGUF_FILE_TYPES: dict[int, str] = {
    0: "none",
    1: "f32",
    2: "f16",
    3: "bf16",
    8: "q4_0",
    9: "q4_1",
    10: "q5_0",
    11: "q5_1",
    12: "q8_0",
    13: "q8_1",
    14: "q2_k",
    15: "q3_k",
    16: "q4_k",
    17: "q5_k",
    18: "q6_k",
    19: "q2_k_s",
    20: "iq2_xxs",
    21: "iq2_xs",
    22: "q3_k_s",
    23: "iq2_s",
    24: "q4_k_s",
    25: "iq4_nl",
}

# Arches that produce embeddings rather than text. Matched as a prefix because
# forks append their own suffix (`bert`, `nomic-bert-v15`, `jina-bert-v2`).
EMBEDDING_ARCHES: tuple[str, ...] = (
    "bert",
    "bert2",
    "bge",
    "e5",
    "gte",
    "nomic",
    "jina",
    "mxbai",
    "snowflake",
    "qwen3-embed",
)

# Words that mean "someone took the refusals out", and the publishers whose
# whole catalogue is that work. Matched against name tokens, never a substring:
# `llama-3.1-8b-instruct-abliterated` yes, a description that mentions abliteration no.
DECENSOR_METHODS: dict[str, tuple[str, ...]] = {
    "abliterated": ("abliterated", "abliteration"),
    "heretic": ("heretic",),
    "gundalf": ("gundalf", "gundo"),
    "roppo": ("roppo",),
    "dolphin": ("dolphin",),
    "airoboros": ("airoboros",),
    "saman": ("saman",),
    "uncensored": ("uncensored", "unrestricted", "obey"),
}

DECENSOR_PUBLISHERS: tuple[str, ...] = (
    "huihui-ai",
    "nohurry",
    "methexis",
    "cognitivecomputations",
    "undi-removal",
)

# Bases that refuse on their own. A model on one of these with no de-censoring
# evidence is the thing the tier picker must not silently drop.
GUARDED_BASES: tuple[str, ...] = ("llama", "llama3", "gemma", "mistral", "phi", "command")

# Safety classifiers are not story models at all, whatever their GGUF says.
SAFETY_TOKENS: tuple[str, ...] = ("guard", "safety", "protect", "shield", "refusal")

_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_QUANT_IN_NAME = re.compile(r"[-_](i?[qfb][0-9][0-9a-z]*(?:_[0-9a-z]+)*)", re.IGNORECASE)
_MAX_HEADER_BYTES = 64 * 1024 * 1024


class FormatError(ValueError):
    """The file could not be read as the thing its extension claims."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------- readers


def _tokens(*values: str | None) -> list[str]:
    out: list[str] = []
    for value in values:
        if value:
            out.extend(t for t in _TOKEN_SPLIT.split(value.lower()) if t)
    return out


def _need(fh, count: int) -> bytes:
    raw = fh.read(count)
    if len(raw) < count:
        raise FormatError("truncated", "the file ends before its header does")
    return raw


def _rd_string(fh) -> str:
    length = int.from_bytes(_need(fh, 8), "little")
    if length > _MAX_HEADER_BYTES:
        raise FormatError("implausible_header", "a header string is larger than any real one")
    raw = _need(fh, length) if length else b""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FormatError("corrupt", "a header string is not valid utf-8") from exc


_GGUF_SIMPLE = {0: ("B", 1), 1: ("b", 1), 2: ("<H", 2), 3: ("<h", 2), 7: ("?", 1)}
_GGUF_WIDE = {4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def _rd_gguf_value(fh, kind: int):
    if kind in _GGUF_SIMPLE:
        fmt, size = _GGUF_SIMPLE[kind]
        return struct.unpack(fmt, _need(fh, size))[0]
    if kind in _GGUF_WIDE:
        fmt, size = _GGUF_WIDE[kind]
        return struct.unpack(fmt, _need(fh, size))[0]
    if kind == 8:
        return _rd_string(fh)
    if kind == 9:  # array: element type, count, then values
        (elem,) = struct.unpack("<I", _need(fh, 4))
        (count,) = struct.unpack("<Q", _need(fh, 8))
        if count > 1_000_000:
            raise FormatError("implausible_header", "an array claims a million elements")
        return [_rd_gguf_value(fh, elem) for _ in range(count)]
    raise FormatError("gguf_type_unknown", f"value type {kind} is not part of the GGUF spec")


def read_gguf_metadata(path: Path) -> dict:
    """KV metadata from a GGUF header, without loading a single tensor.

    Version 1 is refused rather than parsed: it uses 32-bit string lengths and
    is a llama.cpp artefact from 2023 that no tier we ship comes in.
    """
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise FormatError("not_gguf", "the file does not start with GGUF")
        (version,) = struct.unpack("<I", _need(fh, 4))
        if version == 1:
            raise FormatError("gguf_v1_unsupported", "GGUF v1 headers are not read; convert it first")
        if version not in (2, 3):
            raise FormatError("gguf_version_unknown", f"GGUF version {version} is not understood")
        _n_tensors = struct.unpack("<Q", _need(fh, 8))[0]
        (n_kv,) = struct.unpack("<Q", _need(fh, 8))
        if n_kv > 100_000:
            raise FormatError("implausible_header", f"{n_kv} metadata keys is not a real model")
        meta: dict = {}
        for _ in range(n_kv):
            key = _rd_string(fh)
            (kind,) = struct.unpack("<I", _need(fh, 4))
            meta[key] = _rd_gguf_value(fh, kind)
    return meta


def read_safetensors_header(path: Path) -> tuple[list[str], dict]:
    """Tensor names and `__metadata__` from a safetensors file.

    The whole format is one JSON header behind a length, so this is free — and
    the tensor names are how a LoRA, a VAE and a checkpoint tell each other
    apart when the filename refuses to.
    """
    size = path.stat().st_size
    with open(path, "rb") as fh:
        header_len = int.from_bytes(_need(fh, 8), "little")
    if header_len < 2 or header_len > min(size - 8, _MAX_HEADER_BYTES):
        raise FormatError("implausible_header", "the safetensors header length is not believable")
    with open(path, "rb") as fh:
        fh.read(8)
        blob = _need(fh, header_len)
    try:
        header = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormatError("corrupt", "the safetensors header is not JSON") from exc
    if not isinstance(header, dict):
        raise FormatError("corrupt", "the safetensors header is not an object")
    meta = header.get("__metadata__")
    keys = [k for k in header if k != "__metadata__"]
    return keys, meta if isinstance(meta, dict) else {}


# ------------------------------------------------------------------ inspection


@dataclass
class Inspection:
    """What we know about one file, and how we know it."""

    format: str = "unknown"
    engines: tuple[str, ...] = ()
    display_name: str | None = None
    family: str | None = None
    quant: str | None = None
    inspected: bool = False
    notes: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "format": self.format,
            "engines": list(self.engines),
            "display_name": self.display_name,
            "family": self.family,
            "quant": self.quant,
            "inspected": self.inspected,
            "notes": list(self.notes),
            "meta": self.meta,
        }


def _quant_from_name(stem: str) -> str | None:
    """`model-Q4_K_M.gguf` says its quant louder than the header does.

    The header's `general.file_type` is an enum that forks get wrong more often
    than a filename does, so the name wins and the enum is the fallback.
    """
    match = _QUANT_IN_NAME.search(stem)
    return match.group(1).lower() if match else None


def _classify_gguf(meta: dict, name: str) -> Inspection:
    stem = Path(name).stem
    ins = Inspection(
        display_name=str(meta.get("general.name") or stem),
        family=(str(meta["general.architecture"]) if meta.get("general.architecture") else None),
        inspected=True,
    )
    tokens = _tokens(stem)
    file_type = meta.get("general.file_type")
    ins.quant = _quant_from_name(stem) or (
        GGUF_FILE_TYPES.get(int(file_type), f"type{file_type}")
        if isinstance(file_type, int) and not isinstance(file_type, bool)
        else None
    )

    if "adapter.name" in meta or "adapter.description" in meta or "lora.version" in meta:
        ins.format = "gguf-lora"
    elif "lora" in tokens or "lycoris" in tokens:
        ins.format = "gguf-lora"
        ins.notes.append("named as an adapter; no adapter keys in its header, so the name is all we have")
    elif "mmproj" in tokens or any(k.startswith("clip.vision.") for k in meta):
        ins.format = "gguf-vision"
    elif (ins.family or "").startswith(EMBEDDING_ARCHES) or any(
        t in ("embed", "embedding") for t in tokens
    ):
        ins.format = "embedding"
    else:
        ins.format = "gguf"
    if not meta.get("tokenizer.ggml.model") and ins.format == "gguf":
        ins.notes.append("no tokenizer in the header: it completes text, it cannot hold a chat")
    ins.meta = {
        k: v
        for k, v in meta.items()
        if k.startswith(("general.", "tokenizer.ggml.model", "adapter.", "clip.vision.", "qwen2."))
        and not isinstance(v, list)
    }
    return ins


def _classify_safetensors(keys: list[str], meta: dict, name: str) -> Inspection:
    stem = Path(name).stem
    tokens = _tokens(stem, *sorted(meta.keys()))
    lowered = " ".join(keys).lower()
    ins = Inspection(display_name=meta.get("modelspec.title") or stem, inspected=True)
    if meta.get("ss_network_module") or "lora_down" in lowered or "lora_a" in lowered:
        ins.format = "lora"
        ins.family = meta.get("ss_network_module")
    elif "vae" in tokens or "vae." in lowered:
        ins.format = "vae"
    elif "text_encoder" in tokens or "textencoder" in tokens or "clip" in tokens and "text" in tokens:
        ins.format = "text-encoder"
    elif "controlnet" in tokens or "control_model" in lowered:
        ins.format = "controlnet"
    else:
        ins.format = "diffusion-checkpoint"
    spec = meta.get("modelspec.architecture")
    if spec:
        ins.family = str(spec)
    ins.quant = _quant_from_name(stem)
    ins.meta = {k: v for k, v in meta.items() if k.startswith("modelspec.") or k.startswith("ss_")}
    if not keys:
        ins.notes.append("the header lists no tensors")
    return ins


def inspect_path(path: Path) -> Inspection:
    """Read what a file says it is. Never raises: a scan must not stop at one bad file."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".gguf":
            return _classify_gguf(read_gguf_metadata(path), path.name)
        if suffix == ".safetensors":
            keys, meta = read_safetensors_header(path)
            return _classify_safetensors(keys, meta, path.name)
        if suffix in (".ckpt", ".pt", ".pth", ".bin"):
            ins = Inspection(
                format="torch-archive",
                display_name=path.stem,
                quant=_quant_from_name(path.stem),
            )
            ins.notes.append(CAVEATS_BY_FORMAT["torch-archive"])
            return ins
    except FormatError as exc:
        ins = Inspection(format="unknown", display_name=path.stem)
        ins.notes.append(f"expected {suffix}, but it is not: {exc.message}")
        return ins
    except OSError as exc:
        ins = Inspection(format="unknown", display_name=path.stem)
        ins.notes.append(f"the file could not be opened: {exc.strerror or exc}")
        return ins
    ins = Inspection(format="unknown", display_name=path.stem)
    return ins


def describe(path: Path) -> dict:
    """Inspection plus the engine list and the caveat that goes with it."""
    ins = inspect_path(path)
    out = ins.as_dict()
    out["engines"] = list(ENGINES_BY_FORMAT.get(ins.format, ()))
    caveat = CAVEATS_BY_FORMAT.get(ins.format)
    if caveat and caveat not in out["notes"]:
        out["notes"].append(caveat)
    return out


# ---------------------------------------------------------------- de-censoring


def classify_content(*names: str | None) -> dict:
    """How the refusals came out, or whether they are still in there.

    Every curated tier in Kai is a de-censored variant, so "I could not tell"
    has to be an answer the admin sees rather than a silent miss: a plain
    llama or gemma download will refuse the scenes a story actually asks for,
    and the picker looks broken until someone says why.
    """
    tokens = set(_tokens(*names))
    repos = [n for n in names if n and "/" in n]
    repo_owner = repos[0].split("/")[0].lower() if repos else ""
    methods: list[dict] = []
    for method, words in DECENSOR_METHODS.items():
        for word in words:
            if word in tokens:
                methods.append({"method": method, "evidence": f"the name contains “{word}”"})
                break
    publisher = repo_owner if repo_owner in DECENSOR_PUBLISHERS else None
    if publisher:
        methods.append(
            {"method": "publisher", "evidence": f"{publisher} publishes de-censored builds"}
        )

    safety = sorted(t for t in tokens if t in SAFETY_TOKENS)
    joined = " ".join(n.lower() for n in names if n)
    guarded = not methods and any(
        re.search(rf"(^|[^a-z]){re.escape(base)}([^a-z0-9]|$)", joined) for base in GUARDED_BASES
    )
    reason = None
    if safety:
        reason = "this is a safety classifier, not a model you can tell a story with"
    elif guarded:
        reason = (
            "no de-censoring detected on a guarded base model: it will refuse scenes it "
            "should play, which is why it is not offered in the tier picker"
        )
    return {
        "decensor": methods,
        "publisher": publisher,
        "safety_filter": bool(safety),
        "guarded_base": guarded,
        "reason": reason,
    }


def verified_tier(repo: str | None, filename: str | None = None) -> str | None:
    """Which curated tier this exact download is, if it is one of ours.

    Matching the repo *and* the file, because a tier's promise is about a
    specific quantisation: the badge means "this is the file the tier was
    measured on", not "this repo is nice".
    """
    from app.ai import tiers as tier_data

    if not repo:
        return None
    wanted = str(repo).strip().lower()
    candidates: list[tuple[str, str | None, str | None]] = [
        (t["id"], t["model"].get("hf_repo"), t["model"].get("hf_file")) for t in tier_data.TIERS
    ]
    for entry in (tier_data.EMBEDDING_MODEL, tier_data.EMBEDDING_MODEL.get("alt") or {}):
        if entry:
            candidates.append(("embedding", entry.get("hf_repo"), entry.get("hf_file")))
    for tier_id, tier_repo, tier_file in candidates:
        if tier_repo and str(tier_repo).strip().lower() == wanted:
            if not filename or not tier_file or str(tier_file).lower() == str(filename).lower():
                return tier_id
    return None
