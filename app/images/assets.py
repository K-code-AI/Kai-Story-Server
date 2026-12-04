"""What the picture engine can see, next to what the library knows is there.

Two true lists that disagree in ordinary ways. ComfyUI only reads its own
folders, so a checkpoint that cost 2 GB and landed under `models:` is invisible
to it — not broken, just somewhere the engine will not look. And a file the
engine happily lists may never have been catalogued, which means Kai knows its
name but not its licence, its checksum or that the same bytes are already on
another drive.

A folder listing per side would leave the matching to the person reading it, so
this module does the matching and names the one action that closes each gap:
link it into the engine's folder (hardlinked, not copied — the bytes are
already paid for), fetch the missing kind from upstream, or scan the library so
what the engine sees gets a record.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ApiError, not_found
from app.db.models import ModelAsset
from app.library import catalogue
from app.library.formats import CAVEATS_BY_FORMAT
from app.runtime.comfyui import ComfyError
from app.storage.roots import StorageRoots

#: The engine root is not a preference. ComfyUI looks in its own folders and
#: nowhere else, so an asset that lives only under `models:` cannot be drawn
#: with until it is linked over.
ENGINE_ROOT = "comfyui"

#: kind → the catalogue format that says what the bytes are, the folder the
#: engine reads, and the nodes that name those files back to us.
KINDS: dict[str, dict[str, Any]] = {
    "checkpoint": {
        "label": "Checkpoints",
        "format": "diffusion-checkpoint",
        "folder": "models/checkpoints",
        "loaders": (("CheckpointLoaderSimple", "ckpt_name"), ("CheckpointLoader", "ckpt_name")),
        "note": "the model a picture is actually drawn from",
    },
    "lora": {
        "label": "LoRAs",
        "format": "lora",
        "folder": "models/loras",
        "loaders": (("LoraLoader", "lora_name"), ("LoraLoaderModelOnly", "lora_name")),
        "note": "an adapter: only useful over the checkpoint it was trained for",
    },
    "vae": {
        "label": "VAEs",
        "format": "vae",
        "folder": "models/vae",
        "loaders": (("VAELoader", "vae_name"),),
        "note": "the decode stage; a wrong one shifts every colour in the picture",
    },
    "controlnet": {
        "label": "ControlNets",
        "format": "controlnet",
        "folder": "models/controlnet",
        "loaders": (("ControlNetLoader", "control_net_name"),),
        "note": "a conditioning stage: it needs a workflow that has the node for it",
    },
}

#: A `.ckpt` is a pickle. It is listed here because it is taking up space and
#: because an admin deciding what to delete needs to see it, not because
#: anything should load it blind.
UNPICKABLE_FORMAT = "torch-archive"


def spec(kind: str) -> dict[str, Any]:
    found = KINDS.get(kind)
    if found is None:
        known = ", ".join(KINDS)
        raise ApiError("unknown_asset_kind", f"Kai knows {known} — not “{kind}”.", 400)
    return found


def folder_for(kind: str) -> str:
    """Where a file of this kind has to be for the engine to find it."""
    return str(spec(kind)["folder"])


def overview(db: Session, roots: StorageRoots, client: Any) -> dict[str, Any]:
    """One page's worth: per kind, what the engine can load and what we hold.

    An engine that is switched off still gets a page. The library side is true
    whether or not ComfyUI is answering, and "your two LoRAs are in a folder the
    engine will not look in" is worth reading while the engine is off — it is
    the reason the next render will fail.
    """
    connected = True
    engine_error: str | None = None
    info: dict[str, Any] = {}
    try:
        info = client.object_info()
    except ComfyError as exc:
        connected = False
        engine_error = exc.message
    except Exception as exc:  # an engine that cannot even be described
        connected = False
        engine_error = f"{type(exc).__name__}: {exc}"

    kinds = []
    for kind, item in KINDS.items():
        names, read_from = _names(info, item["loaders"]) if connected else ([], None)
        kinds.append(_one(kind, item, names, read_from, _held(db, roots, item["format"])))
    return {
        "connected": connected,
        "error": engine_error,
        "engine_root": ENGINE_ROOT,
        "kinds": kinds,
        "unpickable": _unpickable(db, roots),
    }


def _names(info: dict[str, Any], loaders: tuple[tuple[str, str], ...]) -> tuple[list[str], str | None]:
    from app.runtime.comfyui import ComfyClient

    return ComfyClient.combo(info, loaders)


def _one(
    kind: str,
    item: dict[str, Any],
    visible: list[str],
    read_from: str | None,
    held: list[dict[str, Any]],
) -> dict[str, Any]:
    """Line the two lists up by the name the engine would use."""

    wanted = {name.strip().lower(): name.strip() for name in visible if name}
    folder = str(item["folder"])
    for asset in held:
        engine_copy = next(
            (loc for loc in asset["locations"] if _under(loc, folder)),
            None,
        )
        asset["in_engine_folder"] = engine_copy is not None
        asset["matched_name"] = _match(engine_copy["rel"], folder, wanted) if engine_copy else None
        asset["visible"] = asset["matched_name"] is not None
        asset["linkable"] = not asset["in_engine_folder"] and any(
            loc["present"] for loc in asset["locations"]
        )
    matched = {asset["matched_name"].lower() for asset in held if asset["matched_name"]}
    return {
        "kind": kind,
        "label": item["label"],
        "folder": folder,
        "note": item["note"],
        "caveat": CAVEATS_BY_FORMAT.get(item["format"]),
        "visible": visible,
        "visible_count": len(visible),
        "read_from": read_from,
        "held": held,
        # The engine lists a file the library never recorded: it exists, it is
        # being drawn with, and nobody has its checksum or licence.
        "uncatalogued": [name for name in visible if name.lower() not in matched],
        # Catalogued and in the right folder but not offered by the loader —
        # usually an extension the engine will not open.
        "unopened": [
            asset["display_name"]
            for asset in held
            if asset["in_engine_folder"] and not asset["visible"]
        ],
    }


def _held(db: Session, roots: StorageRoots, fmt: str) -> list[dict[str, Any]]:
    rows = list(db.scalars(select(ModelAsset).where(ModelAsset.format == fmt).order_by(ModelAsset.display_name)))
    out = []
    for asset in rows:
        data = catalogue.asset_out(asset, roots)
        out.append(
            {
                "id": data["id"],
                "display_name": data["display_name"],
                "format": data["format"],
                "size_bytes": data["size_bytes"],
                "source_repo": data["meta"].get("source_repo") if isinstance(data["meta"], dict) else None,
                "locations": [
                    {**loc, "rel": _rel_of(loc["ref"], None)} for loc in data["locations"]
                ],
                "missing_everywhere": data["missing_everywhere"],
            }
        )
    return out


def _unpickable(db: Session, roots: StorageRoots) -> list[dict[str, Any]]:
    """`.ckpt` pickles on disk: shown, never loaded, and said out loud."""
    return [
        {
            "id": data["id"],
            "display_name": data["display_name"],
            "size_bytes": data["size_bytes"],
            "locations": [loc["ref"] for loc in data["locations"]],
        }
        for data in catalogue.list_assets(db, roots, fmt=UNPICKABLE_FORMAT)
    ]


def link(
    db: Session, roots: StorageRoots, client: Any, asset_id: int, kind: str
) -> dict[str, Any]:
    """Put known bytes where this engine can see them, without a second copy.

    Hardlinked when the filesystem allows it and the caller is told which
    happened, because "linked" and "copied" differ by gigabytes of disk. After
    the write the engine is asked again rather than assumed: a folder ComfyUI
    read at startup may need its restart, and a page that promised it was ready
    would send somebody into a render that fails.
    """
    item = spec(kind)
    asset = db.get(ModelAsset, asset_id)
    if asset is None:
        raise not_found("asset_not_found", f"No model asset {asset_id} is catalogued")
    name = _best_name(asset, roots)
    rel = f"{item['folder']}/{name}"
    row, method = catalogue.place(db, roots, asset, ENGINE_ROOT, rel)
    db.commit()
    names, _ = _names(_safe_info(client), item["loaders"])
    wanted = {n.strip().lower(): n.strip() for n in names if n}
    # The same matching rule the page uses, so "linked and visible" means the
    # same thing in both places even when the engine offers a subfolder path.
    hit = _match(f"{ENGINE_ROOT}:{rel}", str(item["folder"]), wanted)
    return {
        "linked": row.ref,
        "method": method,
        "visible": hit is not None,
        "as": hit,
        "visible_count": len(names),
        "note": (
            None
            if hit
            else "the file is in the folder; this engine has not offered it yet — "
            "a ComfyUI restart re-reads its folders"
        ),
    }


def _safe_info(client: Any) -> dict[str, Any]:
    try:
        return client.object_info(refresh=True)
    except Exception:  # a link already made is not lost because the probe failed
        return {}


def _best_name(asset: ModelAsset, roots: StorageRoots) -> str:
    """The file name to use in the engine folder: the one on disk if we have it.

    A catalogued asset can be known from several places, and the name it was
    fetched under is the one a saved workflow will ask for. Falling back to the
    checksum keeps a nameless import nameable instead of anonymous.
    """
    for row in sorted(asset.files, key=lambda f: f.id):
        try:
            path = roots.resolve(row.ref)
        except Exception:  # a location on a drive that is not mounted
            continue
        if path.is_file():
            return path.name
    return f"{asset.display_name or f'asset-{asset.id}'}.safetensors"


def _rel_of(ref: str, folder: str | None) -> str:
    rel = ref.split(":", 1)[1] if ":" in ref else ref
    if folder and rel.startswith(folder + "/"):
        return rel[len(folder) + 1 :]
    return rel


def _under(loc: dict[str, Any], folder: str) -> bool:
    return loc["root"] == ENGINE_ROOT and _rel_of(loc["ref"], None).startswith(folder + "/")


def _match(rel: str, folder: str, wanted: dict[str, str]) -> str | None:
    """The engine's own name for this file, or None.

    The combo box reports `sub/thing.safetensors` for a subfolder and plain
    `thing.safetensors` for the root; a person who filed a LoRA under a style
    folder should not be told the engine cannot see it because the path shape
    differed by a directory. Matching on the file name alone is enough here
    because the folder is already fixed — inside `models/loras`, a name is
    unique or ComfyUI itself would not know which to offer.
    """
    inside = _rel_of(rel, folder)
    if inside.lower() in wanted:
        return wanted[inside.lower()]
    base = inside.rsplit("/", 1)[-1].lower()
    for name, original in wanted.items():
        if name.rsplit("/", 1)[-1] == base:
            return original
    return None
