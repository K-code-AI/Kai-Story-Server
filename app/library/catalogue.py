"""Rows for the model library: one per distinct content, one per location.

Two tables because those two things come apart in practice. A 12 GB GGUF that
the wizard downloaded and a ComfyUI folder that needs the same weights should
occupy the disk once and the admin's attention once; a model root that moves to
a second drive should not duplicate anything either. So `ModelAsset` is the
content (keyed by sha256, described by its own header) and `ModelFile` is a
place it happens to live, always as a `<root>:<relative>` ref.

Nothing here copies unless it has to. `place()` links, and only falls back to a
copy when the two locations are on different filesystems — and it says which one
it did, because "hardlinked" and "copied 12 GB" are very different things to
notice an hour later.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ApiError, conflict, not_found
from app.db.models import ModelAsset, ModelFile
from app.library import formats
from app.storage.roots import ROOT_NAMES, StorageError, StorageRoots

SCAN_SUFFIXES: frozenset[str] = frozenset(
    {".gguf", ".safetensors", ".ckpt", ".pt", ".pth", ".bin"}
)
_CHUNK = 1 << 20


def checksum_of(path: Path, chunk: int = _CHUNK) -> str:
    """Streaming sha256: a 40 GB file must not become a 40 GB read into RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _locate(roots: StorageRoots, absolute: Path) -> tuple[str, str]:
    """Which root holds this path, as `(root, ref)`.

    Checked against every root rather than the one the caller mentioned: during
    a scan of `models` a symlink may well land in `data`, and a ref that lies
    about where the bytes are is worse than refusing the file.
    """
    last: StorageError | None = None
    for name in ROOT_NAMES:
        try:
            return name, roots.relativize(name, absolute)
        except StorageError as exc:
            last = exc
    raise ApiError(
        "outside_roots",
        f"{absolute} is not inside any storage root, so Kai cannot refer to it later"
        + (f" ({last.message})" if last else ""),
        400,
    )


def _new_asset(
    path: Path, digest: str, source_repo: str | None, described: dict[str, Any]
) -> ModelAsset:
    content = formats.classify_content(path.name, source_repo)
    return ModelAsset(
        checksum=digest,
        format=described["format"],
        engines=described["engines"],
        display_name=described["display_name"],
        family=described["family"],
        quant=described["quant"],
        size_bytes=path.stat().st_size,
        inspected=described["inspected"],
        notes=described["notes"],
        meta=described["meta"],
        decensor=content["decensor"],
        publisher=content["publisher"],
        safety_filter=content["safety_filter"],
        guarded_base=content["guarded_base"],
        refusal_risk_note=content["reason"],
        tier=formats.verified_tier(source_repo, path.name),
    )


def register_path(
    db: Session,
    roots: StorageRoots,
    absolute: Path,
    *,
    origin: str = "scan",
    source_repo: str | None = None,
    source_revision: str | None = None,
    source_file: str | None = None,
) -> tuple[ModelAsset, str]:
    """Add a file to the catalogue. Returns the asset and what happened.

    `known`     this exact path is already catalogued and unchanged
    `created`   new content: a new asset, described from its header
    `linked`    content we already had under another path
    `changed`   this path holds different bytes than the last time we looked

    `changed` is the one worth having: a file swapped in place (a re-download
    that did not clean up, someone overwriting a quant) must not keep pointing
    at the old asset, or every later judgement about it is a lie.
    """
    absolute = Path(absolute)
    if not absolute.is_file():
        raise not_found("file_not_found", f"There is no file at {absolute}")
    root, ref = _locate(roots, absolute.resolve())
    digest = checksum_of(absolute)

    known = db.scalar(select(ModelFile).where(ModelFile.ref == ref))
    if known is not None:
        if known.asset_id and known.asset.checksum == digest:
            return known.asset, "known"
        asset = db.scalar(select(ModelAsset).where(ModelAsset.checksum == digest))
        if asset is None:
            asset = _new_asset(absolute, digest, source_repo, formats.describe(absolute))
            db.add(asset)
        # Set the relationship, not the bare key: the old asset's loaded
        # collection would otherwise still hold this row and delete-orphan it.
        previous = known.asset
        known.asset = asset
        db.commit()
        if previous is not None and previous is not asset and not previous.files:
            # Nothing on disk holds that content any more. Keeping its row
            # would leave a description of a model nobody can load, counted in
            # the totals and forever on the "needs a decision" list.
            db.delete(previous)
        db.commit()
        db.refresh(asset)
        return asset, "changed"

    asset = db.scalar(select(ModelAsset).where(ModelAsset.checksum == digest))
    action = "linked"
    if asset is None:
        asset = _new_asset(absolute, digest, source_repo, formats.describe(absolute))
        db.add(asset)
        action = "created"
    # A new asset has no id until its INSERT does; the location row needs one.
    db.flush()
    db.add(
        ModelFile(
            asset_id=asset.id,
            ref=ref,
            root=root,
            origin=origin,
            source_repo=source_repo,
            source_revision=source_revision,
            source_file=source_file,
        )
    )
    db.commit()
    db.refresh(asset)
    return asset, action


def home_file(roots: StorageRoots, asset: ModelAsset) -> ModelFile | None:
    """The first recorded location whose bytes are actually there."""
    for row in sorted(asset.files, key=lambda f: f.id):
        try:
            if roots.resolve(row.ref).is_file():
                return row
        except StorageError:
            continue
    return None


def place(
    db: Session,
    roots: StorageRoots,
    asset: ModelAsset,
    root: str,
    rel_path: str,
    *,
    source_repo: str | None = None,
) -> tuple[ModelFile, str]:
    """Put known content somewhere else, by linking it rather than copying it.

    This is what stops the same weights being downloaded per engine. A copy is
    only made when the filesystem refuses the link — and the caller is told
    which happened, because the disk cost differs by gigabytes.
    """
    source = home_file(roots, asset)
    if source is None:
        raise conflict(
            "no_copy_available",
            f"None of the {len(asset.files)} recorded locations of this model hold its bytes",
        )
    source_path = roots.resolve(source.ref)
    dest = roots.resolve(f"{root}:{rel_path}")
    if dest.exists():
        raise conflict("path_taken", f"{root}:{rel_path} already exists; nothing was overwritten")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source_path, dest)
        method = "hardlink"
    except OSError:
        shutil.copy2(source_path, dest)
        method = "copy"
    register_path(db, roots, dest, origin="import", source_repo=source_repo)
    row = db.scalar(select(ModelFile).where(ModelFile.ref == f"{root}:{rel_path}"))
    if row is None:  # only a bug or a concurrent delete gets here
        raise conflict("place_failed", f"{root}:{rel_path} was written but not catalogued")
    return row, method


def scan(
    db: Session, roots: StorageRoots, root: str = "models"
) -> dict[str, Any]:
    """Catalogue every model-shaped file under a root. Idempotent by design.

    A bad file is reported and skipped: one truncated download must not cost an
    admin the whole library listing, and it must not stop the scan before the
    files after it get looked at. `unreadable` is for files the OS refused; a
    file whose header Kai cannot interpret is still catalogued, as `unknown`,
    because it exists and is taking up space either way.
    """
    out: dict[str, Any] = {
        "root": root,
        "seen": 0,
        "created": [],
        "linked": [],
        "changed": [],
        "known": 0,
        "unreadable": [],
    }
    base = roots.root_path(root)
    if not base.exists():
        out["missing_root"] = str(base)
        return out
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if path.name.startswith("."):
            continue
        out["seen"] += 1
        rel = path.relative_to(base).as_posix()
        try:
            asset, action = register_path(db, roots, path, origin="scan")
        except Exception as exc:  # a scan reports, it does not abort
            out["unreadable"].append({"path": rel, "error": str(exc)})
            continue
        if action == "known":
            out["known"] += 1
        else:
            out[action].append({"id": asset.id, "ref": f"{root}:{rel}"})
    return out


def file_out(row: ModelFile, roots: StorageRoots) -> dict[str, Any]:
    try:
        path = roots.resolve(row.ref)
        present = path.is_file()
        error = None
    except StorageError as exc:
        present = False
        error = exc.message
    return {
        "ref": row.ref,
        "root": row.root,
        "origin": row.origin,
        "source_repo": row.source_repo,
        "source_revision": row.source_revision,
        "source_file": row.source_file,
        "present": present,
        "error": error,
    }


def asset_out(asset: ModelAsset, roots: StorageRoots) -> dict[str, Any]:
    files = [file_out(f, roots) for f in sorted(asset.files, key=lambda f: f.id)]
    return {
        "id": asset.id,
        "checksum": asset.checksum,
        "format": asset.format,
        "engines": list(asset.engines or []),
        "display_name": asset.display_name,
        "family": asset.family,
        "quant": asset.quant,
        "size_bytes": asset.size_bytes,
        "inspected": asset.inspected,
        "notes": list(asset.notes or []),
        "meta": dict(asset.meta or {}),
        "decensor": list(asset.decensor or []),
        "publisher": asset.publisher,
        "safety_filter": asset.safety_filter,
        "guarded_base": asset.guarded_base,
        "refusal_risk_note": asset.refusal_risk_note,
        "tier": asset.tier,
        "locations": files,
        "missing_everywhere": not any(f["present"] for f in files),
    }


def list_assets(
    db: Session, roots: StorageRoots, *, fmt: str | None = None, engine: str | None = None
) -> list[dict[str, Any]]:
    # Filtered in Python: `engines` is a JSON list and one person's library is
    # hundreds of rows, so an index here would cost more than it saves.
    # `engine="none"` is the useful opposite of a name — the shelf of things
    # nothing can load is the one an admin needs when disk runs short.
    stmt = select(ModelAsset).order_by(ModelAsset.display_name, ModelAsset.id)
    rows = list(db.scalars(stmt))
    out = []
    for asset in rows:
        engines = list(asset.engines or [])
        if fmt and asset.format != fmt:
            continue
        if engine == "none":
            if engines:
                continue
        elif engine and engine not in engines:
            continue
        out.append(asset_out(asset, roots))
    return out


def get_asset(db: Session, asset_id: int) -> ModelAsset:
    asset = db.get(ModelAsset, asset_id)
    if asset is None:
        raise not_found("asset_not_found", "No such model in the catalogue")
    return asset


def remove(
    db: Session, roots: StorageRoots, asset: ModelAsset, *, delete_files: bool = False
) -> dict[str, Any]:
    """Forget an asset; with `delete_files`, take the bytes with it.

    Bytes go first and the row follows. If a file cannot be unlinked its row is
    kept and the asset survives with it, so the library still shows a model
    nobody can load rather than quietly orphaning 12 GB under a path nothing
    mentions any more.
    """
    asset_id = asset.id
    rows = list(asset.files)
    left: list[str] = []
    unresolvable: list[str] = []
    keep: list[ModelFile] = []
    removed = 0
    for row in rows:
        try:
            path = roots.resolve(row.ref)
        except StorageError as exc:
            # Nothing to unlink; the row is a broken pointer and goes with the asset.
            unresolvable.append(f"{row.ref} ({exc.message})")
            continue
        if not delete_files:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            left.append(f"{row.ref} ({exc.strerror or exc})")
            keep.append(row)
            continue
        removed += 1
    if keep:
        for row in rows:
            if row not in keep:
                db.delete(row)
    else:
        db.delete(asset)
    db.commit()
    return {
        "id": asset_id,
        "files_removed": removed,
        "files_left": left,
        "unresolvable": unresolvable,
    }


def report(db: Session, roots: StorageRoots) -> dict[str, Any]:
    """Library totals for the admin page, plus everything that needs a decision."""
    assets = list(db.scalars(select(ModelAsset)))
    by_format: dict[str, int] = {}
    by_engine: dict[str, int] = {}
    attention: list[dict[str, Any]] = []
    total_bytes = 0
    for asset in assets:
        by_format[asset.format] = by_format.get(asset.format, 0) + 1
        for engine in asset.engines or []:
            by_engine[engine] = by_engine.get(engine, 0) + 1
        total_bytes += int(asset.size_bytes or 0)
        why = []
        if asset.guarded_base:
            why.append("guarded base with no de-censoring detected")
        if asset.safety_filter:
            why.append("safety classifier, not a usable story model")
        if not asset.inspected:
            why.append("contents were never read")
        if asset.format == "unknown":
            why.append("unrecognised file")
        out = asset_out(asset, roots)
        if out["missing_everywhere"]:
            why.append("no recorded location holds its bytes")
        if why:
            attention.append({"id": asset.id, "name": asset.display_name, "why": why})
    return {
        "assets": len(assets),
        "distinct_bytes": total_bytes,
        "by_format": by_format,
        "by_engine": by_engine,
        "attention": sorted(attention, key=lambda a: a["id"]),
        "roots": {name: roots.disk_info(name) for name in ROOT_NAMES},
    }
