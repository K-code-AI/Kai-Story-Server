"""Model library API — what is on disk, what it is, and which engine can run it.

Admin-only: this is the machine's filesystem, not a player-facing catalogue.
Every response carries what the file itself said plus the caveats that go with
it, because the useful question in the admin UI is not "is there a model here"
but "can I offer this one to a story, and why not".
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field
from starlette.requests import Request

from app.auth.deps import AdminUser, Db
from app.library import catalogue, formats

router = APIRouter(prefix="/library", tags=["library"])


class ScanIn(BaseModel):
    root: str = Field(default="models", pattern="^(data|models|comfyui)$")


class PlaceIn(BaseModel):
    root: str = Field(pattern="^(data|models|comfyui)$")
    path: str = Field(min_length=1, max_length=400)


class PreviewIn(BaseModel):
    path: str = Field(min_length=1, max_length=600)


@router.get("/assets")
def get_assets(
    request: Request, db: Db, admin: AdminUser, fmt: str | None = None, engine: str | None = None
) -> dict:
    """Catalogued models, each with its locations and whether they still exist."""
    return {
        "assets": catalogue.list_assets(db, request.app.state.storage_roots, fmt=fmt, engine=engine)
    }


@router.get("/assets/{asset_id}")
def get_asset(request: Request, db: Db, admin: AdminUser, asset_id: int) -> dict:
    roots = request.app.state.storage_roots
    return {"asset": catalogue.asset_out(catalogue.get_asset(db, asset_id), roots)}


@router.get("/report")
def get_report(request: Request, db: Db, admin: AdminUser) -> dict:
    """Totals, plus the short list of things that need a human decision."""
    return catalogue.report(db, request.app.state.storage_roots)


@router.post("/scan")
def run_scan(request: Request, db: Db, admin: AdminUser, body: ScanIn) -> dict:
    """Walk a root and catalogue what is new. Safe to run twice; safe to run first."""
    return catalogue.scan(db, request.app.state.storage_roots, body.root)


@router.post("/preview")
def preview(request: Request, admin: AdminUser, body: PreviewIn) -> dict:
    """Say what an arbitrary file is without adding it to anything.

    Reads the header and nothing else: an admin pointing at a directory on a
    second drive gets a real answer before deciding to move 12 GB around.
    """
    path = Path(body.path)
    if not path.is_file():
        # Same shape as a real answer: a caller should not have to special-case
        # the response of a typo.
        return {
            "path": str(path),
            "format": "unknown",
            "engines": [],
            "quant": None,
            "inspected": False,
            "notes": ["there is no file at that path"],
            "meta": {},
            "size_bytes": 0,
        }
    out = formats.describe(path)
    out["path"] = str(path)
    out["size_bytes"] = path.stat().st_size
    out["content"] = formats.classify_content(path.name)
    return out


@router.post("/assets/{asset_id}/place")
def place_asset(request: Request, db: Db, admin: AdminUser, asset_id: int, body: PlaceIn) -> dict:
    """Put known content at another path by linking it — no second download."""
    roots = request.app.state.storage_roots
    asset = catalogue.get_asset(db, asset_id)
    row, method = catalogue.place(db, roots, asset, body.root, body.path)
    return {"file": catalogue.file_out(row, roots), "method": method}


@router.delete("/assets/{asset_id}")
def delete_asset(
    request: Request, db: Db, admin: AdminUser, asset_id: int, delete_files: bool = False
) -> dict:
    """Forget a catalogue entry; `delete_files=true` takes the bytes too."""
    roots = request.app.state.storage_roots
    asset = catalogue.get_asset(db, asset_id)
    return catalogue.remove(db, roots, asset, delete_files=delete_files)
