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
from app.core.errors import ApiError
from app.library import catalogue, formats, huggingface

router = APIRouter(prefix="/library", tags=["library"])

# What an upstream "no" looks like to the browser. A gated repo is not our
# failure and not the admin's either, so it gets its own status instead of a
# generic 500 that reads like a bug.
_HF_STATUS = {
    "hf_not_found": 404,
    "hf_file_not_found": 404,
    "hf_gated": 403,
    "hf_unavailable": 502,
    "hf_error": 502,
    "hf_bad_response": 502,
}


def _hf(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except huggingface.HfError as exc:
        raise ApiError(exc.code, exc.message, _HF_STATUS.get(exc.code, 502)) from exc


class ScanIn(BaseModel):
    root: str = Field(default="models", pattern="^(data|models|comfyui)$")


class FetchIn(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    file: str = Field(min_length=1, max_length=400)
    revision: str = Field(default="main", max_length=120)
    root: str = Field(default="models", pattern="^(data|models|comfyui)$")
    path: str | None = Field(default=None, max_length=400)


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


@router.get("/hf/search")
def hf_search(
    request: Request, admin: AdminUser, q: str = "", limit: int = 25, gguf_only: bool = True
) -> dict:
    """Hugging Face search, in the shape an admin compares: size, popularity, gate.

    GGUF-only by default. This server runs models through llama.cpp, so the
    useful first answer is the quantised ones; the toggle is there for the
    person looking for a LoRA or a VAE.
    """
    return {
        "query": q,
        "results": _hf(
            huggingface.search, request.app.state.hf_client, q, limit=limit, gguf_only=gguf_only
        ),
    }


@router.get("/hf/files")
def hf_files(request: Request, admin: AdminUser, repo: str, revision: str = "main") -> dict:
    """What one repo holds, with the size and sha256 to pre-flight a download."""
    return _hf(huggingface.file_list, request.app.state.hf_client, repo, revision)


@router.post("/fetch", status_code=202)
def fetch_file(request: Request, admin: AdminUser, body: FetchIn) -> dict:
    """Bring one file into a root. Progress arrives as `job.progress` events.

    Free space and "we already have these bytes somewhere" are answered here,
    before the 202, because both are knowable without downloading anything and
    neither is worth discovering ten minutes into a transfer.
    """
    job = _hf(
        request.app.state.fetch_jobs.start,
        repo=body.repo,
        file=body.file,
        revision=body.revision,
        root=body.root,
        path=body.path,
    )
    return {"job": job.as_dict()}


@router.get("/jobs")
def fetch_jobs(request: Request, admin: AdminUser) -> dict:
    """Recent downloads, running first-hand from this process only."""
    return {"jobs": request.app.state.fetch_jobs.list()}


@router.delete("/jobs/{job_id:path}")
def cancel_fetch_job(request: Request, admin: AdminUser, job_id: str) -> dict:
    """Stop a download. The partial file stays, so asking again resumes it."""
    return {"job": request.app.state.fetch_jobs.cancel(job_id).as_dict()}
