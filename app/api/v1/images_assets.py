"""Checkpoints, LoRAs, VAEs: what the engine can load and what we hold.

Reading is one call, and the two lists come back side by side because the
useful information is the gap between them. Writing is deliberately narrow:
link bytes Kai already has into the engine's own folder, or fetch a missing
thing from upstream into that same folder. Both land under the `comfyui` root,
because that is the only place ComfyUI looks, and both are admin-only — one
writes into a folder another program executes from, the other moves gigabytes
across somebody's internet connection.

There is no "delete from engine" here. Deleting bytes belongs to the Models
page, where the library record, the other copies and the licence are all
visible at once; a delete that only knows about one folder is how a workflow
loses a checkpoint nobody can name afterwards.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.auth.deps import AdminUser, Db
from app.images import assets
from app.images.assets import ENGINE_ROOT

router = APIRouter(prefix="/images/assets", tags=["images"])


def _client(request: Request) -> Any:
    return request.app.state.comfy.client()


class LinkIn(BaseModel):
    asset_id: int
    kind: str = Field(min_length=1, max_length=40)


class FetchIn(BaseModel):
    kind: str = Field(min_length=1, max_length=40)
    repo: str = Field(min_length=3, max_length=200)
    file: str = Field(min_length=1, max_length=300)
    revision: str | None = Field(default=None, max_length=120)


@router.get("")
def image_assets(request: Request, db: Db, admin: AdminUser) -> dict:
    return assets.overview(db, request.app.state.storage_roots, _client(request))


@router.post("/link")
def link_asset(body: LinkIn, request: Request, db: Db, admin: AdminUser) -> dict:
    """Hardlink a catalogued asset into the folder this engine reads."""
    return assets.link(
        db, request.app.state.storage_roots, _client(request), body.asset_id, body.kind
    )


@router.post("/fetch", status_code=202)
def fetch_asset(body: FetchIn, request: Request, admin: AdminUser) -> dict:
    """Bring one file from upstream straight where the engine can see it.

    The destination folder comes from the kind and not from the caller: the
    difference between `models/loras` and `models/checkpoints` is the
    difference between a LoRA that loads and 200 MB nobody can find.
    """
    folder = assets.folder_for(body.kind)
    job = request.app.state.fetch_jobs.start(
        repo=body.repo,
        file=body.file,
        revision=body.revision,
        root=ENGINE_ROOT,
        path=folder,
    )
    return {"job": job.as_dict(), "root": ENGINE_ROOT, "path": folder}
