"""Runtime API: llama.cpp instances, model downloads, curated tiers."""

from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.ai.tiers import EMBEDDING_MODEL, TIERS, fits_host, tier_by_id
from app.auth.deps import AdminUser, Db
from app.core.errors import ApiError, not_found
from app.db.models import Setting
from app.runtime.downloads import DownloadError, disk_free_bytes, download_file, hf_url
from app.runtime.llamacpp import LlamaInstance

router = APIRouter(prefix="/runtime", tags=["runtime"])

LLAMA_BIN_SETTING = "llamacpp_binary_path"


class InstanceIn(BaseModel):
    id: str = Field(min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9._-]+$")
    name: str = Field(min_length=1, max_length=64)
    model_ref: str
    port: int = 8400
    embedding: bool = False
    args: dict = Field(default_factory=dict)


class InstallIn(BaseModel):
    tier_id: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    embedding: bool = False


# -- llama.cpp runtime -----------------------------------------------------


@router.get("/llamacpp")
def llamacpp_status(admin: AdminUser, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    binary = _binary_path(request)
    return {
        "binary": {
            "path": str(binary) if binary else None,
            "installed": binary is not None,
        },
        "instances": [i.to_public() for i in mgr.instances.values()],
    }


def _binary_path(request: Request) -> Path | None:
    mgr = request.app.state.llamacpp
    if mgr.binary:
        p = Path(mgr.binary)
        return p if p.exists() else None
    managed = request.app.state.storage_roots.resolve("data:runtime/llama.cpp/llama-server")
    return managed if managed.exists() else None


@router.post("/llamacpp/instances", status_code=201)
def create_instance(body: InstanceIn, admin: AdminUser, db: Db, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    # Fail fast on unresolvable refs (traversal guard included).
    request.app.state.storage_roots.resolve(body.model_ref)
    try:
        inst = mgr.create(
            LlamaInstance(
                id=body.id,
                name=body.name,
                model_ref=body.model_ref,
                port=body.port,
                embedding=body.embedding,
                args=body.args,
            )
        )
    except ValueError as exc:
        raise ApiError("instance_exists", str(exc), 409) from exc
    return inst.to_public()


@router.delete("/llamacpp/instances/{instance_id}")
def delete_instance(instance_id: str, admin: AdminUser, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    if instance_id not in mgr.instances:
        raise not_found("instance_not_found", "No such instance")
    mgr.delete(instance_id)
    return {"ok": True}


@router.post("/llamacpp/instances/{instance_id}/start")
def start_instance(instance_id: str, admin: AdminUser, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    if instance_id not in mgr.instances:
        raise not_found("instance_not_found", "No such instance")
    inst = mgr.instances[instance_id]
    model_path = request.app.state.storage_roots.resolve(inst.model_ref)
    binary = _binary_path(request)
    mgr.binary = str(binary) if binary else mgr.binary
    inst = mgr.start(instance_id, model_path)
    return inst.to_public()


@router.post("/llamacpp/instances/{instance_id}/stop")
def stop_instance(instance_id: str, admin: AdminUser, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    if instance_id not in mgr.instances:
        raise not_found("instance_not_found", "No such instance")
    return mgr.stop(instance_id).to_public()


@router.get("/llamacpp/instances/{instance_id}/health")
async def instance_health(instance_id: str, admin: AdminUser, request: Request) -> dict:
    mgr = request.app.state.llamacpp
    if instance_id not in mgr.instances:
        raise not_found("instance_not_found", "No such instance")
    result = await mgr.health(instance_id)
    return {"instance_id": instance_id, **result, **{"state": mgr.instances[instance_id].state}}


@router.post("/llamacpp/binary")
def set_binary(body: dict, admin: AdminUser, db: Db, request: Request) -> dict:
    """Point at an existing llama-server binary (absolute path)."""
    raw = str(body.get("path", ""))
    p = Path(raw)
    if not raw or not p.is_absolute() or not p.exists():
        raise ApiError("bad_path", "Provide an absolute path to an existing llama-server binary")
    request.app.state.llamacpp.binary = str(p)
    db.merge(Setting(key=LLAMA_BIN_SETTING, value=str(p)))
    db.commit()
    return {"ok": True, "path": str(p)}


# -- curated tiers & downloads --------------------------------------------


@router.get("/tiers")
def tiers(admin: AdminUser, request: Request) -> dict:
    from app.setupmod.preflight import probe_gpu, probe_ram

    gpu = probe_gpu().get("data") or {}
    gpus = gpu.get("gpus") or []
    ram = probe_ram().get("data") or {}
    host = {
        "vram_mb": gpus[0]["memory_total_mib"] if gpus else None,
        "ram_mb": ram.get("total_gb", 0) * 1024 if ram.get("total_gb") else None,
    }
    out = []
    for t in TIERS:
        ok, why = fits_host(t, host)
        out.append({**t, "fits": ok, "fit_reason": why})
    return {
        "tiers": out,
        "embedding": EMBEDDING_MODEL,
        "disk_free_mb": disk_free_bytes(request.app.state.storage_roots.root_path("data"))
        // (1024 * 1024),
    }


def _emit(state, job: str, done: int, total: int | None, **extra) -> None:
    from app.core.ws import publish_event
    from app.db.engine import make_session_factory

    payload = {
        "job": job,
        "done_bytes": done,
        "total_bytes": total,
        "pct": round(done * 100 / total, 1) if total else None,
        **extra,
    }
    with make_session_factory(state.engine)() as db:
        publish_event(db, state.event_bus, "job.progress", payload)


@router.post("/models/download", status_code=202)
def download_model(body: InstallIn, admin: AdminUser, request: Request) -> dict:
    """Start a background GGUF download (curated tier or explicit repo/file)."""
    if body.tier_id:
        tier = tier_by_id(body.tier_id)
        if tier is None:
            raise not_found("tier_not_found", f"Unknown tier '{body.tier_id}'")
        repo, file = tier["model"]["hf_repo"], tier["model"]["hf_file"]
        job = f"model:{tier['id']}"
        expected_mb = tier["model"]["size_mb"]
    elif body.hf_repo and body.hf_file:
        repo, file = body.hf_repo, body.hf_file
        job = f"model:{file}"
        expected_mb = None
    else:
        raise ApiError("bad_request", "Provide tier_id or hf_repo+hf_file")

    sub = "models/embeddings" if body.embedding else "models"
    dest = request.app.state.storage_roots.resolve(f"{sub}/{Path(file).name}")
    url = hf_url(repo, file)

    free = disk_free_bytes(dest.parent)
    if expected_mb and free < expected_mb * 1024 * 1024:
        raise ApiError(
            "insufficient_disk",
            f"Need ~{expected_mb / 1024:.1f} GB, only {free / 1024 / 1024:.1f} GB free at {dest.parent}",
        )

    bus = request.app.state

    storage = request.app.state.storage_roots

    def worker() -> None:
        def progress(done: int, total: int | None) -> None:
            _emit(bus, job, done, total, file=file)

        try:
            download_file(url, dest, on_progress=progress)
            _emit(
                bus,
                job,
                1,
                1,
                file=file,
                status="complete",
                dest_ref=storage.relativize("models", dest),
            )
        except DownloadError as exc:
            _emit(bus, job, 0, 1, file=file, status="failed", error=str(exc))

    threading.Thread(target=worker, daemon=True, name=f"dl-{job}").start()
    return {
        "ok": True,
        "job": job,
        "url": url,
        "dest_ref": request.app.state.storage_roots.relativize("models", dest),
    }
