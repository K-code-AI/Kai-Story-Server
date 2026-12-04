"""Wizard Step 5 (§2c): pictures, for someone who has never installed ComfyUI.

Three doors, all of them real: **install it for me**, **connect the one I run**,
and **skip — text only for now**. Skipping is not a failure state here; it is a
choice that stays reversible, because "Add pictures" lives on this same page
forever after (§2c: the wizard is a path, not a gate).

The install runs as a job rather than inside the request. It moves gigabytes and
builds a Python environment, which is minutes, and a wizard step that holds a
request open that long gets a retry from a browser that already gave up — two
installs racing in the same folder. A job also means the phone in the other room
can watch it, and a page closed halfway catches up when it opens again.

Nothing here launches ComfyUI by itself when Kai boots. A finished install whose
server is not running is reported as repairable and one click starts it; a Kai
that grabbed the GPU on startup would be competing with the first conversation
the person is trying to have, and would look like a hang rather than a choice.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.auth.deps import AdminOrSetup
from app.runtime.comfyinstall import DEFAULT_CHECKPOINT

router = APIRouter(prefix="/setup/comfyui", tags=["setup"])


def _installer(request: Request):
    return request.app.state.comfy_install


def _fetch_jobs(request: Request):
    return request.app.state.fetch_jobs


class ConnectIn(BaseModel):
    base_url: str = Field(min_length=8, max_length=300)


@router.get("")
def comfyui_status(request: Request, admin: AdminOrSetup) -> dict:
    return _installer(request).status()


@router.post("/install", status_code=202)
def comfyui_install(request: Request, admin: AdminOrSetup) -> dict:
    """Install, or pick up a half-finished install. Pressing twice is one install."""
    installer = _installer(request)
    accel = _accel(request)
    return {"job": installer.install(accel=accel)}


@router.post("/cancel")
def comfyui_cancel(request: Request, admin: AdminOrSetup) -> dict:
    return {"job": _installer(request).cancel()}


@router.post("/skip")
def comfyui_skip(request: Request, admin: AdminOrSetup) -> dict:
    return _installer(request).skip()


@router.post("/connect")
def comfyui_connect(request: Request, admin: AdminOrSetup, body: ConnectIn) -> dict:
    """Point Kai at a ComfyUI that already exists, and say what answered.

    The address is kept even when nothing answers: an engine switched off for
    the evening is a normal evening, and a Kai that forgot where the engine
    lives could not notice it coming back.
    """
    engine = request.app.state.comfy
    engine.set_url(body.base_url)
    installer = _installer(request)
    installer.mark_connected()
    return installer.status()


@router.post("/checkpoint")
def comfyui_checkpoint(request: Request, admin: AdminOrSetup) -> dict:
    """The default checkpoint, into the managed ComfyUI's own folder.

    It goes to the `comfyui` root and not the `models` root because ComfyUI
    only sees its own `models/checkpoints`, and a checkpoint Kai downloaded
    somewhere the engine cannot look up is 2 GB of nothing.
    """
    job = _fetch_jobs(request).start(
        repo=DEFAULT_CHECKPOINT["repo"],
        file=DEFAULT_CHECKPOINT["file"],
        root=DEFAULT_CHECKPOINT["root"],
        path=DEFAULT_CHECKPOINT["path"],
    )
    return {"job": job.as_dict()}


@router.post("/start")
def comfyui_start(request: Request, admin: AdminOrSetup) -> dict:
    return _installer(request).start()


@router.post("/stop")
def comfyui_stop(request: Request, admin: AdminOrSetup) -> dict:
    return _installer(request).stop()


@router.post("/repair")
def comfyui_repair(request: Request, admin: AdminOrSetup) -> dict:
    return _installer(request).repair()


def _accel(request: Request) -> str:
    """CUDA wheels only when this machine actually reports a card.

    Asking pip for the CUDA build on a machine without one is a several-gigabyte
    download that then fails to import, and the person reads that as Kai being
    broken rather than as this machine not being a GPU box.
    """
    from app.setupmod.preflight import probe_gpu

    row = probe_gpu()
    return "cuda" if (row.get("data") or {}).get("gpus") else "cpu"
