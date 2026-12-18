"""Picture jobs: a prompt in, a saved file out.

The shape is the same as a download — a thread, a progress line, a stop button —
so it rides the same registry, for the same reason: a page closed during a
render catches up when it opens again, and a double click is one job.

What is specific to pictures is where the result ends up. ComfyUI writes into
its own output folder and hands back a filename, and a story whose cover lives
in there is a story that loses its cover the day someone moves ComfyUI or
switches engines. So the bytes are copied into managed storage under
`media/generated/…` and the job reports the `data:` ref; the engine's folder is
a workbench, not a home.

The slow checks happen before the thread starts, exactly as they do for a
download. A workflow whose nodes the instance does not have is known in about
200 ms and costs nothing; finding out three minutes into a queue slot is the
same information at forty times the price.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.jobs import JobRegistry
from app.images.attach import attach
from app.images.workflows import ArtRequest, build
from app.runtime.comfyui import ComfyEngine, ComfyError, Progress, outputs_of

GENERATION_TIMEOUT = 900.0
_ACCEPTED_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif")


@dataclass
class ImageJob:
    id: str
    prompt: str
    subject: dict[str, Any] = field(default_factory=dict)
    style: str = "anime"
    shape: str = "scene"
    width: int = 1024
    height: int = 768
    seed: int | None = None
    checkpoint: str | None = None
    kind: str = "image"
    status: str = "running"  # running | complete | failed | cancelled
    progress: dict[str, Any] = field(default_factory=dict)
    prompt_id: str | None = None
    media_ref: str | None = None
    attached: str | None = None  # where the picture was filed, in a person's words
    error: str | None = None
    error_code: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "prompt": self.prompt,
            "subject": self.subject,
            "style": self.style,
            "shape": self.shape,
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "checkpoint": self.checkpoint,
            "status": self.status,
            "progress": self.progress,
            "prompt_id": self.prompt_id,
            "media_ref": self.media_ref,
            "attached": self.attached,
            "error": self.error,
            "error_code": self.error_code,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed": round((self.finished_at or time.time()) - self.started_at, 1),
        }


class ImageJobs:
    """Render requests, their threads, and where the pictures land."""

    def __init__(self, state: Any, engine: ComfyEngine) -> None:
        self._state = state
        self._engine = engine
        self._registry = JobRegistry(state)

    # -- reading ------------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        return self._registry.list(kind="image")

    def get(self, job_id: str) -> ImageJob | None:
        return self._registry.get(job_id)  # type: ignore[return-value]

    def cancel(self, job_id: str) -> ImageJob:
        return self._registry.cancel(job_id)  # type: ignore[return-value]

    # -- asking -------------------------------------------------------------

    def start(
        self,
        req: ArtRequest,
        subject: dict[str, Any] | None = None,
        *,
        timeout: float = GENERATION_TIMEOUT,
    ) -> ImageJob:
        """Check the expensive things now, then hand the render to a thread.

        Reachability, which checkpoint to use and whether this instance has the
        nodes all answer in well under a second, and all three are things a
        person would rather be told before pressing the button than while a GPU
        is busy.
        """
        client = self._engine.client()
        status = client.status()
        if not status["connected"]:
            raise ComfyError(
                status.get("error_code") or "comfy_unreachable",
                status.get("error") or "ComfyUI is not answering.",
                502,
            )
        checkpoint = req.checkpoint or _first(status["checkpoints"])
        if not checkpoint:
            raise ComfyError(
                "comfy_no_checkpoint",
                "ComfyUI has no checkpoints installed, so there is nothing to draw with. "
                "Put a .safetensors model in its checkpoints folder, or point Kai at an "
                "engine that has one.",
                409,
            )
        if req.checkpoint and req.checkpoint not in status["checkpoints"]:
            raise ComfyError(
                "unknown_checkpoint",
                f"That engine does not have '{req.checkpoint}'. It has: "
                f"{', '.join(status['checkpoints'][:8])}.",
                400,
            )
        workflow = build(req, checkpoint)
        _fit_sampler(client, workflow)
        missing = client.validate(workflow)
        if missing:
            raise ComfyError(
                "comfy_unknown_nodes",
                "This ComfyUI is missing nodes Kai's workflow needs: "
                + ", ".join(missing[:6])
                + ". A stock install should have all of them — check that the engine "
                  "is the one you think it is.",
                409,
            )

        job = ImageJob(
            id=slot_job_id(subject),
            prompt=req.prompt,
            subject=subject or {},
            style=req.style,
            shape=req.shape,
            width=int(req.width or 0),
            height=int(req.height or 0),
            seed=req.seed,
            checkpoint=checkpoint,
        )
        return self._registry.start_once(job, lambda running: self._run(running, workflow, timeout))

    # -- working ------------------------------------------------------------

    def _run(self, job: ImageJob, workflow: dict[str, Any], timeout: float) -> None:
        # The card is not ours yet. Under every policy a render waits for the
        # turn in front of it; under two of them the story model also comes off
        # the card for the duration. `app/runtime/gpu.py` decides all of that —
        # this only supplies the sentence the job shows while it waits, because
        # a job that is queued and silent looks exactly like a job that hung.
        gpu = getattr(self._state, "gpu", None)
        if gpu is None:
            self._render(job, workflow, timeout)
            return
        with gpu.acquire("a picture", on_wait=lambda why: _queued(self._registry, job, why), stop=job.cancel):
            self._render(job, workflow, timeout)

    def _render(self, job: ImageJob, workflow: dict[str, Any], timeout: float) -> None:
        client = self._engine.client()
        job.prompt_id = client.submit(workflow)
        self._registry.publish(job)
        entry = client.wait(
            job.prompt_id,
            workflow,
            on_progress=_reporter(self._registry, job),
            stop=job.cancel,
            timeout=timeout,
        )
        pictures = outputs_of(entry)
        if not pictures:  # `wait` already refuses this; belt over braces
            raise ComfyError("comfy_no_output", "ComfyUI finished without producing a picture.")
        picture = pictures[-1]
        data = client.fetch(picture)
        job.media_ref = _store(self._state, job.id, picture, data)
        try:
            job.attached = attach(self._state, job)
        except Exception:  # noqa: BLE001 — a picture that could not be filed is still a picture
            job.attached = None
        job.status = "complete"


def slot_job_id(subject: dict[str, Any] | None) -> str:
    """One slot, one job: drawing the same cover twice is one job, not two.

    A free-form request with nowhere to land gets a random id, because there is
    nothing for it to collide with and a person asking twice usually means they
    want a second try.
    """
    if not subject:
        return f"art-{uuid.uuid4().hex[:8]}"
    parts = [
        str(subject.get("slot") or "art"),
        *[f"{key}:{subject[key]}" for key in ("story_id", "chapter_id", "scene_id", "character_id") if subject.get(key) is not None],
    ]
    return "-".join(parts)


def _fit_sampler(client, workflow: dict[str, Any]) -> None:
    """Move the graph's sampler onto names this instance actually has.

    ComfyUI builds disagree on which sampler names exist — a stock install
    may not carry euler_a at all — and a graph naming one it lacks is
    refused before a pixel is spent. The requested pair is kept when the
    instance knows it; otherwise the graph moves to a proven one, so the
    picture still comes out and the player never reads a node error.
    """
    try:
        info = client.object_info()
    except ComfyError:
        return  # unreachable instance: submit will say so, in its own words
    required = (
        info.get("KSampler", {}).get("input", {}).get("required", {})
        if isinstance(info, dict)
        else {}
    )
    samplers = (required.get("sampler_name") or [[]])[0] or []
    schedulers = (required.get("scheduler") or [[]])[0] or []
    inputs = workflow.get("5", {}).get("inputs", {})
    if samplers and inputs.get("sampler_name") not in samplers:
        inputs["sampler_name"] = "dpmpp_2m" if "dpmpp_2m" in samplers else samplers[0]
    if schedulers and inputs.get("scheduler") not in schedulers:
        inputs["scheduler"] = "karras" if "karras" in schedulers else schedulers[0]


def _queued(registry: JobRegistry, job: ImageJob, why: str) -> None:
    """Say on the job what the GPU is doing instead of drawing.

    The sentence comes from the scheduler, not from a guess here: "a turn is
    being written" is true in a way that "queued" is not, and it is the answer
    to the question a player is actually asking — is anything broken, or is Kai
    still finishing my sentence?
    """
    job.progress = {"state": "queued", "stage": f"waiting — {why}", "percent": None}
    registry.publish(job)


def _reporter(registry: JobRegistry, job: ImageJob):
    """Publish progress without publishing every frame ComfyUI sends.

    A step counter arrives several times a second. The bus is for pages, and a
    page redraws meaningfully on a state change, a new stage, or a few percent —
    so that is the threshold, and the job always holds the exact latest number
    in case someone asks directly.
    """
    last_state: str | None = None
    last_stage: str | None = None
    last_percent: float | None = None

    def report(progress: Progress) -> None:
        nonlocal last_state, last_stage, last_percent
        data = progress.as_dict()
        job.progress = data
        percent = data.get("percent")
        worth_publishing = (
            data.get("state") != last_state
            or data.get("stage") != last_stage
            or (
                percent is not None
                and (last_percent is None or percent - last_percent >= 5)
            )
        )
        if not worth_publishing:
            return
        last_state = data.get("state")
        last_stage = data.get("stage")
        if percent is not None:
            last_percent = percent
        registry.publish(job)

    return report


def _store(state: Any, job_id: str, picture: dict[str, Any], data: bytes) -> str:
    """Copy the engine's file into Kai's own media tree and return its ref."""
    suffix = Path(str(picture.get("filename") or "")).suffix.lower()
    if suffix not in _ACCEPTED_SUFFIXES:
        suffix = ".png"
    # The name is unique to this finished render, not to the slot it was drawn
    # for. A second drawing of one scene writes a new file and the row is
    # repointed at it, so the picture somebody is looking at never changes
    # underneath them and the one before it stays readable for anyone still
    # holding its ref — a cache, an open tab, the previous scene's history.
    unique = f"{job_id}-{uuid.uuid4().hex[:8]}"
    rel = f"media/generated/{time.strftime('%Y%m%d', time.gmtime())}/{unique}{suffix}"
    dest = state.storage_roots.resolve(f"data:{rel}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return f"data:{rel}"


def _first(items: list[str]) -> str | None:
    return items[0] if items else None
