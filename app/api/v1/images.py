"""Asking for pictures, and finding out what happened to them.

Two permissions are decided here and they are decided differently on purpose.
Pointing Kai at an engine is an admin act: it decides where the machine spends
its GPU and what code the engine runs, which is not a player's call. Pressing
"draw this scene" is not — a player who can write the scene can ask for the
picture above it, and a household where only the person who installed things
gets illustrations is a household with one illustrated story.

Nothing here waits for the render. A picture on a modest card is tens of seconds
and on a big checkpoint several minutes, which is far past what a request should
hold open, so the answer is always a job: the same shape the browser already
polls for downloads, on the same event bus the play screen already listens to.

Kai does not schedule the GPU yet. Two requests for a picture mean two entries in
ComfyUI's queue, which is honest — it is the queue that exists — until the
arbitration in BUILD_PLAN §2a decides what loses when a render and a turn want
the card at the same moment.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.v1.characters import _get_visible_character
from app.api.v1.stories import _get_visible_story
from app.auth.deps import AdminUser, CurrentUser, Db
from app.core.errors import ApiError, not_found
from app.images.workflows import (
    SHAPE_PRESETS,
    STYLE_PRESETS,
    ArtRequest,
    validate_imported,
)

router = APIRouter(prefix="/images", tags=["images"])

_SLOTS = ("free", "cover", "scene", "portrait")
_SUBJECT_KEYS = {"slot", "story_id", "chapter_id", "scene_id", "character_id"}


class EngineIn(BaseModel):
    base_url: str = Field(min_length=8, max_length=300, description="http://host:port")


class WorkflowIn(BaseModel):
    workflow: dict[str, Any]


class GenerateIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    negative: str = Field(default="", max_length=2000)
    style: str = Field(default="anime", max_length=40)
    shape: str = Field(default="scene", max_length=40)
    width: int | None = Field(default=None, ge=64, le=4096)
    height: int | None = Field(default=None, ge=64, le=4096)
    steps: int = Field(default=22, ge=1, le=150)
    cfg: float = Field(default=5.5, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=0, description="Same seed, same picture")
    checkpoint: str | None = Field(default=None, max_length=300)
    prefix: str = Field(default="kai/art", max_length=80)
    subject: dict[str, Any] | None = None


@router.get("/engine")
def engine_status(user: CurrentUser, request: Request) -> dict:
    """Which image engine this Kai uses, and whether it answered just now."""
    return request.app.state.comfy.client().status()


@router.put("/engine")
def set_engine(body: EngineIn, admin: AdminUser, request: Request) -> dict:
    """Point Kai at a ComfyUI. The reply is the attempt, not an acknowledgement.

    An address that does not answer is still saved. An engine that is switched
    off at the moment is a normal evening rather than a broken setting, and Kai
    that forgot where the engine lives would then be unable to notice it coming
    back.
    """
    engine = request.app.state.comfy
    engine.set_url(body.base_url)
    return engine.client().status(refresh=True)


@router.post("/engine/test")
def test_engine(admin: AdminUser, request: Request) -> dict:
    """Re-ask the engine, ignoring the cached node list."""
    return request.app.state.comfy.client().status(refresh=True)


@router.get("/presets")
def presets(user: CurrentUser, request: Request) -> dict:
    """What the picker offers: styles, shapes, and this engine's checkpoints."""
    try:
        status = request.app.state.comfy.client().status()
        checkpoints = status["checkpoints"] if status["connected"] else []
    except ApiError:
        checkpoints = []
    return {
        "styles": [{"id": key, **value} for key, value in STYLE_PRESETS.items()],
        "shapes": [
            {"id": key, "width": width, "height": height}
            for key, (width, height) in SHAPE_PRESETS.items()
        ],
        "checkpoints": checkpoints,
        "defaults": {"style": "anime", "shape": "scene", "steps": 22, "cfg": 5.5},
    }


@router.post("/workflow/validate")
def validate_workflow(body: WorkflowIn, admin: AdminUser, request: Request) -> dict:
    """Say whether a graph someone brought would run here, without queueing it.

    ComfyUI will accept almost anything at `/prompt` and then fail in the
    middle of the queue slot. Answering from `/object_info` first turns "my
    picture came out wrong three minutes later" into "node X is not installed",
    before anything has been spent.
    """
    nodes = validate_imported(body.workflow)
    missing = request.app.state.comfy.client().validate(nodes, refresh=True)
    return {"nodes": len(nodes), "missing": missing, "usable": not missing}


@router.post("/generate", status_code=202)
def generate(body: GenerateIn, user: CurrentUser, db: Db, request: Request) -> dict:
    """Start a render and hand back the job to follow."""
    subject = _subject(body.subject, db, user)
    req = ArtRequest(
        prompt=body.prompt,
        negative=body.negative,
        style=body.style,
        shape=body.shape,
        width=body.width,
        height=body.height,
        steps=body.steps,
        cfg=body.cfg,
        seed=body.seed,
        checkpoint=body.checkpoint,
        prefix=body.prefix,
    )
    job = request.app.state.image_jobs.start(req, subject)
    return {"job": job.as_dict()}


@router.get("/jobs")
def list_jobs(user: CurrentUser, request: Request) -> dict:
    return {"jobs": request.app.state.image_jobs.list()}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, user: CurrentUser, request: Request) -> dict:
    job = request.app.state.image_jobs.get(job_id)
    if job is None:
        raise not_found(
            "job_not_found",
            f"No picture job '{job_id}' in this process. Kai forgets the list when it "
            "restarts; a picture that finished is still in storage.",
        )
    return {"job": job.as_dict()}


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, user: CurrentUser, request: Request) -> dict:
    """Stop waiting and ask ComfyUI to stop drawing."""
    return {"job": request.app.state.image_jobs.cancel(job_id).as_dict()}


def _subject(raw: dict[str, Any] | None, db: Db, user: Any) -> dict[str, Any]:
    """Whose picture this is for, checked rather than trusted.

    A subject is only a label today — nothing writes the resulting ref onto a
    scene or a story until the art pipeline lands — but it is a label that ends
    up in the job id and on a screen, so a job claiming to be "the cover of
    story 3" is a job that has to be able to see story 3.
    """
    if not raw:
        return {}
    unknown = sorted(set(raw) - _SUBJECT_KEYS)
    if unknown:
        raise ApiError(
            "bad_subject",
            f"Kai does not know what to do with {', '.join(unknown)} in a picture subject.",
            400,
        )
    slot = str(raw.get("slot") or "free")
    if slot not in _SLOTS:
        raise ApiError(
            "bad_subject",
            f"Unknown slot '{slot}'. Kai draws for {', '.join(_SLOTS)}.",
            400,
        )
    out: dict[str, Any] = {"slot": slot}
    story_id = _ident(raw, "story_id")
    if story_id is not None:
        out["story_id"] = _get_visible_story(db, user, story_id).id
    character_id = _ident(raw, "character_id")
    if character_id is not None:
        out["character_id"] = _get_visible_character(db, user, character_id).id
    for key in ("chapter_id", "scene_id"):
        value = _ident(raw, key)
        if value is not None:
            out[key] = value
    return out


def _ident(raw: dict[str, Any], key: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ApiError("bad_subject", f"'{key}' has to be a positive id.", 400)
    return value
