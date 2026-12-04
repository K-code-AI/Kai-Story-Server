"""Drawing the scene that is on screen, after the words are already safe.

A picture above the prose is the difference between a story page and a wall of
text, and asking a player to notice that and press a button every scene means
most scenes go unillustrated. So Kai draws when the turn is finished: the prose
is committed, streamed and saved by then, and the render happens in a job on
another thread while the player reads. Nothing a turn waits for is in here.

What is in here instead is the list of reasons a picture should *not* be
requested, each one a case where drawing would cost something:

- the story has the switch off — some stories are kept to read, not to look at;
- the scene already has a picture, which is the usual state after the first turn;
- the engine is switched off or has nothing to draw with, which is a normal
  evening and not a reason to log an error every turn;
- this very slot is already being drawn, or its last render failed. A failed
  workflow retried once per turn is a GPU spent on the same broken thing, so
  the failure stays on the record and a person presses Draw when they want
  another try — the automatic path gives up, the human one never does.

The prompt is built from the scene's own words rather than from a second model
call. A call for every scene would sit on the same GPU as the story and delay
the next turn, and the scene already says where it is; what it cannot say is
what it looks like, which is what the style preset is for. Anyone who wants
different words types them into the Draw dialog — a hand-written prompt always
wins, and Kai never overwrites a picture a person asked for.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Scene, Story, StoryTurn
from app.images.jobs import slot_job_id
from app.images.workflows import ArtRequest
from app.story import scenes as scene_rules

log = logging.getLogger("kai.art")

#: How much prose goes into a prompt. A whole turn is not a prompt: the model
#: weighs the opening tokens and the rest is noise that pushes the scene's own
#: words out of the window.
_PROSE_CHARS = 260

#: Reasons that describe a normal state rather than a problem worth a log line.
_QUIET = {"already_drawn", "auto_off", "drawing"}


def plan(app, db: Session, story_id: int, status: dict[str, Any] | None = None) -> dict[str, Any]:
    """What Kai would draw for this story right now, and why it would not.

    Answers a question rather than acting: the play screen asks it when it wants
    to say "Kai is drawing this scene" or "no picture tonight, ComfyUI is off",
    and `art_after_turn` asks the same thing before it spends a GPU.

    `status` is the engine's status; pass it when the caller already paid for
    one, since asking twice makes a page wait twice.
    """
    story = db.get(Story, story_id)
    if story is None:
        return _no("no_story", "There is no story here to draw for.")
    if not story.auto_art:
        return _no("auto_off", "Between-turn drawing is switched off for this story.")

    scene = _open_scene(db, story)
    if scene is None:
        return _no("no_scene", "This story is between scenes, so there is nothing on screen yet.")
    if scene.background_ref:
        return _no("already_drawn", None, scene_id=scene.id)

    subject = subject_for(story, scene)
    job_id = slot_job_id(subject)
    previous = app.state.image_jobs.get(job_id)
    if previous is not None and previous.status == "running":
        return _no("drawing", "Kai is already drawing this scene.", scene_id=scene.id, job=job_id)
    if previous is not None and previous.status == "failed":
        return _no(
            "last_failed",
            f"The last picture for this scene failed: {previous.error or 'no reason given'}. "
            "Draw it again by hand once the engine looks right.",
            scene_id=scene.id,
            job=job_id,
        )

    status = status if status is not None else _status(app)
    if not status.get("connected"):
        return _no(
            "engine_offline",
            status.get("error") or "ComfyUI is not answering, so there is nothing to draw with.",
            scene_id=scene.id,
        )
    if not status.get("checkpoints"):
        return _no(
            "no_checkpoint",
            "That engine has no checkpoints installed. Link or fetch one under Images.",
            scene_id=scene.id,
        )

    return {
        "ask": ask_for(db, story, scene),
        "subject": subject,
        "job": job_id,
        "scene_id": scene.id,
        "reason": "would_draw",
        "message": None,
    }


def ask_for(db: Session, story: Story, scene: Scene) -> ArtRequest:
    """The request for a scene's illustration: its words, in the default style."""
    return ArtRequest(prompt=prompt_for(db, story, scene), shape="scene")


def prompt_for(db: Session, story: Story, scene: Scene) -> str:
    """Scene title, place, and a hold of the prose that is happening there.

    The narration goes in as it was written, sentence and all. Trimming its
    punctuation to make the join tidy would rewrite the thing the player just
    read, and a prompt that describes a different moment than the prose is
    exactly the mismatch that makes an illustration feel wrong.
    """
    place = ", ".join(p for p in (_flat(scene.title), _flat(scene.location)) if p)
    return ", ".join(p for p in (place.rstrip(" .,;:"), _prose(db, scene)) if p)


def subject_for(story: Story, scene: Scene) -> dict[str, Any]:
    """Where the finished picture belongs, in the shape `/images/generate` takes.

    The story id goes with the scene id so the id names the slot rather than
    only the row: two stories whose scene 1 is both called "Dawn" are still two
    pictures.
    """
    return {"slot": "scene", "story_id": story.id, "scene_id": scene.id}


async def art_after_turn(app, story_id: int) -> None:
    """Called once a turn is saved. Never raises, never delays the reply.

    A story that cannot draw is not a story that failed, so every path out of
    here is a log line. The turn is already on the player's screen by now.
    """
    try:
        with app.state.session_factory() as db:
            decision = plan(app, db, story_id)
            ask, subject = decision["ask"], decision["subject"]
    except Exception as exc:  # noqa: BLE001 — a picture never breaks a turn
        log.warning("between-turn art skipped for story %s: %s", story_id, exc)
        return

    reason = decision["reason"]
    if ask is None:
        if reason not in _QUIET:
            log.info("no picture for story %s: %s (%s)", story_id, reason, decision["message"])
        return

    try:  # the preflight talks to ComfyUI, so it goes off the event loop
        job = await asyncio.to_thread(app.state.image_jobs.start, ask, subject)
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", "art_failed")
        log.info("between-turn render refused for story %s: %s", story_id, code)
        return
    log.info(
        "drawing scene %s of story %s between turns (%s)",
        decision["scene_id"], story_id, job.id,
    )


def _open_scene(db: Session, story: Story) -> Scene | None:
    """The scene the next turn would happen in, without creating one.

    `scenes.active` would open a scene to answer, and a picture pipeline that
    invents beats is worse than one that admits it has nothing to draw.
    """
    return db.execute(
        select(Scene)
        .where(Scene.story_id == story.id, Scene.status == "open")
        .order_by(Scene.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def _flat(text: str | None) -> str:
    """A title typed across two lines is still one line inside a prompt."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _prose(db: Session, scene: Scene) -> str:
    """The newest narration in this scene, squeezed into a prompt's worth."""
    text = db.execute(
        select(StoryTurn.narrative)
        .where(StoryTurn.scene_id == scene.id)
        .order_by(StoryTurn.seq.desc())
        .limit(1)
    ).scalar_one_or_none()
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if len(clean) <= _PROSE_CHARS:
        return clean
    head, _, _ = clean[:_PROSE_CHARS].rpartition(" ")
    return head or clean[:_PROSE_CHARS]


def _status(app) -> dict[str, Any]:
    try:
        return app.state.comfy.client().status()
    except Exception as exc:  # noqa: BLE001 — an engine that will not say is an engine that is off
        log.info("asking the image engine failed: %s", exc)
        return {"connected": False, "error": str(exc)}


def _no(reason: str, message: str | None, **extra: Any) -> dict[str, Any]:
    return {"ask": None, "subject": None, "job": None, "scene_id": None,
            "reason": reason, "message": message, **extra}
