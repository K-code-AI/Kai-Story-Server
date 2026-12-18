"""Filing a finished picture where the page that asked for it will look.

A render that lands nowhere is a download. Three rows have an art slot — a
story's cover, a scene's background, a character's portrait — and those are
where a person expects the picture they asked for to already be the next time
they open the page, not something to hunt for in a job list. So a job that
knows its subject writes itself onto that row when it finishes.

Permission is not re-checked here, and that is deliberate rather than an
oversight: it was checked at the request, where `_subject()` refused a story or
a character the asker could not see and refused a scene that was not inside the
story it claimed to belong to. This runs on a worker thread with no user
attached, so what it can honestly do is write by those ids and report, in the
job, what it managed to file.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.core.ws import publish_event
from app.db.models import Character, Scene, Story, StoryTurn


def _stamp_latest(db, story_id: int | None, slot: str, ref: str) -> None:
    """Record the story's newest picture on the story itself.

    The play screen shows the latest render of a story, and the only place that
    knows the order of renders is the in-memory job registry — which forgets on
    every restart. So the row keeps the answer: whichever slot files last wins.
    """
    if not story_id:
        return
    story = db.get(Story, story_id)
    if story is None:
        return
    story.latest_art_ref = ref
    story.latest_art_slot = slot


def _stamp_turn(db, story_id: int | None, slot: str, ref: str) -> None:
    """Put a finished picture in the transcript it was drawn for.

    The play screen used to show one slot and forget: a picture filed for a
    turn vanished from the history the moment a newer one landed. The turn row
    keeps its own list, so the transcript can draw text, picture, answer,
    picture in the order they happened. The newest turn is the one being drawn
    for — auto-art runs after the turn is written, and a manual ask belongs to
    the beat on screen — and a ref already listed is not listed twice.
    """
    if not story_id:
        return
    turn = db.execute(
        select(StoryTurn)
        .where(StoryTurn.story_id == story_id)
        .order_by(StoryTurn.seq.desc())
        .limit(1)
    ).scalar_one_or_none()
    if turn is None:
        return
    listed = list(turn.art or [])
    if any(entry.get("ref") == ref for entry in listed):
        return
    listed.append({"ref": ref, "slot": slot})
    turn.art = listed


def attach(state: Any, job: Any) -> str | None:
    """Put a finished job's `media_ref` on the row it was drawn for.

    Returns a short phrase for the job — what a person should be told happened —
    or None when there was nothing to file: a free-form ask has no row, and a
    story deleted while its cover was still rendering keeps its absence. Losing
    the filing never loses the picture; the ref stays on the job either way.
    """
    subject = getattr(job, "subject", None) or {}
    ref = getattr(job, "media_ref", None)
    slot = subject.get("slot") or "free"
    if not ref or slot == "free":
        return None
    with state.session_factory() as db:
        bus = getattr(state, "event_bus", None)
        if slot == "cover" and subject.get("story_id"):
            story = db.get(Story, subject["story_id"])
            if story is None:
                return None
            story.cover_image = ref
            _stamp_latest(db, story.id, slot, ref)
            _stamp_turn(db, story.id, slot, ref)
            publish_event(
                db,
                bus,
                "art.attach",
                {"slot": slot, "story_id": story.id, "media_ref": ref},
            )
            return f"cover of “{story.title}”"
        if slot == "scene" and subject.get("scene_id"):
            scene = db.get(Scene, subject["scene_id"])
            if scene is None:
                return None
            scene.background_ref = ref
            _stamp_latest(db, scene.story_id, slot, ref)
            _stamp_turn(db, scene.story_id, slot, ref)
            publish_event(
                db,
                bus,
                "art.attach",
                {
                    "slot": slot,
                    "story_id": scene.story_id,
                    "scene_id": scene.id,
                    "media_ref": ref,
                },
            )
            return f"background of scene “{scene.title or scene.id}”"
        if slot == "portrait" and subject.get("character_id"):
            character = db.get(Character, subject["character_id"])
            if character is None:
                return None
            character.portrait_ref = ref
            _stamp_latest(db, subject.get("story_id"), slot, ref)
            _stamp_turn(db, subject.get("story_id"), slot, ref)
            publish_event(
                db,
                bus,
                "art.attach",
                {"slot": slot, "character_id": character.id, "media_ref": ref},
            )
            return f"portrait of {character.name}"
        if slot == "portrait" and subject.get("scene_id"):
            # The same face drawn for one scene's cast row, which is a slot of
            # its own: a scene can show a character who is not in the story's
            # regular cast, and that portrait belongs to the scene.
            scene = db.get(Scene, subject["scene_id"])
            if scene is None:
                return None
            scene.portrait_ref = ref
            _stamp_latest(db, scene.story_id, slot, ref)
            _stamp_turn(db, scene.story_id, slot, ref)
            publish_event(
                db,
                bus,
                "art.attach",
                {
                    "slot": slot,
                    "story_id": scene.story_id,
                    "scene_id": scene.id,
                    "media_ref": ref,
                },
            )
            return f"portrait in scene “{scene.title or scene.id}”"
        # A chapter has no art slot of its own: a picture for a chapter is a
        # picture for one of its scenes.
    return None
