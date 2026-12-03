"""Chapters and scenes over HTTP.

The client needs two things this makes possible: a library card that says
"Chapter 2 · Scene 3" so a player knows which save they are resuming, and a
place to hang a background image per scene. Both are read-mostly — the engine
opens the first chapter on turn one, and moving a scene is rare and deliberate
(a new place, a new day), so these routes stay explicit commands rather than
something the model infers mid-sentence.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.v1.stories import _get_visible_story
from app.auth.deps import CurrentUser, Db
from app.core.errors import ApiError, conflict
from app.core.ws import publish_event
from app.db.models import Chapter, Scene
from app.story import scenes

router = APIRouter(prefix="/stories", tags=["scenes"])


class ChapterIn(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    summary: str | None = Field(default=None, max_length=4000)


class SceneIn(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=200)
    background_ref: str | None = Field(default=None, max_length=500)
    portrait_ref: str | None = Field(default=None, max_length=500)
    chapter_id: int | None = Field(default=None, description="Open this scene inside an older chapter")


class ScenePatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=200)
    background_ref: str | None = Field(default=None, max_length=500)
    portrait_ref: str | None = Field(default=None, max_length=500)
    status: str | None = Field(default=None, description="'closed' ends the scene")


@router.get("/{story_id}/outline")
def get_outline(story_id: int, user: CurrentUser, db: Db) -> dict:
    """Everything the story is made of, oldest first, plus where it stands."""
    story = _get_visible_story(db, user, story_id)
    return {
        "story_id": story.id,
        "progress": scenes.progress(db, story.id),
        "chapters": scenes.outline(db, story.id),
    }


@router.post("/{story_id}/chapters", status_code=201)
def create_chapter(story_id: int, body: ChapterIn, user: CurrentUser, db: Db, request: Request) -> dict:
    """Start a new chapter. Closes the previous chapter and its open scene."""
    story = _get_visible_story(db, user, story_id)
    if story.status == "archived":
        raise conflict("story_archived", "Archive is read-only; unarchive the story first")
    chapter = scenes.next_chapter(db, story, title=body.title, summary=body.summary)
    scene = scenes.current_scene(db, story.id)
    publish_event(
        db,
        request.app.state.event_bus,
        "chapter.open",
        {"story_id": story.id, "chapter": chapter.position, "title": chapter.title},
    )
    return {"chapter": _chapter_out(db, chapter), "progress": scenes.progress(db, story.id)}


@router.post("/{story_id}/scenes", status_code=201)
def create_scene(story_id: int, body: SceneIn, user: CurrentUser, db: Db, request: Request) -> dict:
    """Open a scene. The one that was open is closed; a story has one at a time."""
    story = _get_visible_story(db, user, story_id)
    if story.status == "archived":
        raise conflict("story_archived", "Archive is read-only; unarchive the story first")
    previous = scenes.current_scene(db, story.id)
    try:
        scene = scenes.open_scene(
            db,
            story,
            title=body.title,
            location=body.location,
            background_ref=body.background_ref,
            portrait_ref=body.portrait_ref,
            chapter_id=body.chapter_id,
        )
    except ValueError as exc:
        raise ApiError("chapter_not_in_story", "That chapter is not part of this story", 404) from exc
    db.commit()
    bus = request.app.state.event_bus
    if previous is not None and previous.id != scene.id:
        publish_event(
            db, bus, "scene.close", {"story_id": story.id, "scene_id": previous.id}
        )
    publish_event(
        db,
        bus,
        "scene.open",
        {"story_id": story.id, "scene": scenes.scene_out(scene)},
    )
    return {"scene": scenes.scene_out(scene), "progress": scenes.progress(db, story.id)}


@router.patch("/{story_id}/scenes/{scene_id}")
def patch_scene(
    story_id: int, scene_id: int, body: ScenePatch, user: CurrentUser, db: Db, request: Request
) -> dict:
    """Rename a scene, set its place, or fill its image slots."""
    _get_visible_story(db, user, story_id)
    scene = db.get(Scene, scene_id)
    if scene is None or scene.story_id != story_id:
        raise ApiError("scene_not_found", "No such scene in this story", 404)
    values = body.model_dump(exclude_unset=True)
    if "status" in values and values["status"] not in (None, "open", "closed"):
        raise ApiError("bad_status", "A scene is 'open' or 'closed'", 400)
    for field in ("title", "location"):
        if field in values:
            text = str(values[field] or "").strip()
            setattr(scene, field, text[:200] or None)
    for field in ("background_ref", "portrait_ref"):
        if field in values:
            setattr(scene, field, values[field] or None)
    if values.get("status") == "closed":
        scenes.close_scene(db, scene)
    db.commit()
    return {"scene": scenes.scene_out(scene), "progress": scenes.progress(db, story_id)}


@router.post("/{story_id}/scenes/current/close")
def close_current_scene(story_id: int, user: CurrentUser, db: Db, request: Request) -> dict:
    """End the current scene without starting another one.

    The gap is allowed. A story can sit between scenes — the player closed a
    chapter and has not picked the next — and "no open scene" is a truer
    answer than pretending the old one is still running.
    """
    story = _get_visible_story(db, user, story_id)
    scene = scenes.close_scene(db, scenes.current_scene(db, story.id))
    db.commit()
    if scene is not None:
        publish_event(
            db, request.app.state.event_bus, "scene.close", {"story_id": story.id, "scene_id": scene.id}
        )
    return {"closed": scene is not None, "progress": scenes.progress(db, story.id)}


def _chapter_out(db, chapter: Chapter) -> dict:
    return {
        "id": chapter.id,
        "position": chapter.position,
        "title": chapter.title,
        "summary": chapter.summary,
        "status": chapter.status,
        "scenes": [scenes.scene_out(s) for s in chapter.scenes],
    }
