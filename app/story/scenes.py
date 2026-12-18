"""Chapters and scenes: the shape a story is told in.

This module owns grouping and nothing else. It never decides what happens in a
scene, does not know about models, and does not care whether a scene change
came from a player pressing a button or from a director model later on. That
separation is the point of building it in M2 while there is no director: the
client needs "resume Chapter 2" and an empty background slot now, and the
thing that fills them can arrive in M4 without a schema change.

Structure is created lazily and idempotently. A story with no chapters is not
an error state — `ensure_outline()` gives it one on the next turn, which keeps
story creation, the migration backfill and old saves on the same path.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chapter, Scene, Story, StoryTurn


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _next_position(db: Session, model, **filters) -> int:
    highest = db.scalar(
        select(func.max(model.position)).filter_by(**filters)  # type: ignore[arg-type]
    )
    return int(highest or 0) + 1


# ------------------------------------------------------------------- creation


def ensure_outline(db: Session, story: Story) -> tuple[Chapter, Scene]:
    """Return the story's first chapter and its open scene, creating them once."""
    chapter = db.scalar(
        select(Chapter).where(Chapter.story_id == story.id).order_by(Chapter.position)
    )
    if chapter is None:
        chapter = Chapter(
            story_id=story.id, position=1, title="Chapter 1", status="open"
        )
        db.add(chapter)
        db.flush()
    scene = current_scene(db, story.id) or _new_scene(db, story.id, chapter)
    return chapter, scene


def active(db: Session, story: Story) -> tuple[Chapter, Scene]:
    """Where the next turn belongs: an open scene, made if there is none.

    A story can be legitimately between scenes — the player closed the last
    one and has not picked the next — and the answer to "which scene does this
    turn happen in" cannot be a closed one. So a turn arriving with nothing
    open starts a fresh, untitled scene in the current chapter rather than
    filing the prose under a beat that already ended.
    """
    chapter = current_chapter(db, story.id)
    if chapter is None:
        return ensure_outline(db, story)
    scene = current_scene(db, story.id) or _new_scene(db, story.id, chapter)
    return chapter, scene


def _new_scene(db: Session, story_id: int, chapter: Chapter, **fields) -> Scene:
    scene = Scene(
        story_id=story_id,
        chapter_id=chapter.id,
        position=_next_position(db, Scene, chapter_id=chapter.id),
        status="open",
        opened_at_seq=_turn_count(db, story_id),
        **fields,
    )
    db.add(scene)
    db.flush()
    return scene


def prompt_hint(chapter: Chapter, scene: Scene) -> dict[str, Any]:
    """The one line the prompt needs about where we are.

    Deliberately smaller than `progress()`: the model gets the place, not the
    bookkeeping. A scene with no title and no location contributes nothing
    beyond the numbering, which is the honest state of a fresh story.
    """
    return {
        "chapter": chapter.position,
        "position": scene.position,
        "title": scene.title,
        "location": scene.location,
    }


def next_chapter(
    db: Session, story: Story, *, title: str | None = None, summary: str | None = None
) -> Chapter:
    """Open a new chapter. The previous one and its scenes are closed."""
    close_chapter(db, current_chapter(db, story.id))
    position = _next_position(db, Chapter, story_id=story.id)
    chapter = Chapter(
        story_id=story.id,
        position=position,
        title=(title or f"Chapter {position}").strip()[:200],
        summary=(summary or None),
        status="open",
    )
    db.add(chapter)
    db.flush()
    _new_scene(db, story.id, chapter)
    return chapter


def open_scene(
    db: Session,
    story: Story,
    *,
    title: str | None = None,
    location: str | None = None,
    background_ref: str | None = None,
    portrait_ref: str | None = None,
    chapter_id: int | None = None,
) -> Scene:
    """Start a scene. Only one scene is open per story, so the old one closes."""
    _, current = active(db, story)
    close_scene(db, current)

    if chapter_id is not None:
        chapter = db.get(Chapter, chapter_id)
        if chapter is None or chapter.story_id != story.id:
            raise ValueError("chapter_not_in_story")
    else:
        chapter = current_chapter(db, story.id) or ensure_outline(db, story)[0]
    return _new_scene(
        db,
        story.id,
        chapter,
        title=(title or None) and str(title).strip()[:200],
        location=(location or None) and str(location).strip()[:200],
        background_ref=(background_ref or None),
        portrait_ref=(portrait_ref or None),
    )


# ------------------------------------------------------------------ movement


def close_scene(db: Session, scene: Scene | None) -> Scene | None:
    if scene is not None and not isinstance(scene, Scene):
        # Handing this a Story instead used to fail quietly: the write landed on
        # the story row, the scene stayed open, and the story vanished from the
        # shelf because its status now said "closed".
        raise TypeError(f"close_scene takes a Scene, not a {type(scene).__name__}")
    if scene is None or scene.status == "closed":
        return scene
    scene.status = "closed"
    scene.closed_at = _now()
    db.flush()
    return scene


def close_chapter(db: Session, chapter: Chapter | None) -> Chapter | None:
    if chapter is not None and not isinstance(chapter, Chapter):
        raise TypeError(f"close_chapter takes a Chapter, not a {type(chapter).__name__}")
    if chapter is None:
        return None
    for scene in db.scalars(
        select(Scene).where(Scene.chapter_id == chapter.id, Scene.status == "open")
    ):
        close_scene(db, scene)
    if chapter.status != "closed":
        chapter.status = "closed"
    db.flush()
    return chapter


# -------------------------------------------------------------------- reads


def current_chapter(db: Session, story_id: int) -> Chapter | None:
    """The chapter with an open scene, else the highest-numbered one."""
    open_chapter = db.scalar(
        select(Chapter)
        .join(Scene, Scene.chapter_id == Chapter.id)
        .where(Chapter.story_id == story_id, Scene.status == "open")
        .order_by(Chapter.position.desc())
    )
    if open_chapter is not None:
        return open_chapter
    return db.scalar(
        select(Chapter)
        .where(Chapter.story_id == story_id)
        .order_by(Chapter.position.desc())
    )


def current_scene(db: Session, story_id: int) -> Scene | None:
    return db.scalar(
        select(Scene)
        .where(Scene.story_id == story_id, Scene.status == "open")
        .order_by(Scene.id.desc())
    )


def assign_turn(db: Session, story: Story, turn: StoryTurn) -> StoryTurn:
    """Put a turn in the open scene, creating the outline if this is turn one."""
    _, scene = active(db, story)
    turn.scene_id = scene.id
    return turn


def progress(db: Session, story_id: int) -> dict[str, Any]:
    """Where the story stands, for a resume-first launch.

    Numbers are 1-based positions, not ids: the client says "Chapter 2", and
    an internal id would be a detail the player has to translate. The open
    scene is the one exception, because the play screen has to name the row it
    is asking art for and a position cannot be PUT on. `scene_background_ref`
    rides along for the same reason: the screen that draws the picture is the
    screen that shows it, and pulling the whole outline to find out whether
    this scene already has one would be a second read for two fields.
    """
    chapter = current_chapter(db, story_id)
    scene = current_scene(db, story_id)
    story = db.get(Story, story_id)
    turns = _turn_count(db, story_id)
    return {
        "chapter": chapter.position if chapter else 0,
        "chapter_title": chapter.title if chapter else None,
        "scene": scene.position if scene else 0,
        "scene_id": scene.id if scene else None,
        "scene_title": scene.title if scene else None,
        "scene_location": scene.location if scene else None,
        "scene_background_ref": scene.background_ref if scene else None,
        # The newest picture filed for the story, whatever slot drew it: the
        # play screen shows the latest render, and the row keeps the order the
        # in-memory job registry would otherwise have to remember.
        "latest_art_ref": story.latest_art_ref if story else None,
        "latest_art_slot": story.latest_art_slot if story else None,
        "turns": turns,
    }


def progress_many(db: Session, story_ids: list[int]) -> dict[int, dict[str, Any]]:
    """`progress()` for a whole shelf of stories, in two queries.

    A library tile says "Chapter 2 · Scene 3". Asking for that one story at a
    time would turn thirty saves into a hundred queries on a server that may be
    a Pi, so the rules from `progress()` are replayed here in plain Python over
    one pass of rows: the chapter holding the open scene wins, otherwise the
    highest position. Same answers, one round trip, because both read the same
    rows the same way.
    """
    ids = [i for i in dict.fromkeys(story_ids) if i is not None]
    if not ids:
        return {}

    rows = db.execute(
        select(
            Scene.story_id,
            Scene.id,
            Scene.position,
            Scene.title,
            Scene.location,
            Scene.background_ref,
            Scene.status,
            Chapter.position,
            Chapter.title,
            Story.latest_art_ref,
            Story.latest_art_slot,
        )
        .join(Chapter, Scene.chapter_id == Chapter.id)
        .join(Story, Scene.story_id == Story.id)
        .where(Scene.story_id.in_(ids))
        .order_by(Scene.id)
    ).all()
    turn_counts = dict(
        db.execute(
            select(StoryTurn.story_id, func.count(StoryTurn.id))
            .where(StoryTurn.story_id.in_(ids))
            .group_by(StoryTurn.story_id)
        ).all()
    )

    highest: dict[int, tuple[int, str]] = {}
    opened: dict[int, tuple[int, str, dict[str, Any]]] = {}
    for (
        story_id,
        scene_row_id,
        position,
        title,
        location,
        background_ref,
        status,
        chapter_pos,
        chapter_title,
        latest_art_ref,
        latest_art_slot,
    ) in rows:
        if chapter_pos >= highest.get(story_id, (0, ""))[0]:
            highest[story_id] = (chapter_pos, chapter_title)
        if status == "open":
            # Rows come back oldest first, so the last open one is the current beat.
            opened[story_id] = (
                chapter_pos,
                chapter_title,
                {
                    "scene": position,
                    "scene_id": scene_row_id,
                    "scene_title": title,
                    "scene_location": location,
                    "scene_background_ref": background_ref,
                    "latest_art_ref": latest_art_ref,
                    "latest_art_slot": latest_art_slot,
                },
            )

    result: dict[int, dict[str, Any]] = {}
    for story_id in ids:
        chapter_pos, chapter_title = highest.get(story_id, (0, None))
        where = {
            "chapter": chapter_pos,
            "chapter_title": chapter_title,
            "scene": 0,
            "scene_id": None,
            "scene_title": None,
            "scene_location": None,
            "scene_background_ref": None,
            "latest_art_ref": None,
            "latest_art_slot": None,
            "turns": turn_counts.get(story_id, 0),
        }
        if story_id in opened:
            chapter_pos, chapter_title, scene = opened[story_id]
            where["chapter"] = chapter_pos
            where["chapter_title"] = chapter_title
            where.update(scene)
        result[story_id] = where
    return result


def outline(db: Session, story_id: int) -> list[dict[str, Any]]:
    """The whole structure, nested, oldest first."""
    chapters = db.scalars(
        select(Chapter)
        .where(Chapter.story_id == story_id)
        .order_by(Chapter.position, Chapter.id)
    )
    out: list[dict[str, Any]] = []
    for chapter in chapters:
        scenes = db.scalars(
            select(Scene)
            .where(Scene.chapter_id == chapter.id)
            .order_by(Scene.position, Scene.id)
        )
        out.append(
            {
                "id": chapter.id,
                "position": chapter.position,
                "title": chapter.title,
                "summary": chapter.summary,
                "status": chapter.status,
                "scenes": [scene_out(scene) for scene in scenes],
            }
        )
    return out


def scene_out(scene: Scene) -> dict[str, Any]:
    return {
        "id": scene.id,
        "chapter_id": scene.chapter_id,
        "position": scene.position,
        "title": scene.title,
        "location": scene.location,
        "background_ref": scene.background_ref,
        "portrait_ref": scene.portrait_ref,
        "status": scene.status,
        "opened_at_seq": scene.opened_at_seq,
    }


def _turn_count(db: Session, story_id: int) -> int:
    return int(
        db.scalar(select(func.count(StoryTurn.id)).where(StoryTurn.story_id == story_id))
        or 0
    )
