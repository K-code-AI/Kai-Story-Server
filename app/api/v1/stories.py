"""Story API v1 — create, browse, play.

POST endpoints run the turn synchronously (the HTTP response is the final
turn) while WS clients watch `turn.delta` for live streaming. That keeps
the play loop robust even with no socket connected.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.auth.deps import CurrentUser, Db
from app.core.errors import forbidden, not_found
from app.db.models import Story, StoryTurn
from app.story import discovery, scenes
from app.story.engine import play_turn

router = APIRouter(prefix="/stories", tags=["stories"])


class StoryCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    premise: str | None = Field(default=None, max_length=4000)
    character_name: str | None = Field(default=None, max_length=120)
    tone: str | None = Field(default=None, max_length=200)
    world_id: int | None = None
    character_id: int | None = None
    genre: str | None = Field(default=None, max_length=60)
    tags: list[str] = Field(default_factory=list, max_length=12)


class GenerateStartIn(BaseModel):
    """The mood a generated start comes from, plus the knobs the player turned.

    Empty means 'surprise me' everywhere; the choices are wishes, not orders —
    the seed prompt folds them in and the model still invents.
    """

    vibe: str = Field(default="", max_length=500)
    tone: str = Field(default="", max_length=60)
    genre: str = Field(default="", max_length=60)
    # Where the story stands and who the player is in it: two more wishes the
    # seed prompt folds in, so the dropdowns shape the world, not just its mood.
    setting: str = Field(default="", max_length=120)
    role: str = Field(default="", max_length=120)


class StoryPatch(BaseModel):
    """Library-card metadata. Not a way to rewrite the story itself.

    `cover_image` is a storage ref (`data:...`) that stays empty until image
    generation lands in M4; setting it by hand is allowed so a person can put
    their own picture on a shelf tile today.

    `auto_art` is the switch on that tile: Kai draws the scene on screen when a
    turn ends, unless this story says otherwise. A story nobody illustrated is a
    story someone chose, not a story the machine forgot.
    """

    title: str | None = Field(default=None, min_length=1, max_length=200)
    tone: str | None = Field(default=None, max_length=200)
    genre: str | None = Field(default=None, max_length=60)
    tags: list[str] | None = Field(default=None, max_length=12)
    cover_image: str | None = Field(default=None, max_length=500)
    auto_art: bool | None = Field(default=None)


def _clean_tags(values: list[str] | None) -> list[str]:
    """Trim, drop blanks, dedupe case-insensitively, keep first-seen order.

    Tags are typed by hand on a library screen, so "Sci-fi" and "sci-fi"
    arriving as two chips is a bug the server can afford to fix once instead
    of every client filtering the same list.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in values or []:
        tag = str(raw).strip()[:40]
        if not tag or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        out.append(tag)
    return out


class TurnCreate(BaseModel):
    action: str | None = Field(default=None, max_length=4000)  # None = opening


def _story_out(
    s: Story, last_line: str | None = None, progress: dict | None = None
) -> dict:
    return {
        "id": s.id,
        "title": s.title,
        "premise": s.premise,
        "character_name": s.character_name,
        "tone": s.tone,
        "world_id": s.world_id,
        "character_id": s.character_id,
        "genre": s.genre,
        "tags": list(s.tags or []),
        "cover_image": s.cover_image,
        "auto_art": bool(s.auto_art),
        # Not a boolean a player can guess at: a shelf tile that is quietly
        # shared is a privacy bug wearing a library feature.
        "published": bool(s.published),
        "published_at": s.published_at.isoformat() if s.published_at else None,
        "status": s.status,
        "created_at": s.created_at.isoformat(),
        "updated_at": s.updated_at.isoformat(),
        "last_line": last_line,
        # Null when the caller did not ask: a shelf needs it, a save response
        # does not, and guessing it would cost a query nobody wanted.
        "progress": progress,
    }


def _turn_out(t: StoryTurn) -> dict:
    return {
        "id": t.id,
        "seq": t.seq,
        "scene_id": t.scene_id,
        "user_input": t.user_input,
        "narrative": t.narrative,
        "choices": t.choices or [],
        "art": t.art or [],
        "model": t.model,
        "created_at": t.created_at.isoformat(),
    }


def _get_visible_story(db, user, story_id: int) -> Story:
    story = db.get(Story, story_id)
    if story is None:
        raise not_found("story_not_found", "No such story")
    if user.role != "admin" and story.owner_id != user.id:
        raise forbidden("not_your_story", "This story belongs to another player")
    return story


async def _run_turn(request: Request, story_id: int, action: str | None, user_id: int):
    """play_turn is async; TestClient/uvicorn both give us a running loop."""
    return await play_turn(request.app, story_id, action, user_id)


_START_SYSTEM = (
    "You seed stories for an interactive fiction platform. From the mood given, "
    "invent exactly one story to begin: a title (at most eight words), a premise "
    "(two to four sentences, second person, saying what the player can do and "
    "what stands in the way), a tone (one of: dark fantasy, science fiction, "
    "horror, romance, swashbuckling, cozy, absurd — or an empty string), and a "
    "genre (a few words). Reply with JSON only: "
    '{"title": "...", "premise": "...", "tone": "...", "genre": "..."}'
)


def _start_spec_from(text: str) -> dict[str, str]:
    """Pull the four fields out of whatever the model answered.

    json_contract asks for JSON, but models wrap it in fences or talk before
    it; the first brace to the last is the answer, and anything else is a
    failure said out loud rather than a story named 'None'.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise forbidden("generation_failed", "The story seed did not come back as JSON")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise forbidden("generation_failed", f"The story seed did not parse: {exc}") from exc
    if not isinstance(data, dict):
        raise forbidden("generation_failed", "The story seed is not an object")
    title = str(data.get("title") or "").strip()[:200]
    if not title:
        raise forbidden("generation_failed", "The story seed came back without a title")
    return {
        "title": title,
        "premise": str(data.get("premise") or "").strip()[:4000] or None,
        "tone": str(data.get("tone") or "").strip()[:200] or None,
        "genre": str(data.get("genre") or "").strip()[:60] or None,
    }


async def _start_spec(request: Request, body: GenerateStartIn, user_id: int) -> dict[str, str]:
    """Ask the narrative model for a start, and keep what it invents.

    The mood is the wish; tone and genre are the knobs the player turned
    beforehand, folded into the same ask so the model invents within them.
    """
    wish = body.vibe.strip() or "Surprise me."
    if body.tone.strip():
        wish += f"\nTone: {body.tone.strip()}."
    if body.genre.strip():
        wish += f"\nGenre: {body.genre.strip()}."
    if body.setting.strip():
        wish += f"\nSetting: {body.setting.strip()}."
    if body.role.strip():
        wish += f"\nYour role: {body.role.strip()}."
    result = await request.app.state.gateway.generate(
        "narrative",
        [
            {"role": "system", "content": _START_SYSTEM},
            {"role": "user", "content": wish},
        ],
        user_id=user_id,
        json_contract=True,
    )
    return _start_spec_from(result.text)


@router.get("")
def list_stories(user: CurrentUser, db: Db) -> dict:
    stmt = select(Story).where(Story.status == "open")
    if user.role != "admin":
        stmt = stmt.where(Story.owner_id == user.id)
    stories = list(
        db.execute(stmt.order_by(Story.updated_at.desc(), Story.id.desc())).scalars()
    )
    # One cheap last-line lookup per story; the shelf position comes in one
    # batched pass instead, because that one grows with every chapter.
    progresses = scenes.progress_many(db, [s.id for s in stories])
    out = []
    for s in stories:
        last = db.execute(
            select(StoryTurn.narrative)
            .where(StoryTurn.story_id == s.id)
            .order_by(StoryTurn.seq.desc())
            .limit(1)
        ).scalar_one_or_none()
        out.append(_story_out(s, (last or "")[:140] or None, progresses.get(s.id)))
    return {"items": out, "total": len(out)}


@router.post("", status_code=201)
async def create_story(body: StoryCreate, user: CurrentUser, db: Db, request: Request) -> dict:
    from app.api.v1.characters import _get_visible_character
    from app.api.v1.worlds import _get_visible_world

    if body.world_id is not None:
        _get_visible_world(db, user, body.world_id)
    if body.character_id is not None:
        _get_visible_character(db, user, body.character_id)
    story = Story(
        owner_id=user.id,
        title=body.title.strip(),
        premise=(body.premise or "").strip() or None,
        character_name=(body.character_name or "").strip() or None,
        tone=(body.tone or "").strip() or None,
        world_id=body.world_id,
        character_id=body.character_id,
        genre=(body.genre or "").strip() or None,
        tags=_clean_tags(body.tags),
    )
    db.add(story)
    db.commit()
    db.refresh(story)
    opening = await _run_turn(request, story.id, None, user.id)
    return {"story": _story_out(story), "opening": _turn_out(opening)}


@router.post("/generate-start", status_code=201)
async def generate_start(body: GenerateStartIn, user: CurrentUser, db: Db, request: Request) -> dict:
    """No card, no premise, no title: describe a mood and Kai invents the start.

    The same door as a hand-written story — the story row it makes is an
    ordinary one, and the opening turn runs the moment it exists.
    """
    spec = await _start_spec(request, body, user.id)
    story = Story(
        owner_id=user.id,
        title=spec["title"],
        premise=spec["premise"],
        tone=spec["tone"],
        genre=spec["genre"],
    )
    db.add(story)
    db.commit()
    db.refresh(story)
    opening = await _run_turn(request, story.id, None, user.id)
    return {"story": _story_out(story), "opening": _turn_out(opening)}


@router.get("/{story_id}")
def get_story(story_id: int, user: CurrentUser, db: Db) -> dict:
    story = _get_visible_story(db, user, story_id)
    turns = list(
        db.execute(
            select(StoryTurn).where(StoryTurn.story_id == story_id).order_by(StoryTurn.seq)
        ).scalars()
    )
    return {
        "story": _story_out(story, progress=scenes.progress(db, story_id)),
        "turns": [_turn_out(t) for t in turns],
        # Whose telling this branched from, when it did. Read here rather than
        # on the shelf because this is the screen where it is worth a line, and
        # a list of eighty tiles is not worth eighty lookups.
        "origin": discovery.credit(db, story),
    }


@router.post("/{story_id}/turns")
async def add_turn(story_id: int, body: TurnCreate, user: CurrentUser, db: Db, request: Request) -> dict:
    story = _get_visible_story(db, user, story_id)
    if story.status != "open":
        raise forbidden("story_archived", "This story is archived")
    turn = await _run_turn(request, story_id, (body.action or "").strip() or None, user.id)
    if turn.raw.startswith("__error__"):
        # Generation failed — surface as an error envelope, keep the audit row.
        from app.core.errors import ApiError

        raise ApiError("generation_failed", turn.raw.removeprefix("__error__")[:400], 502)
    return {"turn": _turn_out(turn)}


@router.patch("/{story_id}")
def update_story(story_id: int, body: StoryPatch, user: CurrentUser, db: Db) -> dict:
    """Edit the shelf metadata of a story."""
    story = _get_visible_story(db, user, story_id)
    values = body.model_dump(exclude_unset=True)
    if "tags" in values:
        story.tags = _clean_tags(values["tags"])
    for field in ("title", "tone", "genre", "cover_image"):
        if field in values:
            text = str(values[field] or "").strip()
            setattr(story, field, text[: (500 if field == "cover_image" else 200)] or None)
    if "auto_art" in values:
        story.auto_art = bool(values["auto_art"])
    db.commit()
    db.refresh(story)
    return _story_out(story)


@router.post("/{story_id}/archive")
def archive_story(story_id: int, user: CurrentUser, db: Db) -> dict:
    story = _get_visible_story(db, user, story_id)
    story.status = "archived"
    db.commit()
    return {"ok": True, "status": "archived"}


@router.delete("/{story_id}")
def delete_story(story_id: int, user: CurrentUser, db: Db) -> dict:
    """Take the story off the shelf for good.

    Archive puts it away; this erases it — turns, chapters, scenes, states and
    memories with it, which every table already cascades on. The shelf had a
    load button and no way back, so a story you finished played forever.
    """
    story = _get_visible_story(db, user, story_id)
    db.delete(story)
    db.commit()
    return {"ok": True}


@router.post("/{story_id}/publish")
def publish_story(story_id: int, user: CurrentUser, db: Db) -> dict:
    """Put this story's card on the shelf every other account can browse.

    What leaves the house is the card — title, premise, genre, tags, cover, the
    author's username — and the answer says so out loud, because a button that
    shares things should not make the person pressing it remember a spec. The
    turns stay home: they were written to one player, not to an audience.
    """
    story = _get_visible_story(db, user, story_id)
    if story.status != "open":
        raise forbidden(
            "story_archived",
            "This story is put away, not finished — share one you are still playing.",
        )
    discovery.publish(db, story)
    db.commit()
    db.refresh(story)
    return {**_story_out(story), "message": discovery.SHARED_WORDS}


@router.delete("/{story_id}/publish")
def unpublish_story(story_id: int, user: CurrentUser, db: Db) -> dict:
    """Take the card down. Twice in a row is not an error: the second tap means
    the same thing as the first, which is that nobody new finds it here."""
    story = _get_visible_story(db, user, story_id)
    discovery.unpublish(db, story)
    db.commit()
    db.refresh(story)
    return {**_story_out(story), "message": "Taken down. Only you can find it now."}
