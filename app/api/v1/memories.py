"""Memory API — what the story remembers, and exactly what that costs a prompt.

Ownership is story visibility, same as state: if you can read the story you
can read and correct what it remembers about it, because a memory the player
cannot fix is a bug they have to live with.

`GET /memory/context` is the diagnostic that makes the whole layer testable by
hand: it returns the literal block a turn would be sent, with the budget it
used and how it was retrieved. When a player says "the GM forgot X", this
answers whether X was ever offered.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.v1.stories import _get_visible_story
from app.auth.deps import CurrentUser, Db
from app.core.errors import ApiError, not_found
from app.db.models import StoryTurn
from app.story import memory as rules
from app.story import memory_service as ms

router = APIRouter(prefix="/stories", tags=["memory"])

_MAX_TEXT = rules.MAX_TEXT


class MemoryIn(BaseModel):
    text: str = Field(min_length=1, max_length=_MAX_TEXT + 200)
    kind: str = Field(default="fact", max_length=16)
    importance: int = Field(default=5, ge=rules.MIN_IMPORTANCE, le=rules.MAX_IMPORTANCE)
    pinned: bool = False


class MemoryPatch(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=_MAX_TEXT + 200)
    kind: str | None = Field(default=None, max_length=16)
    importance: int | None = Field(default=None, ge=rules.MIN_IMPORTANCE, le=rules.MAX_IMPORTANCE)
    pinned: bool | None = None


def _reject(out: dict) -> None:
    if out.get("status") == "rejected":
        raise ApiError(
            out.get("reason", "invalid_memory"),
            "A memory needs at least 8 characters of usable text.",
            422,
        )


@router.get("/{story_id}/memories")
def list_memories(
    story_id: int,
    user: CurrentUser,
    db: Db,
    kind: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict:
    story = _get_visible_story(db, user, story_id)
    rows = ms.list_memories(db, story.id, kind=kind, q=q, limit=limit, offset=offset)
    return {
        "memories": [ms.memory_out(r) for r in rows],
        "total": ms.count_memories(db, story.id),
        "index": ms.index_status(db),
        "kinds": list(rules.MEMORY_KINDS),
    }


@router.post("/{story_id}/memories")
async def add_memory(
    story_id: int, body: MemoryIn, user: CurrentUser, db: Db, request: Request, response: Response
) -> dict:
    story = _get_visible_story(db, user, story_id)
    out = await ms.remember(
        db,
        request.app.state.event_bus,
        story.id,
        text=body.text,
        kind=body.kind,
        importance=body.importance,
        pinned=body.pinned,
        source="player",
        gateway=request.app.state.gateway,
    )
    _reject(out)
    if out["status"] == "created":
        response.status_code = 201
    return out


@router.patch("/{story_id}/memories/{memory_id}")
async def patch_memory(
    story_id: int,
    memory_id: int,
    body: MemoryPatch,
    user: CurrentUser,
    db: Db,
    request: Request,
) -> dict:
    story = _get_visible_story(db, user, story_id)
    out = await ms.update_memory(
        db,
        request.app.state.event_bus,
        story.id,
        memory_id,
        text=body.text,
        kind=body.kind,
        importance=body.importance,
        pinned=body.pinned,
        gateway=request.app.state.gateway,
    )
    if out["status"] == "missing":
        raise not_found("memory_not_found", "No such memory in this story")
    _reject(out)
    return out


@router.delete("/{story_id}/memories/{memory_id}")
def delete_memory(
    story_id: int, memory_id: int, user: CurrentUser, db: Db, request: Request
) -> dict:
    story = _get_visible_story(db, user, story_id)
    if not ms.delete_memory(db, request.app.state.event_bus, story.id, memory_id):
        raise not_found("memory_not_found", "No such memory in this story")
    return {"deleted": True, "memory_id": memory_id}


@router.get("/{story_id}/memory/context")
async def memory_context(
    story_id: int, user: CurrentUser, db: Db, request: Request, q: str = "", budget: int = rules.DEFAULT_BUDGET
) -> dict:
    """The exact block a turn would be given for this query."""
    story = _get_visible_story(db, user, story_id)
    block, meta = await ms.retrieve(
        db, story.id, q, gateway=request.app.state.gateway, budget=budget
    )
    return {"query": q, "block": block, "budget": budget, **meta}


@router.get("/{story_id}/memory/status")
def memory_status(story_id: int, user: CurrentUser, db: Db) -> dict:
    story = _get_visible_story(db, user, story_id)
    rows = ms.list_memories(db, story.id, limit=200)
    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
    return {
        "total": ms.count_memories(db, story.id),
        "by_kind": by_kind,
        "pinned": sum(1 for r in rows if r.pinned),
        "embedded": sum(1 for r in rows if r.embedding),
        "limit": rules.MAX_MEMORIES,
        "cursor": ms.cursor(db, story.id),
        "index": ms.index_status(db),
    }


@router.post("/{story_id}/memory/reindex")
async def reindex(story_id: int, user: CurrentUser, db: Db, request: Request) -> dict:
    """Re-embed every memory with the embedder configured right now."""
    story = _get_visible_story(db, user, story_id)
    return await ms.reindex(db, story.id, request.app.state.gateway)


@router.post("/{story_id}/memory/extract")
async def extract_now(story_id: int, user: CurrentUser, db: Db, request: Request) -> dict:
    """Run the extraction job on demand, ignoring the turn cadence."""
    story = _get_visible_story(db, user, story_id)
    turn_ids = [
        r[0]
        for r in db.execute(
            select(StoryTurn.id)
            .where(StoryTurn.story_id == story.id)
            .order_by(StoryTurn.seq.desc())
            .limit(ms.EXTRACT_WINDOW_TURNS)
        )
    ]
    if not turn_ids:
        return {"extracted": 0, "turns": 0}
    count = await ms.extract(
        db, request.app.state.event_bus, story.id, request.app.state.gateway, turn_ids=turn_ids
    )
    return {"extracted": count, "turns": len(turn_ids)}
