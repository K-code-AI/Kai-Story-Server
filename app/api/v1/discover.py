"""Discovery — the shelf this server offers to everybody in the house.

Two questions live here, and neither of them is asked about a story the reader
owns. *What is out there* is the grid: published cards, newest share first, with
the genres that currently hold something. *May I start from that tile* is the
fork. Both belong in this file rather than the story routes because the story
routes' whole idea is ownership, and a reader has none here — they are looking at
a card somebody chose to show, and then at a story of their own.

Which is also why nothing on this router can read a shared story's turns. The
card is the shared thing; the pages stay with the person who played them.
"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from sqlalchemy import select

from app.api.v1.stories import _run_turn, _story_out, _turn_out
from app.auth.deps import CurrentUser, Db
from app.core.errors import not_found
from app.db.models import Story, User
from app.story import discovery

router = APIRouter(prefix="/discover", tags=["discover"])


@router.get("")
def browse(
    user: CurrentUser,
    db: Db,
    genre: str | None = Query(default=None, max_length=60),
    tag: str | None = Query(default=None, max_length=40),
    q: str | None = Query(default=None, max_length=120),
    sort: str = Query(default="recent", pattern="^(recent|updated|turns)$"),
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    """Every story somebody chose to share, newest share first.

    Your own shared stories are in here too, marked `mine`, because the shelf an
    author is curious about is the one a stranger sees. `genres` comes back with
    the page so the filter chips are the genres that hold stories right now
    rather than a list of words a grid may have nothing to answer with.
    """
    items, total = discovery.browse(
        db,
        viewer_id=user.id,
        genre=genre,
        tag=tag,
        q=q,
        sort=sort,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "genres": discovery.facets(db)}


def _shared_story(db, story_id: int) -> Story:
    """A story the shelf is handing out, or nothing.

    One answer for "no such story" and "nobody shared that one": the ids of this
    server's private stories are not a thing an account may probe by asking. And
    not `_get_visible_story` from the story routes — a reader has no claim on the
    story. They are about to own one of their own.
    """
    story = db.get(Story, story_id)
    if story is None or not story.published or story.status != "open":
        raise not_found("not_shared", "No shared story with that id")
    return story


def _username(db, user_id: int) -> str | None:
    return (
        db.execute(select(User.username).where(User.id == user_id))
        .scalar_one_or_none()
    )


@router.post("/{story_id}/play", status_code=201)
async def start_from_shared(
    story_id: int, user: CurrentUser, db: Db, request: Request
) -> dict:
    """Tap a tile: this starts the reader's story, not the author's.

    The fork is a new story by the person tapping, opened with a turn of their
    own, carrying the card it came from and nothing behind it — see
    `discovery.fork` for why a world pointer never crosses over. `credit` is in
    the answer so the screen can say whose telling this is a branch of from the
    first line, which is the whole difference between sharing and being copied.
    """
    source = _shared_story(db, story_id)
    story = discovery.fork(db, source, user.id)
    db.commit()
    db.refresh(story)
    opening = await _run_turn(request, story.id, None, user.id)
    return {
        "story": _story_out(story),
        "opening": _turn_out(opening),
        "credit": {
            "story_id": source.id,
            "title": source.title,
            "creator": _username(db, source.owner_id),
        },
    }
