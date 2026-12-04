"""Discovery — the shelf this server offers to everybody in the house.

Two questions live here, and neither of them is asked about a story the reader
owns. *What is out there* is the grid: published cards, newest share first, with
the genres that currently hold something. *May I start from that tile* is the
fork. Both belong in this file rather than the story routes because the story
routes' whole idea is ownership, and a reader has none here — they are looking at
a card somebody chose to show, and then at a story of their own.

Which is also why nothing on this router can read a shared story's turns. The
card is the shared thing; the pages stay with the person who played them.

Characters sit on the same shelf under a different rule, because a character has
no pages to keep: the row *is* the card, and a card is the thing players have
always handed each other. So `/discover/characters` shares a card whole and
`/add` copies it into the reader's library outright — see `discovery` for why an
added character could never be a pointer at somebody else's row.
"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request, Response
from sqlalchemy import select

from app.api.v1.characters import _character_out
from app.api.v1.stories import _run_turn, _story_out, _turn_out
from app.auth.deps import CurrentUser, Db
from app.core.errors import conflict, not_found
from app.db.models import Character, Story, User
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
    if not _account_active(db, story.owner_id):
        raise not_found("not_shared", "No shared story with that id")
    return story


def _account_active(db, user_id: int) -> bool:
    """Whether the household still counts this account as in use.

    The grid already hides a switched-off account's cards; this is the same rule
    on the door, so a shelf that stopped showing something cannot still be
    entered by somebody who remembered its id."""
    return (
        db.execute(
            select(User.disabled).where(User.id == user_id)
        ).scalar_one_or_none()
        is False
    )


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


@router.get("/characters")
def browse_characters(
    user: CurrentUser,
    db: Db,
    tag: str | None = Query(default=None, max_length=40),
    q: str | None = Query(default=None, max_length=120),
    sort: str = Query(default="recent", pattern="^(recent|updated)$"),
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    """Every character somebody chose to share.

    A tile is a face, a name and a line about them; the rest of the card is one
    request away. `sort` has no `turns` because a character has none, and a
    column of zeroes would be a statistic about nothing. `tags` are the ones with
    something under them right now, so no chip on this page can lead to an empty
    grid.
    """
    items, total = discovery.browse_characters(
        db,
        viewer_id=user.id,
        tag=tag,
        q=q,
        sort=sort,
        limit=limit,
        offset=offset,
    )
    return {
        "items": items,
        "total": total,
        "tags": discovery.character_facets(db),
    }


def _shared_character(db, character_id: int) -> Character:
    character = db.get(Character, character_id)
    if character is None or not character.published:
        raise not_found("not_shared", "No shared character with that id")
    if not _account_active(db, character.owner_id):
        raise not_found("not_shared", "No shared character with that id")
    return character


@router.get("/characters/{character_id}")
def shared_character(character_id: int, user: CurrentUser, db: Db) -> dict:
    """The whole card, for the person deciding whether to invite her along.

    `added` answers the question a reader is actually asking on this page — do I
    already have her — which is also why the answer is not simply the library's
    `_character_out`: that one reports ownership housekeeping a receiver has no
    claim on, and this one reports none.
    """
    character = _shared_character(db, character_id)
    return {
        **discovery.shared_character_card(character),
        "creator": _username(db, character.owner_id),
        "added": discovery.copy_of(db, character.id, user.id) is not None,
    }


@router.post("/characters/{character_id}/add", status_code=201)
def add_character(
    character_id: int,
    user: CurrentUser,
    db: Db,
    response: Response,
) -> dict:
    """Copy a shared card into the reader's own library.

    A copy, not a borrow: from here she is edited, tagged and put into stories by
    the person who added her, and the author coming down from the shelf changes
    nothing for her. The second tap on the same tile answers 200 with the copy
    that already exists rather than writing a second identical row, because the
    person who double-taps should not have to hunt down and delete the evidence.
    """
    source = _shared_character(db, character_id)
    if source.owner_id == user.id:
        raise conflict(
            "already_yours",
            "This card is already yours. Adding is for cards you did not write.",
        )
    character, already = discovery.add_shared_character(db, source, user.id)
    db.commit()
    db.refresh(character)
    if already:
        response.status_code = 200
    return {
        "character": _character_out(character),
        "already": already,
        "credit": {
            "character_id": source.id,
            "name": source.name,
            "creator": _username(db, source.owner_id),
        },
        "message": (
            "You already have her from this card."
            if already
            else "She is in your library now, and stays there even if this card "
            "comes down."
        ),
    }

