"""What a story looks like to somebody who did not write it.

Publishing shares the card, not the pages: title, premise, genre, tags, cover,
and who made it. The transcript stays with its author on purpose. A turn is
written *to* the player who asked for it — their choices, their invented details,
the things they said to the GM and not to an audience — and handing that to a
stranger reads their private play back to them as though it were publishable.
A reader who likes a tile starts their own telling of the same setup, which is
also the only version whose state anyone owns.

Two rules keep the grid honest about what is actually playable. An archived
story leaves the shelf: putting a story away is the author saying it is done
with, and a tile that opens a story nobody can add to is a broken promise twice
over. And a story whose account has been switched off leaves it too — the
disable is the household saying *this account is not in use*, and its stories
should not stay out here as the one thing still speaking for it.
"""

from __future__ import annotations

from sqlalchemy import String, cast, func, select
from sqlalchemy.orm import Session

from app.db.models import Story, StoryTurn, User, utcnow

#: What a person is agreeing to when they press "share". Said back to them in
#: the response so the UI can quote the server instead of paraphrasing it.
SHARED_WORDS = (
    "The title, premise, genre, tags, cover and your username are on the shelf. "
    "What happens inside the story is not."
)


def _turn_count():
    """Correlated count of turns, so a browse page says how deep a story goes.

    A tile with no number is a tile a reader cannot price. One subquery per
    page is cheap next to the render of the covers it is standing in for.
    """
    return (
        select(func.count(StoryTurn.id))
        .where(StoryTurn.story_id == Story.id)
        .correlate(Story)
        .scalar_subquery()
    )


def publish(db: Session, story: Story) -> Story:
    story.published = True
    story.published_at = utcnow()
    db.flush()
    return story


def unpublish(db: Session, story: Story) -> Story:
    """Take it off the shelf. The story itself is untouched, and so is the date
    it was last out there: taken down is not the same as never shared."""
    story.published = False
    db.flush()
    return story


def _filtered(
    genre: str | None, tag: str | None, q: str | None
):
    turns = _turn_count()
    stmt = (
        select(Story, User.username, turns.label("turns"))
        .join(User, User.id == Story.owner_id)
        .where(
            Story.published.is_(True),
            Story.status == "open",
            User.disabled.is_(False),
        )
    )
    if genre:
        stmt = stmt.where(func.lower(Story.genre) == genre.strip().lower())
    if tag:
        # Tags live in a JSON column, and SQLite will not ask a JSON array
        # "do you contain this, ignoring case" in a plain WHERE. The match runs
        # on the serialized form with both quote marks, so `sci` cannot match
        # inside `"sci-fi"`. Case folding happens in SQL, which folds ASCII
        # letters and nothing more — close enough for a filter chip a reader
        # taps off the same list the author typed into.
        stmt = stmt.where(cast(Story.tags, String).ilike(f'%"{tag.strip()}"%'))
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(Story.title.ilike(like) | Story.premise.ilike(like))
    return stmt, turns


def browse(
    db: Session,
    *,
    viewer_id: int | None = None,
    genre: str | None = None,
    tag: str | None = None,
    q: str | None = None,
    sort: str = "recent",
    limit: int = 24,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """The shelf: published stories, newest share first, with who made them."""
    stmt, turns = _filtered(genre, tag, q)
    total = db.execute(
        select(func.count()).select_from(stmt.subquery())
    ).scalar_one()
    order = {
        "recent": Story.published_at.desc(),
        "updated": Story.updated_at.desc(),
        "turns": turns.desc(),
    }.get(sort, Story.published_at.desc())
    rows = db.execute(
        stmt.order_by(order, Story.id.desc()).limit(limit).offset(offset)
    ).all()
    items = [
        {
            "id": s.id,
            "title": s.title,
            "premise": s.premise,
            "genre": s.genre,
            "tags": list(s.tags or []),
            "cover_image": s.cover_image,
            "creator": username,
            "turns": turn_count,
            "published_at": s.published_at.isoformat() if s.published_at else None,
            "mine": viewer_id is not None and s.owner_id == viewer_id,
        }
        for s, username, turn_count in rows
    ]
    return items, int(total)


def fork(db: Session, source: Story, owner_id: int) -> Story:
    """Start a reader's own telling from a shared card.

    The fork gets exactly what the shelf showed: title, premise, the character's
    name as a word, tone, genre, tags, cover. Not `world_id`, not `character_id`.
    Those are pointers into somebody else's library, and a fork that carried one
    would pull the author's lorebook into a story they never agreed to share —
    the card was a summary of a world, and a summary is all the reader was ever
    handed. The name goes across as text, which is what a name is.

    The tags come over as a copy, not the same list: a JSON column written
    through two rows is one tag list wearing two stories, and the first reader
    to add a tag would rename the author's.
    """
    story = Story(
        owner_id=owner_id,
        forked_from=source.id,
        title=source.title,
        premise=source.premise,
        character_name=source.character_name,
        tone=source.tone,
        genre=source.genre,
        tags=list(source.tags or []),
        cover_image=source.cover_image,
    )
    db.add(story)
    db.flush()
    return story


def credit(db: Session, story: Story) -> dict | None:
    """Whose telling this is a branch of, or None if it is entirely theirs.

    The credit outlives the original's place on the shelf — taking a card down
    does not un-borrow it — but not the row itself, which is what the
    `SET NULL` on the pointer is for.
    """
    if not story.forked_from:
        return None
    row = db.execute(
        select(Story.title, User.username)
        .join(User, User.id == Story.owner_id)
        .where(Story.id == story.forked_from)
    ).first()
    if row is None:
        return None
    return {"story_id": story.forked_from, "title": row[0], "creator": row[1]}


def facets(db: Session) -> list[dict]:
    """The genres worth offering as chips, biggest first.

    Only what is actually on the shelf: a filter list copied out of a fixed
    vocabulary would offer "Horror" on a Tuesday and a dead grid. A story with
    no genre sets none, and "no genre" is not a thing anybody filters by.
    """
    rows = db.execute(
        select(Story.genre, func.count())
        .where(Story.published.is_(True), Story.status == "open")
        .where(Story.genre.isnot(None))
        .group_by(Story.genre)
        .order_by(func.count().desc(), Story.genre.asc())
    ).all()
    return [{"genre": genre, "count": int(count)} for genre, count in rows]
