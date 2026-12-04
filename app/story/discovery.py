"""What a story, a character or a world looks like to somebody who did not write it.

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

A shared character follows the same shape and a different line. A story has
pages and a character does not: the row *is* the card, and a card is the thing
people have always handed each other. So publishing a character shares what she
is made of — description, personality, greeting, example lines, stats — because
a tile that offered a name and a face and then handed over a stranger would be
a shelf of hollow people. What stays home is `source_meta`: the provenance of
the file the author imported, which says nothing about the character and
everything about where the author's copy came from.

A world travels the same way, for the same reason: a setting has no pages
either — its rules and its lore are precisely the thing you would ask another
player for. What a world adds to the problem is that its lore is not one blob.
An entry's trigger words, its place in the book and its off switch are the
author's working, and an import that flattened them into prose would hand over
the words and lose the machine, which is the defect the lorebook import was
built to avoid. So the copy keeps all of it, entry by entry, and holds back the
same one thing: the fingerprint and the unacted knobs of the file the author
downloaded, which are history about a file the reader never saw.
"""

from __future__ import annotations

from collections import Counter

from sqlalchemy import String, cast, func, select
from sqlalchemy.orm import Session

from app.db.models import Character, LoreEntry, Story, StoryTurn, User, World, utcnow

#: What a person is agreeing to when they press "share". Said back to them in
#: the response so the UI can quote the server instead of paraphrasing it.
SHARED_WORDS = (
    "The title, premise, genre, tags, cover and your username are on the shelf. "
    "What happens inside the story is not."
)

#: Same sentence for a character, for the same reason: a button that shares
#: things says what left the house, so nobody has to remember a spec to press it
#: safely. A character is the whole card, so the card is what travels — the one
#: thing held back is provenance, which describes the author's file and not her.
CHARACTER_SHARED_WORDS = (
    "Everything this character is made of — description, personality, greeting, "
    "example lines, stats, tags and portrait — is on the shelf, with your "
    "username. Where the card came from is not."
)

#: A world is shared the way a character is — the whole thing, because a setting
#: you cannot read is not a setting anybody can use — with the same one
#: exception. The "words that bring each one up" part is in the sentence on
#: purpose: an entry's keys are what makes a lorebook behave like itself, and a
#: person pressing this should know their trigger words are going out too.
WORLD_SHARED_WORDS = (
    "Everything this setting is made of — its rules, its lore entries and the "
    "words that bring each one up — is on the shelf, with your username. Where "
    "the book came from is not."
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
        .join(User, User.id == Story.owner_id)
        .where(
            Story.published.is_(True),
            Story.status == "open",
            User.disabled.is_(False),
        )
        .where(Story.genre.isnot(None))
        .group_by(Story.genre)
        .order_by(func.count().desc(), Story.genre.asc())
    ).all()
    return [{"genre": genre, "count": int(count)} for genre, count in rows]


def publish_character(db: Session, character: Character) -> Character:
    character.published = True
    character.published_at = utcnow()
    db.flush()
    return character


def unpublish_character(db: Session, character: Character) -> Character:
    """The card comes down; the date it was last out there stays, for the same
    reason a story keeps its own. Taken down is a fact about the past, and
    "never shared" is a lie about it."""
    character.published = False
    db.flush()
    return character


def browse_characters(
    db: Session,
    *,
    viewer_id: int | None = None,
    tag: str | None = None,
    q: str | None = None,
    sort: str = "recent",
    limit: int = 24,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """The shelf of characters. A tile is a face, a name and a line about them;
    the rest of the card is one request away, not on the grid.

    Characters have no turns and no genre, so the two story-specific columns are
    simply absent here rather than faked: a tile that showed `turns: 0` would
    read as a character nobody has ever played.
    """
    stmt = (
        select(Character, User.username)
        .join(User, User.id == Character.owner_id)
        .where(Character.published.is_(True), User.disabled.is_(False))
    )
    if tag:
        stmt = stmt.where(cast(Character.tags, String).ilike(f'%"{tag.strip()}"%'))
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(
            Character.name.ilike(like) | Character.summary.ilike(like)
        )
    total = db.execute(
        select(func.count()).select_from(stmt.subquery())
    ).scalar_one()
    order = {
        "recent": Character.published_at.desc(),
        "updated": Character.updated_at.desc(),
    }.get(sort, Character.published_at.desc())
    rows = db.execute(
        stmt.order_by(order, Character.id.desc()).limit(limit).offset(offset)
    ).all()
    items = [
        {
            "id": c.id,
            "name": c.name,
            "summary": c.summary,
            "tags": list(c.tags or []),
            "portrait": c.portrait_ref,
            "creator": username,
            "published_at": c.published_at.isoformat() if c.published_at else None,
            "mine": viewer_id is not None and c.owner_id == viewer_id,
        }
        for c, username in rows
    ]
    return items, int(total)


def shared_character_card(character: Character) -> dict:
    """The whole card, for a reader deciding whether to invite her along.

    Not `_character_out` from the library routes: that one answers to an owner
    and carries `source`, `created_at` and the rest of the row's housekeeping.
    This answer is written for the person receiving the card, and it deliberately
    has no `source_meta` in it — that column is where an imported file's own
    extensions live, which is the author's copy history and not the character.
    """
    return {
        "id": character.id,
        "name": character.name,
        "summary": character.summary,
        "personality": character.personality,
        "appearance": character.appearance,
        "greeting": character.greeting,
        "example_dialogs": character.example_dialogs,
        "stats": dict(character.stats or {}),
        "tags": list(character.tags or []),
        "portrait": character.portrait_ref,
    }


def copy_of(db: Session, source_id: int, owner_id: int) -> Character | None:
    """The reader's own copy of a shared card, if they have one.

    The shelf asks this before a tap, so a tile can say *in your cast* instead
    of offering to add somebody you already invited.
    """
    return db.execute(
        select(Character)
        .where(
            Character.owner_id == owner_id,
            Character.forked_from == source_id,
        )
        .order_by(Character.id.asc())
    ).scalars().first()


def add_shared_character(
    db: Session, source: Character, owner_id: int
) -> tuple[Character, bool]:
    """A copy of a shared card in the reader's own library.

    Copy, not pointer: a character you can edit, retag and put in a story is a
    character you own, and a borrowed row would mean a reader "personalising"
    somebody else's card under their author. `stats` and `tags` are copied by
    value for the same reason they are on story forks — one JSON list written
    through two rows is one list wearing two owners.

    The second tap on the same tile returns the copy that already exists, with
    `already` set. A shelf where "add" means "another identical row" punishes
    the person who double-taps, and the duplicate is the one they have to find
    and delete themselves.
    """
    existing = copy_of(db, source.id, owner_id)
    if existing is not None:
        return existing, True
    character = Character(
        owner_id=owner_id,
        forked_from=source.id,
        name=source.name,
        summary=source.summary,
        personality=source.personality,
        appearance=source.appearance,
        greeting=source.greeting,
        example_dialogs=source.example_dialogs,
        stats=dict(source.stats or {}),
        portrait_ref=source.portrait_ref,
        tags=list(source.tags or []),
        source="shared",
    )
    db.add(character)
    db.flush()
    return character, False


def character_credit(db: Session, character: Character) -> dict | None:
    """Whose card this was borrowed from, or None if it was always theirs.

    Same life as a story's credit: it survives the original coming down from the
    shelf and dies with the row, which is what the `SET NULL` is for.
    """
    if not character.forked_from:
        return None
    row = db.execute(
        select(Character.name, User.username)
        .join(User, User.id == Character.owner_id)
        .where(Character.id == character.forked_from)
    ).first()
    if row is None:
        return None
    return {
        "character_id": character.forked_from,
        "name": row[0],
        "creator": row[1],
    }


def character_facets(db: Session, limit: int = 12) -> list[dict]:
    """The tags worth a chip, biggest first — the character answer to `facets`.

    Counted in Python rather than SQL because the tags are a JSON array per row
    and the only way to unnest one in a query is a dialect-specific `json_each`
    over a column the rest of the code treats as opaque. A self-hosted shelf is
    a few hundred cards, and the alternative is a filter list copied from a
    vocabulary the shelf has nothing to answer with.
    """
    counts: Counter[str] = Counter()
    rows = db.execute(
        select(Character.tags)
        .join(User, User.id == Character.owner_id)
        .where(Character.published.is_(True), User.disabled.is_(False))
    ).all()
    for (raw,) in rows:
        for value in raw or []:
            tag = str(value).strip()
            if tag:
                counts[tag] += 1
    ordered = sorted(
        counts.items(), key=lambda item: (-item[1], item[0].lower())
    )
    return [{"tag": tag, "count": count} for tag, count in ordered[:limit]]



def _entry_count():
    """How big a book is, without loading a single entry body.

    A shelf of worlds is otherwise a grid of names with nothing saying which one
    is a three-page setting and which one is somebody's eleven-year campaign.
    """
    return (
        select(func.count(LoreEntry.id))
        .where(LoreEntry.world_id == World.id)
        .correlate(World)
        .scalar_subquery()
    )


def publish_world(db: Session, world: World) -> World:
    world.published = True
    world.published_at = utcnow()
    db.flush()
    return world


def unpublish_world(db: Session, world: World) -> World:
    """Comes down; the date it was last out stays, same reason as everywhere else."""
    world.published = False
    db.flush()
    return world


def browse_worlds(
    db: Session,
    *,
    viewer_id: int | None = None,
    tag: str | None = None,
    q: str | None = None,
    sort: str = "recent",
    limit: int = 24,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """The shelf of settings. A tile is a name, a line about the place and how
    big the book behind it is.

    `sort` offers `entries` where the story shelf offers `turns`, because that is
    the column a world actually has: on a setting, "deepest" means "most lore",
    and borrowing a three-entry stub expecting a campaign is the mistake a tile
    should be able to warn you off.
    """
    count = _entry_count()
    stmt = (
        select(World, User.username, count.label("entries"))
        .join(User, User.id == World.owner_id)
        .where(World.published.is_(True), User.disabled.is_(False))
    )
    if tag:
        stmt = stmt.where(cast(World.tags, String).ilike(f'%"{tag.strip()}"%'))
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(World.name.ilike(like) | World.description.ilike(like))
    total = db.execute(
        select(func.count()).select_from(stmt.subquery())
    ).scalar_one()
    order = {
        "recent": World.published_at.desc(),
        "entries": count.desc(),
    }.get(sort, World.published_at.desc())
    rows = db.execute(
        stmt.order_by(order, World.id.desc()).limit(limit).offset(offset)
    ).all()
    items = [
        {
            "id": w.id,
            "name": w.name,
            "summary": w.description,
            "tags": list(w.tags or []),
            "creator": username,
            "entries": int(entries or 0),
            "published_at": w.published_at.isoformat() if w.published_at else None,
            "mine": viewer_id is not None and w.owner_id == viewer_id,
        }
        for w, username, entries in rows
    ]
    return items, int(total)


def _entry_order(entry: LoreEntry) -> tuple[int, int]:
    return (entry.sort_order if entry.sort_order is not None else 100, entry.id)


def shared_world_card(world: World) -> dict:
    """The whole setting, for the person deciding whether to take it in.

    Entries come back in the book's own order, and each keeps the three things
    that make a lorebook behave like itself rather than like a pile of paragraphs:
    its trigger words, whether it is always on, and whether it is on at all. An
    entry the author left switched off travels switched off — that is their
    decision about their own world, and a reader who wants it back can turn it on
    in a copy. What would be lost by dropping it instead is the fact that the
    book has one, which is information about the setting.

    No `source_meta` anywhere, on the world or on the entries: fingerprints,
    origin fields and the knobs Kai recorded but did not act on describe the file
    the author downloaded. And no entry ids: they point at rows in somebody else's
    library, which a reader has no claim on and no use for.
    """
    return {
        "id": world.id,
        "name": world.name,
        "description": world.description,
        "rules": world.rules,
        "tech_level": world.tech_level,
        "magic_level": world.magic_level,
        "tags": list(world.tags or []),
        "entries": [
            {
                "title": e.title,
                "content": e.content,
                "tags": list(e.tags or []),
                "pinned": bool(e.pinned),
                "keys": list(e.keys or []),
                "constant": bool(e.constant),
                "enabled": e.enabled is not False,
                "sort_order": e.sort_order if e.sort_order is not None else 100,
                "position": e.position,
                "depth": e.depth,
            }
            for e in sorted(world.lore, key=_entry_order)
        ],
    }


def world_copy_of(db: Session, source_id: int, owner_id: int) -> World | None:
    """The reader's own copy of a shared setting, if they have one."""
    return db.execute(
        select(World)
        .where(World.owner_id == owner_id, World.forked_from == source_id)
        .order_by(World.id.asc())
    ).scalars().first()


def add_shared_world(db: Session, source: World, owner_id: int) -> tuple[World, bool]:
    """A copy of a shared setting, entries and all, in the reader's library.

    Entries are new rows, not moved ones: the author keeps their book and the
    reader edits theirs, and a shared world whose entries could be switched off
    from two places would be one argument away from a broken setting. JSON lists
    are copied by value for the standing reason — one list written through two
    rows is one list wearing two owners.

    A world has no `source` column the way a character does, and this is not the
    place to invent one: the pointer is the provenance, and it says the true
    thing ("this came from that card") without claiming the reader imported a
    file they never held. Their `source_meta` is therefore empty, and theirs to
    fill if they later import a book into it.
    """
    existing = world_copy_of(db, source.id, owner_id)
    if existing is not None:
        return existing, True
    world = World(
        owner_id=owner_id,
        forked_from=source.id,
        name=source.name,
        description=source.description,
        rules=source.rules,
        tech_level=source.tech_level,
        magic_level=source.magic_level,
        tags=list(source.tags or []),
    )
    db.add(world)
    db.flush()
    for entry in sorted(source.lore, key=_entry_order):
        db.add(
            LoreEntry(
                world_id=world.id,
                title=entry.title,
                content=entry.content,
                tags=list(entry.tags or []),
                pinned=bool(entry.pinned),
                keys=list(entry.keys or []),
                constant=bool(entry.constant),
                enabled=entry.enabled is not False,
                sort_order=entry.sort_order if entry.sort_order is not None else 100,
                position=entry.position,
                depth=entry.depth,
                source_meta=None,
            )
        )
    db.flush()
    return world, False


def world_credit(db: Session, world: World) -> dict | None:
    """Whose setting this was borrowed from, or None if it is entirely theirs."""
    if not world.forked_from:
        return None
    row = db.execute(
        select(World.name, User.username)
        .join(User, User.id == World.owner_id)
        .where(World.id == world.forked_from)
    ).first()
    if row is None:
        return None
    return {"world_id": world.forked_from, "name": row[0], "creator": row[1]}


def world_facets(db: Session, limit: int = 12) -> list[dict]:
    """The tags worth a chip on the world shelf — see `character_facets` for why
    this counts in Python instead of asking SQLite to unnest a JSON array."""
    counts: Counter[str] = Counter()
    rows = db.execute(
        select(World.tags)
        .join(User, User.id == World.owner_id)
        .where(World.published.is_(True), User.disabled.is_(False))
    ).all()
    for (raw,) in rows:
        for value in raw or []:
            tag = str(value).strip()
            if tag:
                counts[tag] += 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].lower()))
    return [{"tag": tag, "count": count} for tag, count in ordered[:limit]]
