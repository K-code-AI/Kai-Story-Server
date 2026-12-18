"""Core persistence models (M0).

PATH RULE: any path-bearing column added later (model files, images, uploads,
workflows...) must store `<root>:<relative/path>` — e.g. `models:qwen3-30b/model.gguf`
— resolved via app.storage.roots.StorageRoots.resolve(). Absolute paths in the
database are a bug: they break relocation.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(16), default="player")  # admin | player
    disabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    sessions: Mapped[list[SessionRow]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    tokens: Mapped[list[AuthToken]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class SessionRow(Base):
    """Interactive login sessions (httpOnly cookie, used by the admin SPA)."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    user_agent: Mapped[str | None] = mapped_column(String(256), default=None)

    user: Mapped[User] = relationship(back_populates="sessions")


class AuthToken(Base):
    """Bearer tokens for API/PWA clients. Only the sha256 hash is stored."""

    __tablename__ = "auth_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64), default="api")
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    last_used_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    revoked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    user: Mapped[User] = relationship(back_populates="tokens")


class Setting(Base):
    """Server key/value settings (JSON values). Non-secret only; secrets live
    in the secret store (M1+)."""

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[Any] = mapped_column(JSON)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ServerEvent(Base):
    """Durable event log backing WS replay (resume by last_seq)."""

    __tablename__ = "server_events"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    type: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ---------------------------------------------------------------------------
# AI layer (M1)
# ---------------------------------------------------------------------------


class AiProvider(Base):
    """A configured AI backend source. Secrets are referenced by name only —
    the value lives in the encrypted SecretStore, never in the DB."""

    __tablename__ = "ai_providers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))  # openai_compat|anthropic|gemini|llamacpp|mock
    name: Mapped[str] = mapped_column(String(64), unique=True)
    base_url: Mapped[str | None] = mapped_column(String(256), default=None)
    secret_name: Mapped[str | None] = mapped_column(String(64), default=None)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    profiles: Mapped[list[ModelProfile]] = relationship(
        back_populates="provider", cascade="all, delete-orphan"
    )


class ModelProfile(Base):
    """A model on a provider, with detected/declared capabilities and
    default sampling params (precedence layer 1)."""

    __tablename__ = "model_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider_id: Mapped[int] = mapped_column(
        ForeignKey("ai_providers.id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(191))
    family: Mapped[str | None] = mapped_column(String(64), default=None)
    caps: Mapped[Any] = mapped_column(JSON, default=dict)
    params: Mapped[Any] = mapped_column(JSON, default=dict)
    # Extra request-body fields merged verbatim (e.g. llama.cpp's
    # {"chat_template_kwargs": {"enable_thinking": false}} for hosted
    # thinking models). Merged last, so it wins over derived fields.
    extra_body: Mapped[Any] = mapped_column(JSON, default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    last_probe: Mapped[Any] = mapped_column(JSON, default=None)
    probed_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    provider: Mapped[AiProvider] = relationship(back_populates="profiles")


class TaskAssignment(Base):
    """Task → model profile routing (spec §3.1 task-specific models)."""

    __tablename__ = "task_assignments"

    task: Mapped[str] = mapped_column(String(32), primary_key=True)
    profile_id: Mapped[int] = mapped_column(
        ForeignKey("model_profiles.id", ondelete="CASCADE"), index=True
    )


class Preset(Base):
    """Editable sampling presets, optionally task-scoped (precedence layer 2)."""

    __tablename__ = "presets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    task: Mapped[str | None] = mapped_column(String(32), default=None)
    params: Mapped[Any] = mapped_column(JSON, default=dict)
    is_system: Mapped[bool] = mapped_column(Boolean, default=False)


# ---------------------------------------------------------------------------
# Story layer (M1)
# ---------------------------------------------------------------------------


class Story(Base):
    __tablename__ = "stories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200))
    premise: Mapped[str | None] = mapped_column(Text, default=None)
    character_name: Mapped[str | None] = mapped_column(String(120), default=None)
    tone: Mapped[str | None] = mapped_column(String(200), default=None)
    world_id: Mapped[int | None] = mapped_column(
        ForeignKey("worlds.id", ondelete="SET NULL"), default=None, index=True
    )
    character_id: Mapped[int | None] = mapped_column(
        ForeignKey("characters.id", ondelete="SET NULL"), default=None, index=True
    )
    genre: Mapped[str | None] = mapped_column(String(60), default=None)
    tags: Mapped[Any] = mapped_column(JSON, default=list)
    cover_image: Mapped[str | None] = mapped_column(String(500), default=None)  # path ref, M4 fills
    # The last picture filed for this story, whatever slot it was drawn for.
    # The play screen shows the newest render, not only the scene's first one,
    # and the job registry that knows the order lives in memory — so the row
    # keeps the answer itself.
    latest_art_ref: Mapped[str | None] = mapped_column(String(500), default=None)
    latest_art_slot: Mapped[str | None] = mapped_column(String(20), default=None)
    # Draw the scene that is on screen when a turn ends. On by default, per
    # story: see migration 0010 for why a story played before this column
    # existed keeps getting its pictures.
    auto_art: Mapped[bool] = mapped_column(Boolean, default=True)
    # Sharing is a decision, not a side effect of writing: no story is visible
    # to another account until its author says so. `published_at` is kept when
    # a story is unshared, so the shelf can still say *when* it was out there.
    published: Mapped[bool] = mapped_column(Boolean, default=False)
    published_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    # A fork is a descendant, not a window: it records whose telling it branched
    # from so the screen can say so, and reaches no further than that id.
    forked_from: Mapped[int | None] = mapped_column(
        ForeignKey("stories.id", ondelete="SET NULL"), default=None, index=True
    )
    status: Mapped[str] = mapped_column(String(16), default="open")  # open|archived
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    turns: Mapped[list[StoryTurn]] = relationship(
        back_populates="story", cascade="all, delete-orphan", order_by="StoryTurn.seq"
    )
    chapters: Mapped[list["Chapter"]] = relationship(
        back_populates="story", cascade="all, delete-orphan", order_by="Chapter.position"
    )


class StoryTurn(Base):
    """One exchange: player action in, narrative + choices out.

    `raw` keeps the model's original reply (audit + repair evidence);
    `narrative`/`choices` are the parsed contract the client renders.
    """

    __tablename__ = "story_turns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), index=True
    )
    seq: Mapped[int] = mapped_column(Integer, default=0)
    user_input: Mapped[str | None] = mapped_column(Text, default=None)
    narrative: Mapped[str] = mapped_column(Text, default="")
    choices: Mapped[Any] = mapped_column(JSON, default=list)
    # The pictures filed for this exchange, in the order they landed: each a
    # {"ref", "slot"} pair. The transcript draws them under the words they
    # belong to, so a story reads as text, picture, answer, text, picture.
    art: Mapped[Any] = mapped_column(JSON, default=list)
    raw: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str | None] = mapped_column(String(191), default=None)
    scene_id: Mapped[int | None] = mapped_column(
        ForeignKey("scenes.id", ondelete="SET NULL"), default=None, index=True
    )
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    story: Mapped[Story] = relationship(back_populates="turns")


# ---------------------------------------------------------------------------
# VN structure: turns grouped into scenes, scenes into chapters (M2e)
#
# Groundwork, not a director. Nothing here decides what happens in a story;
# it gives the client something to point at — "resume Chapter 2", a per-scene
# background slot that stays empty until image generation lands in M4, and a
# portrait slot per scene so the cast of a scene is knowable without reading
# every turn in it.
# ---------------------------------------------------------------------------


class Chapter(Base):
    """A numbered stretch of one story. Position is the display order."""

    __tablename__ = "chapters"
    __table_args__ = (
        UniqueConstraint("story_id", "position", name="uq_chapter_story_position"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer, default=1)
    title: Mapped[str] = mapped_column(String(200), default="Chapter 1")
    summary: Mapped[str | None] = mapped_column(Text, default=None)
    status: Mapped[str] = mapped_column(String(16), default="open")  # open|closed
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    story: Mapped[Story] = relationship(back_populates="chapters")
    scenes: Mapped[list["Scene"]] = relationship(
        back_populates="chapter",
        cascade="all, delete-orphan",
        order_by="Scene.position",
    )


class Scene(Base):
    """One continuous beat: one place, one cast, one background image slot.

    `background_ref` and `portrait_ref` are storage refs (`data:...`) that M4
    fills. They exist now so the client can render the slot as empty instead
    of inventing its own idea of where a scene has no picture.
    """

    __tablename__ = "scenes"
    __table_args__ = (
        UniqueConstraint("chapter_id", "position", name="uq_scene_chapter_position"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), index=True
    )
    chapter_id: Mapped[int] = mapped_column(
        ForeignKey("chapters.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer, default=1)
    title: Mapped[str | None] = mapped_column(String(200), default=None)
    location: Mapped[str | None] = mapped_column(String(200), default=None)
    background_ref: Mapped[str | None] = mapped_column(String(500), default=None)
    portrait_ref: Mapped[str | None] = mapped_column(String(500), default=None)
    status: Mapped[str] = mapped_column(String(16), default="open")  # open|closed
    opened_at_seq: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    closed_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    chapter: Mapped[Chapter] = relationship(back_populates="scenes")


# ---------------------------------------------------------------------------
# Story systems: worlds, lore, character library (M2a)
# ---------------------------------------------------------------------------


class World(Base):
    """A reusable setting: rules, tech/magic level, lore entries.

    `rules` are GM instructions (what is possible/impossible here) and go
    straight into the system prompt; lore entries feed context budgeted
    (pinned first), never as a full dump.
    """

    __tablename__ = "worlds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text, default=None)
    rules: Mapped[str | None] = mapped_column(Text, default=None)
    tech_level: Mapped[str | None] = mapped_column(String(120), default=None)
    magic_level: Mapped[str | None] = mapped_column(String(120), default=None)
    tags: Mapped[Any] = mapped_column(JSON, default=list)
    # Where a world came from: the book's fingerprint (so re-importing the same
    # file says "you already have this" the way a card does), its origin, the
    # filename it arrived under, and the knobs Kai recorded but did not act on.
    source_meta: Mapped[Any] = mapped_column(JSON, default=None)
    # The shelf, on the character's terms rather than the story's: a setting has
    # no transcript to keep, and its rules and lore are exactly what you would
    # want from another player. So sharing shares the world whole and holds back
    # only the provenance above — and a copied world gets its own empty
    # `source_meta`, because the book the author downloaded is not their history.
    published: Mapped[bool] = mapped_column(Boolean, default=False)
    published_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    # Credit for the setting this one was copied from, entries and all.
    forked_from: Mapped[int | None] = mapped_column(
        ForeignKey("worlds.id", name="fk_worlds_forked_from", ondelete="SET NULL"),
        default=None,
        index=True,
    )
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    lore: Mapped[list[LoreEntry]] = relationship(
        back_populates="world", cascade="all, delete-orphan", order_by="LoreEntry.id"
    )


class LoreEntry(Base):
    __tablename__ = "lore_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    world_id: Mapped[int] = mapped_column(
        ForeignKey("worlds.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text, default="")
    tags: Mapped[Any] = mapped_column(JSON, default=list)
    pinned: Mapped[bool] = mapped_column(Boolean, default=False)
    # Imported lorebooks arrive with behaviour attached, not just text. `keys`
    # are the words that put an entry in front of Kai; an entry with none is
    # background and travels whenever there is room, which is what a hand-written
    # entry meant before keys existed here.
    keys: Mapped[Any] = mapped_column(JSON, default=list)
    # A constant is always in context, the way a lorebook marks a rule of the
    # world rather than a thing that might come up.
    constant: Mapped[bool] = mapped_column(Boolean, default=False)
    # Switched off in the source file, or by the player. An off entry is never
    # sent, and it is never deleted either: a book that says "disabled" is the
    # author's decision, and they may turn it back on.
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # The book's own insertion order. `order` is a reserved word in SQL, so this
    # one is spelled out and stays quoted-free everywhere else.
    sort_order: Mapped[int] = mapped_column(Integer, default=100)
    # Where the file asked to be placed and how far back to scan, kept as the
    # file wrote them. Kai has one setting block; guessing what somebody else's
    # position number meant would be a claim we cannot check.
    position: Mapped[str | None] = mapped_column(String(16), default=None)
    depth: Mapped[int | None] = mapped_column(Integer, default=None)
    # Everything the file carried that Kai has nowhere to act on, so a re-export
    # can hand it back and a person can see what did not travel.
    source_meta: Mapped[Any] = mapped_column(JSON, default=None)

    world: Mapped[World] = relationship(back_populates="lore")


class Character(Base):
    """Library character, reusable across stories.

    `stats` is a free-form dict (attributes/skills defaults) interpreted
    by the rules validator (M2b); `source_meta` preserves original card
    extensions so PNG import/export round-trips losslessly.
    """

    __tablename__ = "characters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    summary: Mapped[str | None] = mapped_column(Text, default=None)
    personality: Mapped[str | None] = mapped_column(Text, default=None)
    appearance: Mapped[str | None] = mapped_column(Text, default=None)
    greeting: Mapped[str | None] = mapped_column(Text, default=None)
    example_dialogs: Mapped[str | None] = mapped_column(Text, default=None)
    stats: Mapped[Any] = mapped_column(JSON, default=dict)
    portrait_ref: Mapped[str | None] = mapped_column(String(500), default=None)
    tags: Mapped[Any] = mapped_column(JSON, default=list)
    # Where this row came from: typed here, or the kind of file it was read
    # out of, or `shared` — copied off the shelf from somebody else's card.
    source: Mapped[str] = mapped_column(
        String(16), default="manual"
    )  # manual|card_v2|card_v3|json|shared
    source_meta: Mapped[Any] = mapped_column(JSON, default=dict)
    # The shelf. A character is shareable the way a story is not: the row *is*
    # the card, so publishing it shares what she is made of and holds back only
    # the provenance above. Unsharing keeps the date, because *when* a card was
    # out there is a fact and "never shared" would be a lie about it.
    published: Mapped[bool] = mapped_column(Boolean, default=False)
    published_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    # Credit for the card this one was copied from, no further: a borrowed
    # character is a new row somebody else owns and edits.
    forked_from: Mapped[int | None] = mapped_column(
        ForeignKey(
            "characters.id", name="fk_characters_forked_from", ondelete="SET NULL"
        ),
        default=None,
        index=True,
    )
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


# ---------------------------------------------------------------------------
# Authoritative story state + audit trail (M2b)
# ---------------------------------------------------------------------------


class StoryState(Base):
    """The one authoritative state document per story (see app/story/state.py).

    One bounded JSON document rather than a table per concept: the context
    assembler reads it whole, it is small by construction (caps in the
    validator), and every write is already journalled in
    `story_state_changes` — so normalising it later is a migration, not a
    redesign. `revision` counts applied commits and is what a client sends
    back if it ever wants optimistic writes.
    """

    __tablename__ = "story_states"

    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), primary_key=True
    )
    data: Mapped[Any] = mapped_column(JSON, default=dict)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class StateChange(Base):
    """Audit trail of every state proposal, accepted or refused.

    Rejections are rows too: "the model asked for +50 gold and the validator
    refused it (out_of_range)" is precisely what a player comes back to ask
    about, and it is the only way to tell a lying model from a broken rules
    engine. `result` records what actually happened (clamped values, roll
    outcomes), which is not always what was asked for.
    """

    __tablename__ = "story_state_changes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), index=True
    )
    turn_id: Mapped[int | None] = mapped_column(
        ForeignKey("story_turns.id", ondelete="SET NULL"), default=None, index=True
    )
    seq: Mapped[int] = mapped_column(Integer, default=0)  # order within a turn
    origin: Mapped[str] = mapped_column(String(12), default="model")  # model|player
    op: Mapped[str] = mapped_column(String(80))
    payload: Mapped[Any] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(12), default="rejected")  # committed|rejected
    reason: Mapped[str | None] = mapped_column(String(300), default=None)
    result: Mapped[Any] = mapped_column(JSON, default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Memory(Base):
    """One durable statement about a story: a fact, a goal, a summary.

    Deliberately not a transcript. `text` is the sentence the model is
    allowed to see, `dedupe_key` is what makes extraction reruns update a
    memory instead of collecting echoes, and `turn_id` is the provenance
    link back to the exchange that produced it — so a player who asks "why
    does it think I took the coin?" can be shown the turn, not a vibe.

    The embedding is stored here as plain JSON because it is the portable
    source of truth: sqlite-vec is an index over these rows, and an index
    can be rebuilt while a lost memory cannot.
    """

    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    story_id: Mapped[int] = mapped_column(
        ForeignKey("stories.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16), default="fact")
    text: Mapped[str] = mapped_column(Text, default="")
    importance: Mapped[int] = mapped_column(Integer, default=5)
    pinned: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    source: Mapped[str] = mapped_column(String(12), default="model")  # model|player|system
    turn_id: Mapped[int | None] = mapped_column(
        ForeignKey("story_turns.id", ondelete="SET NULL"), default=None, index=True
    )
    dedupe_key: Mapped[str] = mapped_column(String(160), default="", index=True)
    embedding: Mapped[Any] = mapped_column(JSON, default=None)
    embedding_model: Mapped[str | None] = mapped_column(String(191), default=None)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    __table_args__ = (
        # Two windows can extract the same fact; the store holds one row for it.
        UniqueConstraint("story_id", "dedupe_key", name="uq_memory_story_identity"),
    )


# ---------------------------------------------------------------------------
# Model library (M3)
# ---------------------------------------------------------------------------


class ModelAsset(Base):
    """One distinct piece of model content, identified by its checksum.

    The catalogue's unit is content, not filename. The same GGUF sitting in the
    models root and hardlinked into a ComfyUI folder is one asset with two
    locations, so an admin sees one row of 12 GB instead of two — and so a
    download can be *placed* somewhere by linking instead of fetched again.

    Everything descriptive is a snapshot of what the file's own header said when
    it was read, and `inspected` records whether that happened at all. `notes`
    survives for exactly that reason: "no tokenizer in the header" is a fact
    somebody needs months later and no filename will ever give back.
    """

    __tablename__ = "model_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    checksum: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    format: Mapped[str] = mapped_column(String(32), default="unknown", index=True)
    engines: Mapped[Any] = mapped_column(JSON, default=list)
    display_name: Mapped[str | None] = mapped_column(String(200), default=None)
    family: Mapped[str | None] = mapped_column(String(64), default=None)
    quant: Mapped[str | None] = mapped_column(String(32), default=None)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    inspected: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[Any] = mapped_column(JSON, default=list)
    meta: Mapped[Any] = mapped_column(JSON, default=dict)
    # How the refusals came out of it, or whether they are still in there.
    decensor: Mapped[Any] = mapped_column(JSON, default=list)
    publisher: Mapped[str | None] = mapped_column(String(120), default=None)
    safety_filter: Mapped[bool] = mapped_column(Boolean, default=False)
    guarded_base: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    refusal_risk_note: Mapped[str | None] = mapped_column(Text, default=None)
    tier: Mapped[str | None] = mapped_column(String(32), default=None, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    # Deleting a catalogue entry takes its recorded locations with it, and a
    # location that loses its asset is a row about nothing. The bytes on disk
    # are only ever removed by app.library.catalogue.remove(), never by a cascade.
    files: Mapped[list[ModelFile]] = relationship(
        back_populates="asset", cascade="all, delete-orphan"
    )


class ModelFile(Base):
    """A place an asset lives: `<root>:<relative/path>`, never absolute.

    The path rule of `app.storage.roots` applies here, which is what makes the
    move wizard possible later: relocating a model root changes one config
    entry, not a table of absolute paths nobody dares rewrite.
    """

    __tablename__ = "model_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(
        ForeignKey("model_assets.id", ondelete="CASCADE"), index=True
    )
    ref: Mapped[str] = mapped_column(String(500), unique=True)
    root: Mapped[str] = mapped_column(String(32), index=True)
    origin: Mapped[str] = mapped_column(String(16), default="scan")  # scan|download|import
    source_repo: Mapped[str | None] = mapped_column(String(200), default=None)
    source_revision: Mapped[str | None] = mapped_column(String(120), default=None)
    source_file: Mapped[str | None] = mapped_column(String(200), default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    asset: Mapped[ModelAsset] = relationship(back_populates="files")
