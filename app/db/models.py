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
    cover_image: Mapped[str | None] = mapped_column(String(500), default=None)  # path ref, M4 fills
    status: Mapped[str] = mapped_column(String(16), default="open")  # open|archived
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    turns: Mapped[list[StoryTurn]] = relationship(
        back_populates="story", cascade="all, delete-orphan", order_by="StoryTurn.seq"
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
    raw: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str | None] = mapped_column(String(191), default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    story: Mapped[Story] = relationship(back_populates="turns")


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
    source: Mapped[str] = mapped_column(String(16), default="manual")  # manual|card_v2|card_v3|json
    source_meta: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
