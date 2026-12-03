"""Core AI request/response types shared by all backends."""

from __future__ import annotations

from typing import Any, AsyncIterator, Literal

from pydantic import BaseModel

from app.ai.capabilities import Capabilities, SamplingParams

Role = Literal["system", "user", "assistant"]

# The six task kinds from spec §3.1.
AI_TASKS: tuple[str, ...] = (
    "narrative",
    "dialogue",
    "summarize",
    "worldgen",
    "extraction",
    "embeddings",
)


class ChatMessage(BaseModel):
    role: Role
    content: str


class GenerationRequest(BaseModel):
    messages: list[ChatMessage]
    params: SamplingParams = SamplingParams()
    # story/user attribution for logging + later per-story overrides
    story_id: int | None = None
    user_id: int | None = None
    # Ask for a machine-parseable object when the backend can guarantee one
    # (caps.structured_output → response_format json_object). Story turns set it.
    json_contract: bool = False


class GenerationResult(BaseModel):
    text: str
    params_used: dict[str, Any] = {}
    dropped_params: list[str] = []
    model: str | None = None
    usage: dict[str, Any] = {}


class ResolvedBackend(BaseModel):
    """What a task resolved to — reported to clients so the UI can be honest."""

    provider_kind: str
    profile_id: int | None
    model: str
    capabilities: Capabilities
    params: dict[str, Any]
    dropped_params: list[str] = []


class TokenStream:
    """Reserved for richer streaming metadata (usage trailers) in later work."""


# Convenience re-export for type hints in backends.
DeltaIterator = AsyncIterator[str]
