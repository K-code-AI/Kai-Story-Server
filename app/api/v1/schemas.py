"""Shared request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    disabled: bool


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=512)
    # PWA clients (cross-origin, no cookies) ask for a bearer token here.
    issue_token: bool = False
    token_name: str = Field(default="client", max_length=64)
    # Which door the login came through. The admin SPA says "admin" and is
    # refused here unless the account carries the role; the play client says
    # nothing and is gated by nothing, because a player is a player.
    portal: str | None = Field(default=None, max_length=16)


class LoginResponse(BaseModel):
    user: UserOut
    expires_hint_days: int
    access_token: str | None = None


class AdminCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=63)
    password: str = Field(min_length=8, max_length=512)


class UserCreateRequest(AdminCreateRequest):
    role: str = Field(default="player", pattern="^(admin|player)$")


class TokenCreateRequest(BaseModel):
    name: str = Field(default="api", min_length=1, max_length=64)


class TokenOut(BaseModel):
    id: int
    name: str
    created_at: str
    expires_at: str | None
    last_used_at: str | None
    revoked: bool


class TokenCreated(BaseModel):
    token: str
    item: TokenOut


class StorageRootsIn(BaseModel):
    """Set/choose storage roots. Paths must be absolute on the SERVER host."""

    data: str | None = None
    models: str | None = None
    comfyui: str | None = None


class SetupAdminRequest(BaseModel):
    username: str = Field(min_length=3, max_length=63)
    password: str = Field(min_length=8, max_length=512)
