"""FastAPI dependencies: DB session, current user, role gates, setup state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.security import is_session_valid, is_token_valid
from app.core.config import Settings
from app.core.errors import forbidden, unauthorized
from app.db.models import AuthToken, SessionRow, User


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request):
    factory = request.app.state.session_factory
    db = factory()
    try:
        yield db
    finally:
        db.close()


Db = Annotated[Session, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


def has_users(db: Session) -> bool:
    return db.execute(select(User.id).limit(1)).first() is not None


def current_user(
    request: Request, db: Db, settings: SettingsDep
) -> User:
    """Resolve the caller from a bearer token or the session cookie."""
    user: User | None = None

    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            from app.auth.security import hash_token

            row = db.execute(
                select(AuthToken).where(AuthToken.token_hash == hash_token(token))
            ).scalar_one_or_none()
            if row is not None and is_token_valid(row):
                from app.db.models import utcnow

                row.last_used_at = utcnow()
                db.commit()
                user = row.user

    if user is None:
        cookie = request.cookies.get(settings.session_cookie_name)
        if cookie:
            from app.auth.security import hash_token

            row = db.execute(
                select(SessionRow).where(SessionRow.token_hash == hash_token(cookie))
            ).scalar_one_or_none()
            if row is not None and is_session_valid(row):
                user = row.user

    if user is None or user.disabled:
        raise unauthorized("auth_required", "Valid bearer token or session required")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def optional_user(request: Request, db: Db, settings: SettingsDep) -> User | None:
    """Like current_user but returns None instead of raising."""
    try:
        return current_user(request, db, settings)
    except Exception:
        return None


def require_admin_or_setup(
    request: Request, db: Db, settings: SettingsDep
) -> User | None:
    """Admin required — except before bootstrap, when there are no users yet
    (the setup wizard must be able to configure storage / create the admin).
    Returns the admin user when authenticated, None when in bootstrap mode."""
    if not has_users(db):
        return None
    return require_admin(current_user(request, db, settings))


AdminOrSetup = Annotated[User | None, Depends(require_admin_or_setup)]


def require_admin(user: CurrentUser) -> User:
    if user.role != "admin":
        raise forbidden("admin_only", "Administrator role required")
    return user


AdminUser = Annotated[User, Depends(require_admin)]
