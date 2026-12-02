"""Password hashing and opaque token handling.

Tokens (session + bearer) are random urlsafe strings shown to the user once;
only their sha256 hash is stored, so a database leak cannot be replayed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from app.core.config import Settings
from app.db.models import AuthToken, SessionRow, User, utcnow

_hasher = PasswordHasher()

USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,62}[a-zA-Z0-9]$")
MIN_PASSWORD_LEN = 8


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except VerificationError:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def generate_bearer_token(settings: Settings) -> tuple[str, str]:
    """Return (token, token_hash). The plaintext exists only in the response."""
    token = f"{settings.token_prefix}{secrets.token_urlsafe(32)}"
    return token, hash_token(token)


def generate_session_token() -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    return token, hash_token(token)


def create_session(
    db, user: User, settings: Settings, user_agent: str | None = None
) -> tuple[SessionRow, str]:
    token, token_hash = generate_session_token()
    row = SessionRow(
        user_id=user.id,
        token_hash=token_hash,
        expires_at=utcnow() + dt.timedelta(days=settings.session_ttl_days),
        user_agent=(user_agent or "")[:256] or None,
    )
    db.add(row)
    db.flush()
    return row, token


def create_auth_token(
    db, user: User, settings: Settings, name: str = "api"
) -> tuple[AuthToken, str]:
    token, token_hash = generate_bearer_token(settings)
    row = AuthToken(
        user_id=user.id,
        name=name[:64],
        token_hash=token_hash,
        expires_at=utcnow() + dt.timedelta(days=settings.token_ttl_days),
    )
    db.add(row)
    db.flush()
    return row, token


def is_token_valid(row: AuthToken) -> bool:
    if row.revoked_at is not None:
        return False
    if row.expires_at is not None:
        # normalize tz for sqlite-stored naive datetimes
        expires = row.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=dt.timezone.utc)
        if expires <= utcnow():
            return False
    return True


def is_session_valid(row: SessionRow) -> bool:
    if row.revoked_at is not None:
        return False
    expires = row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=dt.timezone.utc)
    return expires > utcnow()
