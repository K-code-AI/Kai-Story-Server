"""Authentication: login/logout, me, bearer token CRUD."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from sqlalchemy import select

from app.auth.deps import CurrentUser, Db
from app.auth.security import (
    create_auth_token,
    create_session,
    hash_token,
    verify_password,
)
from app.core.errors import forbidden, not_found, unauthorized
from app.db.models import AuthToken, User, utcnow
from app.api.v1.schemas import (
    LoginRequest,
    LoginResponse,
    TokenCreateRequest,
    TokenCreated,
    TokenOut,
    UserOut,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    settings = request.app.state.settings
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        max_age=settings.session_ttl_days * 86400,
        path="/",
    )


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest, request: Request, db: Db, response: Response) -> LoginResponse:
    user = db.execute(
        select(User).where(User.username == body.username)
    ).scalar_one_or_none()
    if user is None or not verify_password(user.password_hash, body.password):
        raise unauthorized("bad_credentials", "Wrong username or password")
    if user.disabled:
        raise forbidden("user_disabled", "This account is disabled")
    if body.portal == "admin" and user.role != "admin":
        raise forbidden("not_admin", "This door is for administrators only")
    _, session_token = create_session(
        db, user, request.app.state.settings, user_agent=request.headers.get("user-agent")
    )
    access_token: str | None = None
    if body.issue_token:
        _, access_token = create_auth_token(
            db, user, request.app.state.settings, name=body.token_name
        )
    db.commit()
    _set_session_cookie(response, session_token, request)
    return LoginResponse(
        user=UserOut.model_validate(user, from_attributes=True),
        expires_hint_days=request.app.state.settings.session_ttl_days,
        access_token=access_token,
    )


@router.post("/logout")
def logout(request: Request, db: Db, response: Response) -> dict:
    cookie = request.cookies.get(request.app.state.settings.session_cookie_name)
    if cookie:
        from app.db.models import SessionRow

        row = db.execute(
            select(SessionRow).where(SessionRow.token_hash == hash_token(cookie))
        ).scalar_one_or_none()
        if row is not None and row.revoked_at is None:
            row.revoked_at = utcnow()
            db.commit()
    response.delete_cookie(request.app.state.settings.session_cookie_name, path="/")
    return {"ok": True}


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user, from_attributes=True)


def _token_out(row: AuthToken) -> TokenOut:
    return TokenOut(
        id=row.id,
        name=row.name,
        created_at=row.created_at.isoformat(),
        expires_at=row.expires_at.isoformat() if row.expires_at else None,
        last_used_at=row.last_used_at.isoformat() if row.last_used_at else None,
        revoked=row.revoked_at is not None,
    )


@router.get("/tokens", response_model=list[TokenOut])
def list_tokens(user: CurrentUser, db: Db) -> list[TokenOut]:
    rows = db.execute(
        select(AuthToken).where(AuthToken.user_id == user.id).order_by(AuthToken.id)
    ).scalars()
    return [_token_out(r) for r in rows]


@router.post("/tokens", response_model=TokenCreated, status_code=201)
def create_token(
    body: TokenCreateRequest, request: Request, user: CurrentUser, db: Db
) -> TokenCreated:
    row, plaintext = create_auth_token(
        db, user, request.app.state.settings, name=body.name
    )
    db.commit()
    return TokenCreated(token=plaintext, item=_token_out(row))


@router.delete("/tokens/{token_id}")
def revoke_token(token_id: int, user: CurrentUser, db: Db) -> dict:
    row = db.get(AuthToken, token_id)
    if row is None:
        raise not_found("token_not_found", "No such token")
    if row.user_id != user.id and user.role != "admin":
        raise forbidden("not_your_token", "Cannot revoke another user's token")
    if row.revoked_at is None:
        row.revoked_at = utcnow()
        db.commit()
    return {"ok": True}
