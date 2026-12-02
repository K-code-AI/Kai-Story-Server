"""User administration (admin role)."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import func, select

from app.auth.deps import AdminUser, Db
from app.auth.security import USERNAME_RE, hash_password
from app.core.errors import ApiError, conflict, not_found
from app.db.models import User
from app.api.v1.schemas import UserCreateRequest, UserOut

router = APIRouter(prefix="/users", tags=["users"])


@router.get("", response_model=list[UserOut])
def list_users(admin: AdminUser, db: Db) -> list[UserOut]:
    rows = db.execute(select(User).order_by(User.id)).scalars()
    return [UserOut.model_validate(u, from_attributes=True) for u in rows]


@router.post("", response_model=UserOut, status_code=201)
def create_user(body: UserCreateRequest, admin: AdminUser, db: Db) -> UserOut:
    if not USERNAME_RE.match(body.username):
        raise ApiError(
            "invalid_username",
            "Username must be 3-63 chars: letters, digits, dots, dashes, underscores",
        )
    exists = db.execute(
        select(User.id).where(User.username == body.username)
    ).first()
    if exists:
        raise conflict("username_taken", "Username already exists")
    user = User(
        username=body.username,
        password_hash=hash_password(body.password),
        role=body.role,
    )
    db.add(user)
    db.commit()
    return UserOut.model_validate(user, from_attributes=True)


@router.delete("/{user_id}")
def disable_user(user_id: int, admin: AdminUser, db: Db) -> dict:
    """Disable (not hard-delete): history and stories must survive."""
    user = db.get(User, user_id)
    if user is None:
        raise not_found("user_not_found", "No such user")
    if user.id == admin.id:
        raise ApiError("self_disable", "You cannot disable your own account")
    if user.role == "admin":
        admin_count = db.execute(
            select(func.count(User.id)).where(
                User.role == "admin", User.disabled.is_(False)
            )
        ).scalar_one()
        if admin_count <= 1:
            raise ApiError("last_admin", "Cannot disable the last enabled admin")
    user.disabled = True
    # Revoke the user's live credentials.
    from app.db.models import AuthToken, SessionRow, utcnow

    for row in db.execute(
        select(AuthToken).where(AuthToken.user_id == user.id, AuthToken.revoked_at.is_(None))
    ).scalars():
        row.revoked_at = utcnow()
    for row in db.execute(
        select(SessionRow).where(SessionRow.user_id == user.id, SessionRow.revoked_at.is_(None))
    ).scalars():
        row.revoked_at = utcnow()
    db.commit()
    return {"ok": True, "disabled": True}
