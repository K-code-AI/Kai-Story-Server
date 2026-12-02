"""WebSocket endpoint /ws.

Auth: bearer token via ?token= query param, or the session cookie (browsers
send it on same-origin WS). Unauthenticated sockets are rejected before
accept unless the server is still in bootstrap (no users yet).
"""

from __future__ import annotations

from fastapi import APIRouter, WebSocket
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.security import hash_token, is_session_valid, is_token_valid
from app.core.ws import run_socket
from app.db.models import AuthToken, SessionRow, User

router = APIRouter(tags=["ws"])


def _authenticate(
    ws: WebSocket, db: Session, cookie_name: str
) -> User | None:
    token = ws.query_params.get("token")
    if token:
        row = db.execute(
            select(AuthToken).where(AuthToken.token_hash == hash_token(token))
        ).scalar_one_or_none()
        if row is not None and is_token_valid(row):
            return row.user
    cookie = ws.cookies.get(cookie_name)
    if cookie:
        row = db.execute(
            select(SessionRow).where(SessionRow.token_hash == hash_token(cookie))
        ).scalar_one_or_none()
        if row is not None and is_session_valid(row):
            return row.user
    return None


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    app = ws.app
    factory = app.state.session_factory
    bootstrap = False
    with factory() as db:
        user = _authenticate(ws, db, app.state.settings.session_cookie_name)
        bootstrap = db.execute(select(User.id).limit(1)).first() is None
    if user is None and not bootstrap:
        await ws.close(code=4401, reason="authentication required")
        return
    await run_socket(ws, app.state.event_bus, factory)
