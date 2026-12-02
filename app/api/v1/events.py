"""Server events: REST replay fallback + admin-side publish (diagnostics).

WS is the primary channel; this is the HTTP fallback and the plumbing used
later by long-running jobs (downloads, image jobs) to report progress.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.auth.deps import AdminUser, CurrentUser, Db
from app.core.ws import event_envelope, events_after, publish_event
from pydantic import BaseModel, Field

router = APIRouter(prefix="/events", tags=["events"])


class EventPublishIn(BaseModel):
    type: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_.-]+$")
    payload: dict = Field(default_factory=dict)


@router.get("")
def list_events(user: CurrentUser, db: Db, after_seq: int = 0, limit: int = 200) -> dict:
    events = events_after(db, after_seq, min(limit, 1000))
    return {"items": [event_envelope(e) for e in events]}


@router.post("/publish", status_code=201)
def publish(
    body: EventPublishIn,
    admin: AdminUser,
    db: Db,
    request: Request,
) -> dict:
    event = publish_event(db, request.app.state.event_bus, body.type, body.payload)
    return event_envelope(event)
