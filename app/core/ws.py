"""WebSocket event bus with durable, resumable events.

Envelope: {"seq": int, "type": str, "payload": {...}, "ts": iso8601}

Every event is persisted to `server_events` first, then broadcast. Clients
reconnect with `last_seq` (query param or first message) and receive the
durable replay before live traffic — the resume guarantee from BUILD_PLAN §5.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from typing import Any

from fastapi import WebSocket
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import ServerEvent


class EventBus:
    def __init__(self) -> None:
        self._sockets: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.loop: asyncio.AbstractEventLoop | None = None

    def attach_loop(self) -> None:
        self.loop = asyncio.get_running_loop()

    async def register(self, ws: WebSocket) -> None:
        async with self._lock:
            self._sockets.add(ws)

    async def unregister(self, ws: WebSocket) -> None:
        async with self._lock:
            self._sockets.discard(ws)

    async def broadcast(self, envelope: dict[str, Any]) -> None:
        async with self._lock:
            sockets = list(self._sockets)
        dead = []
        for ws in sockets:
            try:
                await ws.send_json(envelope)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._sockets.discard(ws)

    def broadcast_threadsafe(self, envelope: dict[str, Any]) -> None:
        """Call from sync code (threadpool endpoints/services)."""
        if self.loop and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.broadcast(envelope), self.loop)


def event_envelope(event: ServerEvent) -> dict[str, Any]:
    return {
        "seq": event.seq,
        "type": event.type,
        "payload": event.payload or {},
        "ts": event.created_at.isoformat(),
    }


def publish_event(
    db: Session,
    bus: EventBus | None,
    type_: str,
    payload: dict[str, Any] | None = None,
) -> ServerEvent:
    """Persist an event and (best-effort) broadcast it to live sockets."""
    event = ServerEvent(type=type_, payload=payload or {})
    db.add(event)
    db.commit()
    db.refresh(event)
    if bus is not None:
        bus.broadcast_threadsafe(event_envelope(event))
    return event


def events_after(db: Session, last_seq: int, limit: int = 1000) -> list[ServerEvent]:
    stmt = (
        select(ServerEvent)
        .where(ServerEvent.seq > last_seq)
        .order_by(ServerEvent.seq.asc())
        .limit(limit)
    )
    return list(db.execute(stmt).scalars().all())


async def run_socket(
    ws: WebSocket,
    bus: EventBus,
    session_factory: sessionmaker[Session],
) -> None:
    """WS lifecycle: accept, optional resume, replay, then pump heartbeats.

    The connection is expected to be authenticated by the caller.
    """
    await ws.accept()
    await bus.register(ws)
    try:
        # First message may carry {"resume_last_seq": N}. Otherwise query param.
        last_seq = int(ws.query_params.get("last_seq", "0") or 0)
        try:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=0.5)
            msg = json.loads(raw)
            if isinstance(msg, dict) and "resume_last_seq" in msg:
                last_seq = int(msg["resume_last_seq"])
        except (asyncio.TimeoutError, ValueError, json.JSONDecodeError):
            pass
        except Exception:
            pass

        with session_factory() as db:
            for event in events_after(db, last_seq):
                await ws.send_json(event_envelope(event))
        await ws.send_json(
            {
                "seq": None,
                "type": "ready",
                "payload": {"resume_last_seq": last_seq},
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        )

        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=45.0)
            except asyncio.TimeoutError:
                await ws.send_json(
                    {
                        "seq": None,
                        "type": "heartbeat",
                        "payload": {},
                        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    }
                )
    except Exception:
        # Client gone / abnormal close: teardown is all that is left to do.
        pass
    finally:
        await bus.unregister(ws)
        try:
            await ws.close()
        except Exception:
            pass
