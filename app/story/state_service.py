"""Persistence and eventing for the authoritative state document (M2b).

Both doors open onto the same room: the engine applies the model's
proposals, the API applies the player's, and both come through here —
validate, commit what passes, journal every verdict, publish. Two code paths
would mean two rulebooks, and one rulebook is the entire point of the
pipeline.

The audit rows are written whether or not anything was accepted. A refusal
with its reason is the difference between "the model is cheating" and "the
rules engine is strict", and it is the only way to answer either question
after the fact.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.core.ws import EventBus, publish_event
from app.db.models import Character, StateChange, Story, StoryState, utcnow
from app.story import sheets
from app.story import state as rules


def _starting_doc(db, story_id: int) -> dict:
    """A story inherits its character's numbers, then keeps its own.

    The library character is a template, not the player: two saves of the same
    imported hero have to be allowed to drift apart, and a check in one must
    never rewrite the other's sheet. So the numbers are copied once, at the
    moment this story's state document is born, and every later change lands on
    the story's copy.
    """
    character_id = db.scalar(select(Story.character_id).where(Story.id == story_id))
    if not character_id:
        return rules.empty_state()
    seeded = sheets.seed_stats(db.scalar(select(Character.stats).where(Character.id == character_id)))
    if not seeded:
        return rules.empty_state()
    return rules.normalize_state({**rules.empty_state(), "stats": seeded})


def load_doc(db, story_id: int) -> tuple[dict, int]:
    """Return (state document, revision); the row is created on first read.

    The document is re-normalized on the way out, so a hand-edited or
    pre-M2b row can never smuggle an over-cap inventory or a non-numeric
    stat into a turn.
    """
    row = db.get(StoryState, story_id)
    if row is None:
        row = StoryState(story_id=story_id, data=_starting_doc(db, story_id), revision=0)
        db.add(row)
        db.commit()
        db.refresh(row)
    return rules.normalize_state(row.data), row.revision


def _revision_row(db, story_id: int) -> StoryState:
    row = db.get(StoryState, story_id)
    if row is None:  # load_doc created it; defensive for callers that skip it
        row = StoryState(story_id=story_id, data=_starting_doc(db, story_id), revision=0)
        db.add(row)
        db.flush()
    return row


def apply_proposals(
    db,
    bus: EventBus | None,
    story_id: int,
    proposals: list[Any],
    *,
    origin: str = "model",
    turn_id: int | None = None,
    ctx: dict | None = None,
    publish: bool = True,
) -> list[rules.Verdict]:
    """Validate proposals, commit the ones that hold, journal all of them.

    Nothing here raises over a bad proposal — a refusal is an ordinary
    outcome that belongs in the audit trail, not in a 500. Returns one
    verdict per proposal, in order.
    """
    doc, revision = load_doc(db, story_id)
    doc, verdicts = rules.apply_changes(doc, proposals, ctx=ctx)
    if not verdicts:
        return []

    for i, v in enumerate(verdicts):
        db.add(
            StateChange(
                story_id=story_id,
                turn_id=turn_id,
                seq=i,
                origin=origin,
                op=v.op[:80],
                payload=v.payload,
                status=v.status,
                reason=(v.reason or "")[:300] or None,
                result=v.result,
            )
        )
    if any(v.committed for v in verdicts):
        row = _revision_row(db, story_id)
        row.data = doc
        row.revision = revision + sum(1 for v in verdicts if v.committed)
        row.updated_at = utcnow()
    db.commit()

    if publish:
        for i, v in enumerate(verdicts):
            publish_event(db, bus, "state.change", event_payload(story_id, turn_id, origin, i, v))
    return verdicts


def event_payload(
    story_id: int, turn_id: int | None, origin: str, seq: int, v: rules.Verdict
) -> dict[str, Any]:
    return {
        "story_id": story_id,
        "turn_id": turn_id,
        "seq": seq,
        "origin": origin,
        "op": v.op,
        "status": v.status,
        "reason": v.reason,
        "result": v.result,
    }


def recent_changes(db, story_id: int, limit: int = 50) -> list[StateChange]:
    stmt = (
        select(StateChange)
        .where(StateChange.story_id == story_id)
        .order_by(StateChange.id.desc())
        .limit(max(1, min(limit, 200)))
    )
    return list(db.execute(stmt).scalars())


def change_out(c: StateChange) -> dict[str, Any]:
    return {
        "id": c.id,
        "story_id": c.story_id,
        "turn_id": c.turn_id,
        "seq": c.seq,
        "origin": c.origin,
        "op": c.op,
        "payload": c.payload or {},
        "status": c.status,
        "reason": c.reason,
        "result": c.result,
        "created_at": c.created_at.isoformat() if c.created_at else None,
    }


def state_out(doc: dict, revision: int) -> dict[str, Any]:
    return {"version": doc["version"], "revision": revision, "state": doc}
