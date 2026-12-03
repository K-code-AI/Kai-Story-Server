"""Story state API — the authoritative document, its audit trail, its doors.

Everything here is read or written through the same validator the engine
uses, so a player editing their inventory and a model proposing one face
identical rules. Reads are gated by story visibility (the story row is the
ownership boundary); there is no separate state permission model.

`GET /state` also returns `block`, the exact text the GM is shown. If the
player can see what the model was told, "the GM forgot I had a rope" has an
answer instead of becoming a argument.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.v1.stories import _get_visible_story
from app.auth.deps import CurrentUser, Db
from app.story import dice, state as rules
from app.story.state_service import (
    apply_proposals,
    change_out,
    load_doc,
    recent_changes,
    state_out,
)

router = APIRouter(prefix="/stories", tags=["story-state"])

# Generous request ceiling; the per-turn cap that matters lives in the rules
# validator, so an oversized batch is refused as audited verdicts rather than
# rejected as an opaque 422.
_MAX_REQUEST = 40


class ChangesIn(BaseModel):
    changes: list[dict] = Field(default_factory=list, max_length=_MAX_REQUEST)


class CheckIn(BaseModel):
    dc: int = Field(ge=1, le=dice.MAX_DC)
    skill: str | None = Field(default=None, max_length=rules.MAX_NAME)
    bonus: int = Field(default=0, ge=-dice.MAX_MODIFIER, le=dice.MAX_MODIFIER)
    expression: str = Field(default="1d20", max_length=20)


@router.get("/{story_id}/state")
def read_state(story_id: int, user: CurrentUser, db: Db) -> dict:
    story = _get_visible_story(db, user, story_id)
    doc, revision = load_doc(db, story.id)
    return {
        **state_out(doc, revision),
        "block": rules.state_block(doc),
        "ops": sorted(rules.OPS),
    }


@router.get("/{story_id}/state/changes")
def list_changes(story_id: int, user: CurrentUser, db: Db, limit: int = 50) -> dict:
    story = _get_visible_story(db, user, story_id)
    return {"changes": [change_out(c) for c in recent_changes(db, story.id, limit)]}


@router.post("/{story_id}/state/changes")
def propose_changes(
    story_id: int, body: ChangesIn, user: CurrentUser, db: Db, request: Request
) -> dict:
    """Apply player-authored changes under the model's rules, no exemptions."""
    story = _get_visible_story(db, user, story_id)
    verdicts = apply_proposals(
        db, request.app.state.event_bus, story.id, body.changes, origin="player"
    )
    doc, revision = load_doc(db, story.id)
    return {
        "verdicts": [v.as_dict() for v in verdicts],
        "summary": rules.describe_verdicts(verdicts),
        **state_out(doc, revision),
    }


@router.post("/{story_id}/checks")
def resolve_check(
    story_id: int, body: CheckIn, user: CurrentUser, db: Db, request: Request
) -> dict:
    """Roll a check the server decides, not the model and not the player.

    It goes in as one `check.roll` proposal so the outcome is journalled and
    shows up in next turn's context like any other committed change. Naming a
    skill that the story's stats carry takes the modifier from there; `bonus`
    is a circumstance and is capped, with the asked-for number left in the
    audit row so an inflated request stays visible.
    """
    story = _get_visible_story(db, user, story_id)
    proposal = {"op": "check.roll", "dc": body.dc, "bonus": body.bonus}
    if body.skill:
        proposal["skill"] = body.skill
    if body.expression and body.expression != "1d20":
        proposal["expression"] = body.expression
    verdicts = apply_proposals(
        db, request.app.state.event_bus, story.id, [proposal], origin="player"
    )
    verdict = verdicts[0] if verdicts else None
    return {
        "status": verdict.status if verdict else "rejected",
        "reason": verdict.reason if verdict else "no_verdict",
        "result": verdict.result if verdict else None,
    }
