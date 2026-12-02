"""Stories endpoint stub (M0).

The Client shell needs a real, typed story list before story systems land in
M2. Returns an empty collection for now; the response shape is the M2 shape.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.auth.deps import CurrentUser

router = APIRouter(prefix="/stories", tags=["stories"])


@router.get("")
def list_stories(user: CurrentUser, limit: int = 50, offset: int = 0) -> dict:
    # M2 will back this with the stories table, per-user visibility and
    # genre/tag filters. Contract stays: {items: [...], total: int}.
    return {"items": [], "total": 0}
