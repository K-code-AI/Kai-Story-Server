"""Dice and skill checks — the only place randomness enters a story.

The model may *propose* a roll, never decide an outcome: it asks
`{"op": "check.roll", "skill": "persuasion", "dc": 15}` and this module
answers with a total nobody can re-roll. Rolls take an optional seeded RNG
so tests are deterministic and a save can explain the numbers it showed.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

DICE_RE = re.compile(r"^\s*(\d*)\s*[dD]\s*(\d+)\s*(?:([+-])\s*(\d+))?\s*$")

MAX_DICE = 20
MAX_SIDES = 1000
MAX_MODIFIER = 1000
MAX_DC = 1000


class DiceError(ValueError):
    """Malformed or out-of-bounds dice input. Message is player-readable."""


@dataclass(frozen=True)
class Roll:
    expression: str
    rolls: list[int]
    modifier: int
    total: int

    def as_dict(self) -> dict:
        return {
            "expression": self.expression,
            "rolls": self.rolls,
            "modifier": self.modifier,
            "total": self.total,
        }


def parse(expression: str) -> tuple[int, int, int]:
    """`"2d6+3"` → (2, 6, 3). Bounds keep a model from asking for 10d1000."""
    if not isinstance(expression, str):
        raise DiceError("dice expression must be a string")
    m = DICE_RE.match(expression)
    if not m:
        raise DiceError(f"not a dice expression: {expression!r}")
    count = int(m.group(1) or 1)
    sides = int(m.group(2))
    mod = int(m.group(4) or 0)
    if m.group(3) == "-":
        mod = -mod
    if not 1 <= count <= MAX_DICE:
        raise DiceError(f"dice count must be between 1 and {MAX_DICE}")
    if not 2 <= sides <= MAX_SIDES:
        raise DiceError(f"dice sides must be between 2 and {MAX_SIDES}")
    if abs(mod) > MAX_MODIFIER:
        raise DiceError(f"modifier must be between -{MAX_MODIFIER} and {MAX_MODIFIER}")
    return count, sides, mod


def roll(expression: str, rng: random.Random | None = None) -> Roll:
    count, sides, mod = parse(expression)
    r = rng if rng is not None else random.SystemRandom()
    rolls = [r.randint(1, sides) for _ in range(count)]
    norm = f"{count}d{sides}{f'{mod:+d}' if mod else ''}"
    return Roll(expression=norm, rolls=rolls, modifier=mod, total=sum(rolls) + mod)


@dataclass(frozen=True)
class Check:
    skill: str | None
    dc: int
    bonus: int
    roll: Roll
    success: bool

    def as_dict(self) -> dict:
        return {
            "skill": self.skill,
            "dc": self.dc,
            "bonus": self.bonus,
            "expression": self.roll.expression,
            "rolls": self.roll.rolls,
            "total": self.roll.total,
            "success": self.success,
        }


def check(
    dc: int,
    skill: str | None = None,
    bonus: int = 0,
    expression: str = "1d20",
    rng: random.Random | None = None,
) -> Check:
    """d20 + bonus vs DC. The DC, not a model's opinion, decides success."""
    if isinstance(dc, bool) or not isinstance(dc, int):
        try:
            dc = int(str(dc).strip())
        except (TypeError, ValueError):
            raise DiceError("dc must be a whole number") from None
    if not 1 <= dc <= MAX_DC:
        raise DiceError(f"dc must be between 1 and {MAX_DC}")
    if isinstance(bonus, bool) or not isinstance(bonus, int):
        try:
            bonus = int(str(bonus).strip())
        except (TypeError, ValueError):
            raise DiceError("bonus must be a whole number") from None
    if abs(bonus) > MAX_MODIFIER:
        raise DiceError(f"bonus must be between -{MAX_MODIFIER} and {MAX_MODIFIER}")
    r = roll(expression, rng)
    return Check(
        skill=skill.strip()[:80] if isinstance(skill, str) and skill.strip() else None,
        dc=dc,
        bonus=bonus,
        roll=r,
        success=r.total + bonus >= dc,
    )
