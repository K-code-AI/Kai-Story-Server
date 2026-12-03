"""Reading a number off the sheet instead of being told one.

Until now a check carried a *label* and a bonus someone typed. The label was
kept for display and the bonus was added to the dice, which means the number
that decided success came from whoever asked for the roll — the model included.
A proposal of `{"skill": "persuasion", "bonus": 40}` was a guaranteed success
with a nice caption, and nothing in the audit distinguished a character who is
good at persuasion from one who was handed forty points.

This module is the small, pure answer: given the state document and a label,
find the stat the label refers to, or say plainly that there isn't one.
Nothing here rolls dice or touches the database, so the matching rules can be
argued about in isolation — and they are the kind of thing that gets argued
about, because `Perception` and `perception (wisdom)` and `PERCEPTION` are the
same skill to a player and three different strings to a dict.

A label that matches nothing is not an error and not a zero-by-silence either:
the roll happens untrained, and the journal says so, so "why did that fail" has
an answer that is not a guess.
"""

from __future__ import annotations

import re
from typing import Any

# A circumstance modifier (a slippery ladder, a borrowed sword) is allowed to
# move a roll a little. It is not a skill, and past this bound the only honest
# reading of the number is that someone was trying to decide the outcome.
CIRCUMSTANCE_BOUND = 5

MAX_LABEL = 80

_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_PAREN_RE = re.compile(r"\(([^()]*)\)")


def normalize(label: Any) -> str:
    """`"Perception (WISDOM!)"` → `"perception wisdom"`. Empty for junk."""
    if not isinstance(label, str):
        return ""
    return _SPLIT_RE.sub(" ", label.lower()).strip()


def _whole(value: Any) -> int | None:
    """A usable bonus, or None. A skill of 2.5 is not rounded into existence."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if abs(value) <= 999 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and abs(value) <= 999 else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return int(number) if number.is_integer() and abs(number) <= 999 else None
    return None


def _candidates(label: str) -> list[str]:
    """The strings a label could be reaching for, best first."""
    out = [normalize(label)]
    for inside in _PAREN_RE.findall(label or ""):
        part = normalize(inside)
        if part and part not in out:
            out.append(part)
    # "athletics / climbing" is one ask with two spellings.
    for piece in re.split(r"\s*[/|,]\s*", label or ""):
        part = normalize(piece)
        if part and part not in out:
            out.append(part)
    return [c for c in out if c]


def lookup(stats: Any, label: Any) -> tuple[str, int] | None:
    """Find the stat a label names: `(key, value)`, or None.

    Deliberately narrow. Exact key, then case/punctuation-insensitive, then the
    halves of a `"skill (attribute)"` label, then a *unique* containment — two
    keys both containing "attack" is a coin flip, and a coin flip does not get
    to be someone's bonus.
    """
    if not isinstance(stats, dict):
        return None
    wanted = _candidates(label)
    if not wanted:
        return None

    for key, value in stats.items():
        if isinstance(key, str) and key == label:
            whole = _whole(value)
            if whole is not None:
                return key, whole

    by_norm: dict[str, tuple[str, Any]] = {}
    for key, value in stats.items():
        if isinstance(key, str):
            norm = normalize(key)
            if norm and norm not in by_norm:
                by_norm[norm] = (key, value)

    for want in wanted:
        hit = by_norm.get(want)
        if hit is not None:
            whole = _whole(hit[1])
            if whole is not None:
                return hit[0], whole

    # Last resort, and only when it cannot be a guess.
    for want in wanted:
        matches = [
            norm
            for norm in by_norm
            if want != norm and (want in norm or norm in want)
        ]
        if len(matches) == 1:
            key, value = by_norm[matches[0]]
            whole = _whole(value)
            if whole is not None:
                return key, whole
    return None


def bonus(state: Any, label: Any) -> dict[str, Any]:
    """What the sheet says about `label`, in words the journal can carry.

    `source` is the part that makes a roll auditable: `sheet` means the number
    came off the character, `untrained` means a skill was named that nobody has
    written down, `none` means no skill was named at all.
    """
    stats = state.get("stats") if isinstance(state, dict) else None
    named = isinstance(label, str) and bool(label.strip())
    found = lookup(stats, label) if named else None
    if found is not None:
        return {
            "skill_label": label.strip()[:MAX_LABEL],
            "stat": found[0],
            "skill_value": found[1],
            "source": "sheet",
        }
    return {
        "skill_label": label.strip()[:MAX_LABEL] if named else None,
        "stat": None,
        "skill_value": 0,
        "source": "untrained" if named else "none",
    }


def circumstance(value: Any) -> tuple[int, bool]:
    """Clamp a hand-typed modifier to what a circumstance is worth.

    Returns `(used, capped)`. The requested number is kept by the caller rather
    than discarded: a model that asked for +40 should be visible in the record.
    """
    try:
        asked = int(str(value).strip())
    except (TypeError, ValueError):
        return 0, False
    if abs(asked) <= CIRCUMSTANCE_BOUND:
        return asked, False
    return (CIRCUMSTANCE_BOUND if asked > 0 else -CIRCUMSTANCE_BOUND), True


def seed_stats(raw: Any) -> dict[str, int]:
    """Turn a character's free-form `stats` into starting values for a story.

    A card or a hand-written sheet arrives as `{"strength": 14}`, as
    `{"attributes": {...}, "skills": {...}}`, or as a list of named entries.
    Numbers that cannot be read are dropped rather than guessed at, and the
    story's document — not the library character — is what later changes touch,
    so two saves of the same imported hero can drift apart on purpose.
    """
    out: dict[str, int] = {}

    def take(name: Any, value: Any) -> None:
        if not isinstance(name, str):
            return
        key = name.strip()[:80]
        whole = _whole(value)
        if key and whole is not None and key not in out:
            out[key] = whole

    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                for inner_name, inner in value.items():
                    take(inner_name, inner)
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict):
                        take(entry.get("name"), entry.get("value", entry.get("bonus")))
            else:
                take(key, value)
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict):
                take(entry.get("name"), entry.get("value", entry.get("bonus")))
    return out
