"""Authoritative story state: one small document, changed only through here.

Narrative output is a *proposal*; this module is the judge (spec §2: "LLM
output is a proposal; a validator commits or rejects it. Narrative text never
silently mutates state"). Every request gets a verdict and every verdict is
kept as an audit row, so a player can see exactly why "you lose 3 health" did
or did not take.

The document is deliberately small and flat — stats, inventory, equipment,
quests, relationships, flags, recent checks — because state the model can
actually hold in mind is state that stays consistent. Hard caps everywhere:
a chatty model must not be able to mint a thousand magic items or zero out a
stat by accident.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from app.story import dice, sheets

STATE_VERSION = 1

# Caps. Generous for a real story, tight enough that a runaway model can't
# grow the document past what the context budget can carry.
MAX_STATS = 40
STAT_BOUND = 999
MAX_INVENTORY = 200
MAX_QTY = 999
MAX_EQUIPMENT_SLOTS = 20
MAX_QUESTS = 50
MAX_RELATIONSHIPS = 50
RELATION_BOUND = 100
MAX_FLAGS = 60
MAX_CHECKS_KEPT = 5
MAX_NAME = 80
MAX_NOTE = 400
MAX_FLAG_VALUE = 200
MAX_CHANGES_PER_TURN = 12

QUEST_STATUSES = ("active", "done", "failed")

# Rule for numbers: a *set* outside the range is refused (the model invented a
# stat value that cannot exist), a *delta* that overshoots is clamped (the
# intent is clear, the world just has a ceiling).
DELTA_INPUT_BOUND = 1000

# Models reach for many spellings of the same intent. Aliasing the common
# ones turns a rejection into a committed change; the audit row records the
# original op so the drift stays visible.
ALIASES = {
    "add_item": "item.add",
    "give_item": "item.add",
    "inventory.add": "item.add",
    "remove_item": "item.remove",
    "take_item": "item.remove",
    "inventory.remove": "item.remove",
    "stat_change": "stat.delta",
    "stat.adjust": "stat.delta",
    "change_stat": "stat.delta",
    "relationship_change": "relationship.delta",
    "quest_update": "quest.status",
    "roll": "check.roll",
    "dice.roll": "check.roll",
}


_MISSING = object()


class Reject(Exception):
    """A proposal the rules refuse. `code` is stable, `message` is for humans."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass
class Verdict:
    op: str
    payload: dict = field(default_factory=dict)
    status: str = "rejected"  # committed | rejected
    reason: str | None = None
    result: dict | None = None

    @property
    def committed(self) -> bool:
        return self.status == "committed"

    def as_dict(self) -> dict:
        """Wire shape: what was asked, whether it took, and what happened."""
        return {
            "op": self.op,
            "payload": self.payload,
            "status": self.status,
            "reason": self.reason,
            "result": self.result,
        }


def empty_state() -> dict:
    return {
        "version": STATE_VERSION,
        "stats": {},
        "inventory": [],
        "equipment": {},
        "quests": [],
        "relationships": {},
        "flags": {},
        "checks": [],
    }


def _stored_number(value: Any, lo: float, hi: float) -> int | float | None:
    """Read a number that is already in a document, or return None.

    A stat stored as "50" is a formatting slip worth keeping (same policy as
    incoming proposals); one that cannot be read at all is dropped rather than
    guessed at, because a guessed stat silently becomes canon on the next
    write.
    """
    try:
        return _coerce_number(value, "value", lo, hi)
    except Reject:
        return None


def normalize_state(raw: Any) -> dict:
    """Fill in whatever a stored document is missing, dropping junk keys."""
    base = empty_state()
    if not isinstance(raw, dict):
        return base
    stats = raw.get("stats")
    if isinstance(stats, dict):
        kept_stats = {}
        for k, v in list(stats.items())[:MAX_STATS]:
            number = _stored_number(v, -STAT_BOUND, STAT_BOUND)
            if number is not None:
                kept_stats[str(k)[:MAX_NAME]] = number
        base["stats"] = kept_stats
    inventory = raw.get("inventory")
    if isinstance(inventory, list):
        for entry in inventory[:MAX_INVENTORY]:
            # A bare string is an older/hand-written shape that still carries
            # a real item; an entry with no name at all cannot be used.
            if isinstance(entry, str) and entry.strip():
                base["inventory"].append({"name": entry[:MAX_NAME], "qty": 1})
            elif isinstance(entry, dict) and isinstance(entry.get("name"), str):
                try:
                    qty = _coerce_number(entry.get("qty", 1), "qty", 1, MAX_QTY)
                except Reject:
                    qty = 1
                base["inventory"].append({"name": entry["name"][:MAX_NAME], "qty": qty})
    equipment = raw.get("equipment")
    if isinstance(equipment, dict):
        base["equipment"] = {
            str(slot)[:MAX_NAME]: (None if item is None else str(item)[:MAX_NAME])
            for slot, item in list(equipment.items())[:MAX_EQUIPMENT_SLOTS]
        }
    quests = raw.get("quests")
    if isinstance(quests, list):
        for q in quests[:MAX_QUESTS]:
            if isinstance(q, dict) and isinstance(q.get("name"), str):
                status = q.get("status") if q.get("status") in QUEST_STATUSES else "active"
                base["quests"].append(
                    {
                        "name": q["name"][:MAX_NAME],
                        "note": (q.get("note") or "")[:MAX_NOTE] or None,
                        "status": status,
                    }
                )
    rel = raw.get("relationships")
    if isinstance(rel, dict):
        kept_rel = {}
        for k, v in list(rel.items())[:MAX_RELATIONSHIPS]:
            number = _stored_number(v, -RELATION_BOUND, RELATION_BOUND)
            if number is not None:
                kept_rel[str(k)[:MAX_NAME]] = number
        base["relationships"] = kept_rel
    flags = raw.get("flags")
    if isinstance(flags, dict):
        # A flag is a scalar by rule (same as flag.set): a nested document is
        # where a model would hide a whole alternate state, so it does not
        # survive the read.
        base["flags"] = {
            str(k)[:MAX_NAME]: (v[:MAX_FLAG_VALUE] if isinstance(v, str) else v)
            for k, v in list(flags.items())[:MAX_FLAGS]
            if isinstance(v, (bool, int, float, str))
        }
    checks = raw.get("checks")
    if isinstance(checks, list):
        base["checks"] = [c for c in checks[-MAX_CHECKS_KEPT:] if isinstance(c, dict)]
    return base


# -- payload coercion ----------------------------------------------------


def _name(payload: dict, key: str = "name") -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise Reject("bad_payload", f"'{key}' must be a non-empty string")
    return value.strip()[:MAX_NAME]


def _coerce_number(value: Any, label: str, lo: float, hi: float, *, integer: bool = True) -> int | float:
    """Tolerant about quoting, strict about type and range.

    Models quote numbers constantly ("qty": "2"): trust the intent, refuse the
    garbage (lists, booleans posing as counts, infinities out of range).
    """
    if isinstance(value, bool) or value is None:
        raise Reject("bad_payload", f"'{label}' must be a number")
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise Reject("bad_payload", f"'{label}' must be a number") from None
    if not isinstance(value, (int, float)):
        raise Reject("bad_payload", f"'{label}' must be a number")
    if integer:
        value = int(round(float(value)))
    if not lo <= value <= hi:
        raise Reject("out_of_range", f"'{label}' must be between {lo} and {hi}")
    return value


def _num(
    payload: dict, key: str, lo: float, hi: float, *, integer: bool = True, default: Any = _MISSING
) -> int | float:
    if payload.get(key) is None and default is not _MISSING:
        return _coerce_number(default, f"{key}", lo, hi, integer=integer)
    return _coerce_number(payload.get(key), key, lo, hi, integer=integer)


def _find_item(state: dict, name: str) -> int | None:
    lowered = name.lower()
    for i, entry in enumerate(state["inventory"]):
        if entry["name"].lower() == lowered:
            return i
    return None


def _find_quest(state: dict, name: str) -> int | None:
    lowered = name.lower()
    for i, q in enumerate(state["quests"]):
        if q["name"].lower() == lowered:
            return i
    return None


# -- ops ------------------------------------------------------------------
# Each op mutates `state` in place and returns what actually happened, so the
# audit row can show the clamped truth rather than the model's request.


def _op_stat_set(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    value = _num(payload, "value", -STAT_BOUND, STAT_BOUND)
    existed = name in state["stats"]
    if not existed and len(state["stats"]) >= MAX_STATS:
        raise Reject("too_many_stats", f"a story tracks at most {MAX_STATS} stats")
    state["stats"][name] = value
    return {"stat": name, "value": value, "created": not existed}


def _op_stat_delta(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    requested = _num(payload, "delta", -DELTA_INPUT_BOUND, DELTA_INPUT_BOUND)
    delta = max(-STAT_BOUND, min(STAT_BOUND, requested))
    current = state["stats"].get(name, 0)
    if name not in state["stats"] and len(state["stats"]) >= MAX_STATS:
        raise Reject("too_many_stats", f"a story tracks at most {MAX_STATS} stats")
    new = max(-STAT_BOUND, min(STAT_BOUND, current + delta))
    state["stats"][name] = new
    return {"stat": name, "from": current, "to": new, "applied": delta, "clamped": new != current + requested}


def _op_item_add(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    qty = _num(payload, "qty", 1, MAX_QTY, default=1)
    idx = _find_item(state, name)
    if idx is None:
        if len(state["inventory"]) >= MAX_INVENTORY:
            raise Reject("inventory_full", f"at most {MAX_INVENTORY} different items")
        state["inventory"].append({"name": name, "qty": qty})
        return {"item": name, "qty": qty, "total": qty, "created": True}
    entry = state["inventory"][idx]
    entry["qty"] = min(MAX_QTY, entry["qty"] + qty)
    return {"item": entry["name"], "qty": qty, "total": entry["qty"], "created": False}


def _op_item_remove(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    qty = _num(payload, "qty", 1, MAX_QTY, default=1)
    idx = _find_item(state, name)
    if idx is None:
        raise Reject("not_in_inventory", f"'{name}' is not carried")
    entry = state["inventory"][idx]
    remaining = entry["qty"] - qty
    if remaining <= 0:
        state["inventory"].pop(idx)
        return {"item": name, "qty": entry["qty"], "total": 0, "dropped": True}
    entry["qty"] = remaining
    return {"item": name, "qty": qty, "total": remaining, "dropped": False}


def _op_equip_set(state: dict, payload: dict, ctx: dict) -> dict:
    slot = _name(payload, "slot")
    item = payload.get("item")
    if item is None:
        previous = state["equipment"].pop(slot, None)
        return {"slot": slot, "item": None, "unequipped": previous}
    if not isinstance(item, str) or not item.strip():
        raise Reject("bad_payload", "'item' must be a name or null")
    item = item.strip()[:MAX_NAME]
    if _find_item(state, item) is None:
        raise Reject("not_in_inventory", f"cannot equip '{item}': not carried")
    state["equipment"][slot] = item
    return {"slot": slot, "item": item}


def _op_quest_add(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    if _find_quest(state, name) is not None:
        raise Reject("quest_exists", f"'{name}' is already tracked")
    if len(state["quests"]) >= MAX_QUESTS:
        raise Reject("too_many_quests", f"a story tracks at most {MAX_QUESTS} quests")
    note = payload.get("note")
    note = note.strip()[:MAX_NOTE] if isinstance(note, str) and note.strip() else None
    state["quests"].append({"name": name, "note": note, "status": "active"})
    return {"quest": name, "status": "active"}


def _op_quest_status(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    status = payload.get("status")
    if status in ("complete", "completed", "finished"):
        status = "done"
    if status not in QUEST_STATUSES:
        raise Reject("bad_payload", f"status must be one of {', '.join(QUEST_STATUSES)}")
    idx = _find_quest(state, name)
    if idx is None:
        raise Reject("unknown_quest", f"'{name}' is not a tracked quest")
    previous = state["quests"][idx]["status"]
    state["quests"][idx]["status"] = status
    return {"quest": name, "from": previous, "to": status}


def _op_relationship_delta(state: dict, payload: dict, ctx: dict) -> dict:
    other = _name(payload, "with")
    requested = _num(payload, "delta", -DELTA_INPUT_BOUND, DELTA_INPUT_BOUND)
    delta = max(-RELATION_BOUND, min(RELATION_BOUND, requested))
    if other not in state["relationships"] and len(state["relationships"]) >= MAX_RELATIONSHIPS:
        raise Reject("too_many_relationships", f"at most {MAX_RELATIONSHIPS} tracked people")
    current = state["relationships"].get(other, 0)
    new = max(-RELATION_BOUND, min(RELATION_BOUND, current + delta))
    state["relationships"][other] = new
    return {"with": other, "from": current, "to": new, "applied": delta, "clamped": new != current + requested}


def _op_flag_set(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    value = payload.get("value")
    if isinstance(value, str):
        value = value.strip()[:MAX_FLAG_VALUE]
    elif not isinstance(value, (bool, int, float)):
        raise Reject("bad_payload", "flag value must be text, a number, true or false")
    if name not in state["flags"] and len(state["flags"]) >= MAX_FLAGS:
        raise Reject("too_many_flags", f"a story tracks at most {MAX_FLAGS} flags")
    state["flags"][name] = value
    return {"flag": name, "value": value}


def _op_flag_clear(state: dict, payload: dict, ctx: dict) -> dict:
    name = _name(payload)
    if name not in state["flags"]:
        raise Reject("unknown_flag", f"'{name}' was never set")
    state["flags"].pop(name)
    return {"flag": name, "cleared": True}


def _op_check_roll(state: dict, payload: dict, ctx: dict) -> dict:
    """The model proposes the test; the sheet and the dice decide the rest.

    The bonus is not up for offer. Whatever skill the proposal names is looked
    up in this story's own stats, and a number typed into the proposal is
    treated as a circumstance and capped — see `app/story/sheets.py`.
    """
    try:
        dc = _num(payload, "dc", 1, dice.MAX_DC)
        asked = _num(payload, "bonus", -dice.MAX_MODIFIER, dice.MAX_MODIFIER) if "bonus" in payload else 0
        expression = payload.get("expression") or "1d20"
        sheet = sheets.bonus(state, payload.get("skill"))
        circumstance, capped = sheets.circumstance(asked)
        result = dice.check(
            dc=int(dc),
            skill=sheet["skill_label"],
            bonus=sheet["skill_value"] + circumstance,
            expression=expression if isinstance(expression, str) else "1d20",
            rng=ctx.get("rng"),
        )
    except dice.DiceError as exc:
        raise Reject("bad_dice", str(exc)) from None
    row = result.as_dict()
    row.update(sheet)
    row["circumstance"] = circumstance
    if capped:
        # The asked-for number stays in the record. A proposal that tried to
        # buy a success should be legible to whoever reads the audit later.
        row["bonus_requested"] = int(asked)
        row["note"] = (
            f"a bonus of {int(asked)} was asked for; a circumstance is worth "
            f"{circumstance:+d}, so the roll used the sheet's "
            f"{sheet['skill_value']:+d} plus {circumstance:+d}"
        )
    state["checks"].append(row)
    state["checks"] = state["checks"][-MAX_CHECKS_KEPT:]
    return row


OPS: dict[str, Callable[[dict, dict, dict], dict]] = {
    "stat.set": _op_stat_set,
    "stat.delta": _op_stat_delta,
    "item.add": _op_item_add,
    "item.remove": _op_item_remove,
    "equip.set": _op_equip_set,
    "quest.add": _op_quest_add,
    "quest.status": _op_quest_status,
    "relationship.delta": _op_relationship_delta,
    "flag.set": _op_flag_set,
    "flag.clear": _op_flag_clear,
    "check.roll": _op_check_roll,
}


def _proposal_op(proposal: Any) -> str:
    """Best-effort op name for an audit row we are refusing sight unseen."""
    if isinstance(proposal, dict):
        raw = proposal.get("op") or proposal.get("action") or proposal.get("type")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()[:MAX_NAME]
        return "<missing>"
    return "<invalid>"


def apply_change(
    state: dict, proposal: Any, *, ctx: dict | None = None
) -> tuple[dict, Verdict]:
    """Apply one proposal to a copy of `state`. Never raises for bad input."""
    ctx = ctx or {}
    state = normalize_state(state)
    if not isinstance(proposal, dict):
        return state, Verdict(op="<invalid>", status="rejected", reason="not_an_object")
    raw_op = proposal.get("op") or proposal.get("action") or proposal.get("type")
    if not isinstance(raw_op, str) or not raw_op.strip():
        return state, Verdict(op="<missing>", payload=proposal, status="rejected", reason="missing_op")
    raw_op = raw_op.strip()
    op = ALIASES.get(raw_op, raw_op)
    payload = {k: v for k, v in proposal.items() if k not in ("op", "action", "type")}
    handler = OPS.get(op)
    if handler is None:
        return state, Verdict(
            op=raw_op[:MAX_NAME],
            payload=payload,
            status="rejected",
            reason=f"unknown_op: allowed are {', '.join(sorted(OPS))}",
        )
    # Handlers mutate a candidate copy: a refusal halfway through must leave
    # the document exactly as it was, not half-applied.
    working = copy.deepcopy(state)
    try:
        result = handler(working, payload, ctx)
    except Reject as exc:
        return state, Verdict(op=op, payload=payload, status="rejected", reason=f"{exc.code}: {exc.message}")
    except (TypeError, ValueError, AttributeError) as exc:
        # A handler must never take the turn down with it.
        return state, Verdict(op=op, payload=payload, status="rejected", reason=f"validator_error: {exc}")
    if op != raw_op:
        result = {**result, "aliased_from": raw_op}
    return working, Verdict(op=op, payload=payload, status="committed", result=result)


def apply_changes(
    state: dict, proposals: Any, *, ctx: dict | None = None
) -> tuple[dict, list[Verdict]]:
    """Apply proposals in order; one refusal does not void the others.

    Per-proposal verdicts are what make the audit trail useful — "the item was
    added but the stat delta was out of range" beats "the turn's changes
    failed". Anything past MAX_CHANGES_PER_TURN is refused outright: a turn
    that rewrites the whole sheet is a model having a fit, not play.
    """
    state = normalize_state(state)
    if not isinstance(proposals, list):
        if proposals is None:
            return state, []
        return state, [Verdict(op="<invalid>", status="rejected", reason="changes_must_be_a_list")]
    verdicts: list[Verdict] = []
    for i, proposal in enumerate(proposals):
        if i >= MAX_CHANGES_PER_TURN:
            verdicts.append(
                Verdict(
                    op=_proposal_op(proposal),
                    payload=proposal if isinstance(proposal, dict) else {},
                    status="rejected",
                    reason=f"too_many_changes: at most {MAX_CHANGES_PER_TURN} per turn",
                )
            )
            continue
        state, verdict = apply_change(state, proposal, ctx=ctx)
        verdicts.append(verdict)
    return state, verdicts


# -- rendering ------------------------------------------------------------


def state_block(state: dict, budget: int = 1_200) -> str:
    """Compact human/model-readable state, or "" when there is nothing yet.

    Sections are added cheapest-first and the block is dropped whole rather
    than truncated mid-line: a half-rendered inventory is worse than none,
    because the model would treat the missing items as gone.
    """
    s = normalize_state(state)
    lines: list[str] = []
    if s["stats"]:
        lines.append("Stats: " + ", ".join(f"{k}={v}" for k, v in list(s["stats"].items())[:20]))
    if s["inventory"]:
        lines.append(
            "Inventory: "
            + ", ".join(
                f"{e['name']} x{e['qty']}" if e["qty"] != 1 else e["name"]
                for e in s["inventory"][:30]
            )
        )
    if s["equipment"]:
        lines.append(
            "Worn: " + ", ".join(f"{v} in {k}" if v else f"(empty {k})" for k, v in s["equipment"].items())
        )
    if s["quests"]:
        active = ", ".join(
            f"{q['name']} [{q['status']}]" for q in s["quests"][:15] if q["status"] == "active"
        )
        lines.append("Quests: " + (active if active else "all resolved"))
    if s["relationships"]:
        lines.append(
            "Relationships: "
            + ", ".join(f"{k}: {v:+d}" for k, v in list(s["relationships"].items())[:15])
        )
    if s["flags"]:
        lines.append("Flags: " + ", ".join(f"{k}={v}" for k, v in list(s["flags"].items())[:20]))
    if s["checks"]:
        rolls = []
        for c in s["checks"]:
            label = c.get("skill") or "check"
            bonus = c.get("bonus") or 0
            source = c.get("source")
            why = " sheet" if source == "sheet" else (" untrained" if source == "untrained" else "")
            if bonus:
                tail = f" {bonus:+d}{why}"
            else:
                tail = why
            rolls.append(
                f"{label} DC{c.get('dc')} → {c.get('total')}{tail}"
                f" {'success' if c.get('success') else 'failure'}"
            )
        lines.append("Recent rolls (already decided, narrate them): " + "; ".join(rolls))
    if not lines:
        return ""
    block = "\n".join(lines)
    return block if len(block) <= budget else ""


def describe_verdicts(verdicts: list[Verdict]) -> str:
    """One-line log of a turn's proposals — what the server console shows."""
    committed = sum(1 for v in verdicts if v.committed)
    return f"{committed}/{len(verdicts)} state changes committed"
