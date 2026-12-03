"""The rules core (app/story/state.py, app/story/dice.py) as pure functions.

No HTTP in this file on purpose. The pipeline's whole claim is that the rules
hold no matter who asks, so they get tested by calling the validator with the
nastiest thing a model could plausibly emit — quoted numbers, invented ops, a
delta of 5000, a dice expression of "banana".
"""

from __future__ import annotations

import random

import pytest

from app.story import dice, state as rules


# --------------------------------------------------------------------------- dice


def test_dice_is_reproducible_under_a_seed():
    a = dice.roll("2d6+3", random.Random(11))
    b = dice.roll("2d6+3", random.Random(11))
    assert a == b
    assert a.rolls == b.rolls and a.total == sum(a.rolls) + 3
    assert len(a.rolls) == 2
    assert a.expression == "2d6+3"


def test_dice_count_defaults_to_one_and_minus_modifiers_work():
    assert dice.parse("d20") == (1, 20, 0)
    assert dice.parse("D8") == (1, 8, 0)
    assert dice.parse("3d8-2") == (3, 8, -2)
    assert dice.parse(" 1d4 + 1 ") == (1, 4, 1)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "banana",
        "2*6",
        "0d6",  # no dice
        "21d4",  # over MAX_DICE
        "1d1",  # a one-sided die decides nothing
        "1d1001",  # over MAX_SIDES
        "1d6+1001",  # over MAX_MODIFIER
        "3d6+3d2",
        None,
        7,
    ],
)
def test_dice_expressions_that_are_refused(expression):
    with pytest.raises(dice.DiceError):
        dice.roll(expression)


def test_check_is_decided_by_the_dc_not_by_anyone_narrating():
    # Same die, three DCs: only the target moves the verdict.
    roll_value = dice.roll("1d20", random.Random(4)).total
    for dc in (1, roll_value, roll_value + 1):
        got = dice.check(dc=dc, rng=random.Random(4))
        assert got.roll.total == roll_value
        assert got.success is (roll_value >= dc)


def test_check_bonus_tips_a_failed_roll():
    failed = dice.check(dc=20, rng=random.Random(2))
    if not failed.success:
        tipped = dice.check(dc=20, bonus=20, rng=random.Random(2))
        assert tipped.success
    assert failed.as_dict()["expression"] == "1d20"


@pytest.mark.parametrize("dc", [0, -5, 1001, "abc", True, None])
def test_check_targets_that_are_refused(dc):
    with pytest.raises(dice.DiceError):
        dice.check(dc=dc, rng=random.Random(1))


def test_check_bonus_bounds():
    with pytest.raises(dice.DiceError):
        dice.check(dc=10, bonus=10_001, rng=random.Random(1))


# ------------------------------------------------------------------ committing ops


def commit(proposal, doc=None, seed=1):
    _, verdict = rules.apply_change(
        doc or rules.empty_state(), proposal, ctx={"rng": random.Random(seed)}
    )
    return verdict


@pytest.mark.parametrize(
    "proposal, key, expected",
    [
        ({"op": "stat.set", "name": "gold", "value": 12}, "value", 12),
        ({"op": "stat.delta", "name": "hp", "delta": -3}, "to", -3),
        ({"op": "item.add", "name": "Rope", "qty": 2}, "total", 2),
        ({"op": "quest.add", "name": "Find the ford"}, "status", "active"),
        ({"op": "flag.set", "name": "alarm", "value": True}, "value", True),
        ({"op": "check.roll", "skill": "athletics", "dc": 5}, "success", True),
    ],
)
def test_ops_commit_and_report_what_happened(proposal, key, expected):
    verdict = commit(proposal)
    assert verdict.committed, verdict.reason
    assert verdict.result[key] == expected


def test_equipping_requires_carrying_it():
    """You cannot wear what you are not holding — the model tries this more
    often than any other inventory shortcut."""
    verdict = commit({"op": "equip.set", "slot": "hand", "item": "Torch"})
    assert verdict.status == "rejected" and verdict.reason.startswith("not_in_inventory")

    doc = rules.empty_state()
    doc, _ = rules.apply_change(doc, {"op": "item.add", "name": "Torch"})
    verdict = commit({"op": "equip.set", "slot": "hand", "item": "Torch"}, doc=doc)
    assert verdict.committed and verdict.result == {"slot": "hand", "item": "Torch"}


def test_item_add_then_remove_accumulates_and_drops():
    doc = rules.empty_state()
    doc, v1 = rules.apply_change(doc, {"op": "item.add", "name": "Oil flask", "qty": 3})
    assert v1.result["total"] == 3
    doc, v2 = rules.apply_change(doc, {"op": "item.remove", "name": "Oil flask", "qty": 1})
    assert v2.result["total"] == 2 and not v2.result["dropped"]
    doc, v3 = rules.apply_change(doc, {"op": "item.remove", "name": "Oil flask", "qty": 2})
    assert v3.result["dropped"]
    assert doc["inventory"] == []


def test_quest_status_aliases_land_on_the_canonical_value():
    doc = rules.empty_state()
    doc, _ = rules.apply_change(doc, {"op": "quest.add", "name": "Pay the ferryman"})
    for word, want in (("complete", "done"), ("done", "done"), ("failed", "failed")):
        doc, verdict = rules.apply_change(
            doc, {"op": "quest.status", "name": "Pay the ferryman", "status": word}
        )
        assert verdict.committed, verdict.reason
        assert verdict.result["to"] == want


def test_deltas_that_overshoot_are_clamped_not_invented():
    """A +150 relationship change is a real intent against a bounded world:
    apply the most the world can hold and say so, instead of either lying
    silently or refusing a scene that plainly happened."""
    verdict = commit({"op": "relationship.delta", "with": "Mira", "delta": 150})
    assert verdict.committed
    assert verdict.result["to"] == rules.RELATION_BOUND
    assert verdict.result["applied"] == rules.RELATION_BOUND
    assert verdict.result["clamped"] is True


def test_a_roll_is_recorded_once_and_the_list_stays_bounded():
    doc = rules.empty_state()
    for i in range(8):
        doc, verdict = rules.apply_change(
            doc, {"op": "check.roll", "dc": 10}, ctx={"rng": random.Random(i)}
        )
        assert verdict.committed
    assert len(doc["checks"]) == rules.MAX_CHECKS_KEPT


# ------------------------------------------------------------------- refusing ops


@pytest.mark.parametrize(
    "proposal, code",
    [
        ({"op": "stat.set", "name": "gold", "value": 10**9}, "out_of_range"),
        ({"op": "stat.set", "name": "gold"}, "bad_payload"),
        ({"op": "stat.delta", "name": "hp", "delta": "lots"}, "bad_payload"),
        ({"op": "stat.delta", "name": "hp", "delta": 50_000}, "out_of_range"),
        ({"op": "item.add", "name": "   "}, "bad_payload"),
        ({"op": "item.remove", "name": "Ghost sword"}, "not_in_inventory"),
        ({"op": "equip.set", "slot": "hand", "item": "Ghost sword"}, "not_in_inventory"),
        ({"op": "quest.status", "name": "Never proposed", "status": "done"}, "unknown_quest"),
        ({"op": "quest.add", "name": "Already here"}, "quest_exists"),
        ({"op": "flag.clear", "name": "never set"}, "unknown_flag"),
        # a DC that is not a number is a payload fault; a bad expression is the
        # dice's complaint. The two codes stay distinct so a dashboard can tell
        # "the model can't count" from "the model invented dice".
        ({"op": "check.roll", "skill": "lies", "dc": "abc"}, "bad_payload"),
        ({"op": "check.roll", "skill": "lies", "dc": 10, "expression": "banana"}, "bad_dice"),
        ({"op": "wizard.summon", "who": "anything"}, "unknown_op"),
        ({"op": "stat.set", "name": True, "value": 1}, "bad_payload"),
        ({"op": "stat.set", "name": "hp", "value": [1, 2]}, "bad_payload"),
    ],
)
def test_refusals_carry_a_stable_code(proposal, code):
    doc = rules.empty_state()
    if proposal["op"] == "quest.add" and proposal["name"] == "Already here":
        doc, _ = rules.apply_change(doc, {"op": "quest.add", "name": "Already here"})
    _, verdict = rules.apply_change(doc, proposal, ctx={"rng": random.Random(3)})
    assert verdict.status == "rejected"
    assert verdict.reason.startswith(code + ":"), verdict.reason


@pytest.mark.parametrize("junk", ["just prose", None, 42, ["op"], {}, {"op": ""}])
def test_proposals_that_are_not_objects_are_refused_without_an_exception(junk):
    doc, verdict = rules.apply_change(rules.empty_state(), junk)
    assert verdict.status == "rejected"
    assert doc == rules.empty_state()


def test_quoted_numbers_are_trusted_but_not_anything_else():
    """Models write "qty": "2" constantly. That is a typo, not an attack;
    "qty": "a sword" still gets refused."""
    ok = commit({"op": "item.add", "name": "Arrow", "qty": "12"})
    assert ok.committed and ok.result["qty"] == 12
    bad = commit({"op": "item.add", "name": "Arrow", "qty": "a sword"})
    assert bad.status == "rejected" and bad.reason.startswith("bad_payload")


def test_a_refusal_leaves_the_document_byte_identical():
    doc = rules.empty_state()
    doc, _ = rules.apply_change(doc, {"op": "item.add", "name": "Lantern", "qty": 1})
    before = copy_of(doc)
    for junk in (
        {"op": "stat.set", "name": "hp", "value": 10**9},
        {"op": "check.roll", "dc": 5, "expression": "banana"},
        {"op": "item.remove", "name": "Nothing"},
        {"op": "quest.status", "name": "Nope", "status": "done"},
    ):
        after, verdict = rules.apply_change(doc, junk, ctx={"rng": random.Random(1)})
        assert not verdict.committed
        assert after == before


def copy_of(doc):
    import copy

    return copy.deepcopy(doc)


# ------------------------------------------------------------------------ aliases


@pytest.mark.parametrize(
    "alias, canonical",
    [
        ("add_item", "item.add"),
        ("give_item", "item.add"),
        ("inventory.add", "item.add"),
        ("remove_item", "item.remove"),
        ("inventory.remove", "item.remove"),
        ("stat_change", "stat.delta"),
        ("stat.adjust", "stat.delta"),
        ("change_stat", "stat.delta"),
        ("relationship_change", "relationship.delta"),
        ("quest_update", "quest.status"),
        ("roll", "check.roll"),
        ("dice.roll", "check.roll"),
    ],
)
def test_common_model_spellings_are_accepted_and_marked(alias, canonical):
    payload = {
        "item.add": {"name": "Bread"},
        "item.remove": {"name": "Bread"},
        "stat.delta": {"name": "hp", "delta": -1},
        "relationship.delta": {"with": "Innkeeper", "delta": 5},
        "quest.status": {"name": "Q", "status": "done"},
        "check.roll": {"dc": 5},
    }[canonical]
    doc = rules.empty_state()
    if canonical in ("item.remove", "quest.status"):
        seed_op = "item.add" if canonical == "item.remove" else "quest.add"
        doc, _ = rules.apply_change(doc, {"op": seed_op, **payload})
    _, verdict = rules.apply_change(
        doc, {"op": alias, **payload}, ctx={"rng": random.Random(1)}
    )
    assert verdict.committed, verdict.reason
    assert verdict.op == canonical
    assert verdict.result["aliased_from"] == alias


def test_aliasing_does_not_hide_a_bad_payload():
    verdict = commit({"op": "add_item", "name": "Crowbar", "qty": "infinite"})
    assert verdict.status == "rejected" and verdict.reason.startswith("bad_payload")


# ------------------------------------------------------------- per-turn and caps


def test_more_than_a_turns_worth_of_changes_is_refused_not_executed():
    proposals = [{"op": "flag.set", "name": f"f{i}", "value": i} for i in range(25)]
    doc, verdicts = rules.apply_changes(rules.empty_state(), proposals)
    assert len(verdicts) == 25
    assert sum(v.committed for v in verdicts) == rules.MAX_CHANGES_PER_TURN
    assert verdicts[rules.MAX_CHANGES_PER_TURN].reason.startswith("too_many_changes")
    assert len(doc["flags"]) == rules.MAX_CHANGES_PER_TURN


def test_inventory_cannot_grow_without_end():
    """MAX_INVENTORY holds across turns, not just inside one batch."""
    doc = rules.empty_state()
    i = 0
    while len(doc["inventory"]) < rules.MAX_INVENTORY and i < 1000:
        batch = [{"op": "item.add", "name": f"pebble {i + n}"} for n in range(rules.MAX_CHANGES_PER_TURN)]
        doc, _ = rules.apply_changes(doc, batch)
        i += rules.MAX_CHANGES_PER_TURN
    assert len(doc["inventory"]) == rules.MAX_INVENTORY
    # and the cap is enforced, not merely reached
    _, verdicts = rules.apply_changes(doc, [{"op": "item.add", "name": "One pebble too many"}])
    assert not verdicts[0].committed


def test_one_bad_proposal_does_not_stop_the_others():
    """Verdicts are per proposal. Refusing the gold the model invented must
    not also eat the rope it legitimately picked up in the same turn."""
    doc, verdicts = rules.apply_changes(
        rules.empty_state(),
        [
            {"op": "item.add", "name": "Hemp rope"},
            {"op": "stat.set", "name": "gold", "value": 10**9},
            {"op": "flag.set", "name": "gate", "value": "open"},
        ],
    )
    assert [v.status for v in verdicts] == ["committed", "rejected", "committed"]
    assert [i["name"] for i in doc["inventory"]] == ["Hemp rope"]
    assert doc["flags"] == {"gate": "open"}
    assert doc["stats"] == {}


# ------------------------------------------------------------------- normalize


def test_a_hand_edited_document_cannot_smuggle_state_in():
    """load_doc re-normalizes on read, so a row edited outside the pipeline
    (or written before the caps existed) cannot carry an over-cap inventory, a
    boolean stat or a non-string item into a turn."""
    raw = {
        "version": 1,
        "stats": {"hp": True, "gold": "50", "mana": 3.7, "junk": [1]},
        "inventory": [{"name": "OK"}, "plain string", {"qty": 2}, None],
        "equipment": "not a mapping",
        "quests": [{"name": "Q", "status": "sideways"}, {}],
        "relationships": {"Mira": "close"},
        "flags": {"x": {"nested": True}},
        "checks": "nope",
    }
    doc = rules.normalize_state(raw)
    assert doc["stats"] == {"gold": 50, "mana": 4}
    # the dict entry survives, an older bare string is still a real item, and
    # a qty with no name is nothing to hold
    assert doc["inventory"] == [{"name": "OK", "qty": 1}, {"name": "plain string", "qty": 1}]
    assert doc["equipment"] == {}
    assert doc["quests"] == [{"name": "Q", "note": None, "status": "active"}]
    assert doc["relationships"] == {}
    assert doc["flags"] == {}  # a flag is a scalar; a nested doc does not survive the read
    assert doc["checks"] == []
    assert doc["version"] == rules.STATE_VERSION


def test_normalize_survives_garbage_input():
    for junk in (None, [], "text", 42, {}):
        doc = rules.normalize_state(junk)
        assert doc == rules.empty_state()


# --------------------------------------------------------------- state_block


def test_an_untouched_story_shows_the_model_no_state_at_all():
    assert rules.state_block(rules.empty_state()) == ""


def test_state_block_names_the_facts_that_matter():
    doc = rules.empty_state()
    doc, _ = rules.apply_changes(
        doc,
        [
            {"op": "stat.set", "name": "gold", "value": 3},
            {"op": "item.add", "name": "Spool of twine", "qty": 2},
            {"op": "equip.set", "slot": "back", "item": "Spool of twine"},
            {"op": "quest.add", "name": "Deliver the letter"},
            {"op": "relationship.delta", "with": "Postmaster", "delta": 20},
            {"op": "check.roll", "skill": "stealth", "dc": 18},
        ],
        ctx={"rng": random.Random(1)},
    )
    block = rules.state_block(doc)
    assert "gold=3" in block
    assert "Spool of twine x2" in block
    assert "back" in block
    assert "Deliver the letter [active]" in block
    assert "Postmaster: +20" in block
    assert "stealth DC18" in block
    assert "already decided" in block  # so the GM narrates it, never re-rolls


def test_a_state_too_big_to_show_honestly_is_left_out_whole():
    """Truncating an inventory reads like a finished one; the model would
    narrate away items the player still holds."""
    doc = rules.empty_state()
    doc, _ = rules.apply_changes(
        doc, [{"op": "item.add", "name": f"a rather long item name number {i}"} for i in range(12)]
    )
    assert rules.state_block(doc, budget=40) == ""
    assert rules.state_block(doc, budget=4000)  # fits when there is room
