"""A check reads the sheet. Tests for `app/story/sheets.py` and its use in a roll.

The hole these close is specific and was real: `check.roll` carried a skill
*label* for display and a `bonus` that was added to the dice, so the number
that decided success came from whoever wrote the proposal — the model included.
`{"skill": "persuasion", "bonus": 40}` was a guaranteed success with a nice
caption. Everything here exists to keep that from coming back quietly: the
modifier comes off the document, a typed number is a capped circumstance, and
both are legible in the result.
"""

from __future__ import annotations

import random

from app.story import dice, sheets, state as rules


def test_a_label_finds_the_stat_the_player_means():
    stats = {"Perception": 4, "perception (wisdom)": 6, "athletics": 2, "hp": "a lot"}
    assert sheets.lookup(stats, "perception") == ("Perception", 4)
    assert sheets.lookup(stats, "PERCEPTION") == ("Perception", 4)
    assert sheets.lookup(stats, "Perception (Wisdom)") == ("perception (wisdom)", 6)
    assert sheets.lookup(stats, "Athletics / Climbing") == ("athletics", 2)
    # A stat that is not a number is not a bonus either way.
    assert sheets.lookup(stats, "hp") is None
    assert sheets.lookup(stats, "singing") is None
    assert sheets.lookup(stats, None) is None
    assert sheets.lookup("not a dict", "perception") is None


def test_a_shared_word_is_not_a_coin_flip():
    stats = {"attack": 3, "attack (ranged)": 5}
    assert sheets.lookup(stats, "attack") == ("attack", 3)  # exact wins outright
    # Two keys hold the fragment, so no key wins: guessing is worse than nothing.
    assert sheets.lookup(stats, "tack") is None
    assert sheets.lookup(stats, "crit") is None


def test_a_roll_takes_its_modifier_from_the_sheet():
    doc = rules.normalize_state({"stats": {"persuasion": 6}})
    die = dice.roll("1d20", random.Random(11)).total
    _, verdict = rules.apply_change(
        doc,
        {"op": "check.roll", "skill": "Persuasion", "dc": 15},
        ctx={"rng": random.Random(11)},
    )
    assert verdict.status == "committed"
    r = verdict.result
    assert r["source"] == "sheet" and r["stat"] == "persuasion"
    assert r["skill_value"] == 6 and r["bonus"] == 6
    assert r["total"] == die and r["success"] is (die + 6 >= 15)


def test_a_number_typed_into_the_proposal_is_worth_five_at_most():
    doc = rules.normalize_state({"stats": {"persuasion": 6}})
    _, verdict = rules.apply_change(
        doc,
        {"op": "check.roll", "skill": "persuasion", "dc": 40, "bonus": 40},
        ctx={"rng": random.Random(3)},
    )
    r = verdict.result
    # Six off the sheet plus five of circumstance: DC 40 is out of reach, and
    # under the old rule the same proposal would have succeeded.
    assert r["bonus"] == 11
    assert r["success"] is False
    assert r["bonus_requested"] == 40
    assert "40" in r["note"] and "+5" in r["note"]


def test_a_circumstance_smaller_than_the_cap_still_moves_the_roll():
    doc = rules.normalize_state({"stats": {"climb": 2}})
    _, verdict = rules.apply_change(
        doc,
        {"op": "check.roll", "skill": "climb", "dc": 9, "bonus": -3},
        ctx={"rng": random.Random(4)},
    )
    r = verdict.result
    assert r["bonus"] == -1 and r["circumstance"] == -3
    assert "bonus_requested" not in r and "note" not in r


def test_an_unlisted_skill_is_untrained_not_invented():
    doc = rules.normalize_state({"stats": {"persuasion": 6}})
    _, verdict = rules.apply_change(
        doc, {"op": "check.roll", "skill": "singing", "dc": 8}, ctx={"rng": random.Random(5)}
    )
    r = verdict.result
    assert r["source"] == "untrained" and r["skill_value"] == 0 and r["bonus"] == 0
    assert r["skill"] == "singing"


def test_a_roll_with_no_skill_says_so():
    _, verdict = rules.apply_change(
        rules.empty_state(), {"op": "check.roll", "dc": 5}, ctx={"rng": random.Random(1)}
    )
    assert verdict.result["source"] == "none"
    assert verdict.result["skill"] is None and verdict.result["bonus"] == 0


def test_a_negative_stat_is_a_penalty_not_a_typo():
    doc = rules.normalize_state({"stats": {"cursed aim": -3}})
    _, verdict = rules.apply_change(
        doc, {"op": "check.roll", "skill": "Cursed Aim", "dc": 12}, ctx={"rng": random.Random(2)}
    )
    assert verdict.result["skill_value"] == -3 and verdict.result["bonus"] == -3


def test_the_roll_line_says_where_the_bonus_came_from():
    doc = rules.normalize_state({"stats": {"perception": 4}})
    trained, _ = rules.apply_change(
        doc, {"op": "check.roll", "skill": "perception", "dc": 12}, ctx={"rng": random.Random(6)}
    )
    block = rules.state_block(trained)
    assert "perception DC12" in block and "+4 sheet" in block

    raw = rules.normalize_state({"stats": {"perception": 4}})
    amateur, _ = rules.apply_change(
        raw, {"op": "check.roll", "skill": "poetry", "dc": 12}, ctx={"rng": random.Random(6)}
    )
    amateur_block = rules.state_block(amateur)
    assert "poetry DC12" in amateur_block and "untrained" in amateur_block
    assert "+0" not in amateur_block  # nothing to add, nothing to explain twice


def test_a_character_sheet_seeds_whole_numbers_only():
    assert sheets.seed_stats({"strength": 14, "hp": "high", "luck": "7"}) == {
        "strength": 14,
        "luck": 7,
    }
    assert sheets.seed_stats(
        {"attributes": {"might": 5}, "skills": {"lying": 2}, "notes": "loud"}
    ) == {"might": 5, "lying": 2}
    assert sheets.seed_stats(
        [{"name": "Smile", "value": 3}, {"name": "Ruin", "bonus": -1}]
    ) == {"Smile": 3, "Ruin": -1}
    assert sheets.seed_stats({"a": 2.5}) == {}
    assert sheets.seed_stats(None) == {}
    assert sheets.seed_stats("graceful") == {}
