"""The state pipeline end-to-end: proposal → validator → document → audit → events.

These are the tests that matter for M2b, because they exercise the claim
rather than the parts: a model that lies about the world changes nothing, a
model that proposes within the rules changes exactly what it asked for, and
either way there is a row afterwards saying what happened and why.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

from fastapi.testclient import TestClient

from app.story import sheets


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def ph(p):
    return {"Authorization": f"Bearer {p.token}"}


def code(res):
    return res.json().get("error", {}).get("code")


@contextmanager
def as_player(admin, username, password="passw0rld2"):
    admin_res = admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": username, "password": password, "role": "player"},
    )
    assert admin_res.status_code == 201, admin_res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password, "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


def seed_narrative_mock(c):
    prov = c.post(
        "/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "statemock"}
    ).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={"provider_id": prov["id"], "model_id": "storyteller-mock"},
    ).json()
    r = c.put(
        "/api/v1/ai/tasks/narrative", headers=h(c), json={"task": "narrative", "profile_id": prof["id"]}
    )
    assert r.status_code == 200
    return prof


class ScriptedGateway:
    """Replies with exactly these payloads, one per call, so a test decides
    what the model claimed instead of hoping a mock echoes something usable."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.calls = 0

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        self.calls += 1
        self.prompts.append(messages[0].content)
        text = self.replies[min(self.calls - 1, len(self.replies) - 1)]

        class Meta:
            model = "scripted-1"
            dropped_params: list[str] = []

        yield ("resolved", Meta())
        yield ("delta", text)


def reply(narrative="The tide is out.", changes=None, choices=("Wade out",)):
    return json.dumps(
        {"narrative": narrative, "choices": list(choices), "changes": changes or []}
    )


@contextmanager
def scripted(c, *replies):
    gateway = ScriptedGateway(*replies)
    original = c.app.state.gateway
    c.app.state.gateway = gateway
    try:
        yield gateway
    finally:
        c.app.state.gateway = original


def events_of(c, type_):
    items = c.get("/api/v1/events?after_seq=0", headers=h(c)).json()["items"]
    return [e for e in items if e["type"] == type_]


def new_story(c, headers, title="Salt and Cinder"):
    res = c.post("/api/v1/stories", headers=headers, json={"title": title, "premise": "P"})
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


# ---------------------------------------------------------------- the pipeline


def test_an_accepted_proposal_becomes_state_and_an_audit_row(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    with scripted(
        c,
        reply(
            "You lift the coil of rope.",
            [
                {"op": "item.add", "name": "Hemp rope", "qty": 2},
                {"op": "stat.set", "name": "gold", "value": 9},
            ],
        ),
    ):
        res = c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Search the wreck."})
        assert res.status_code == 200, res.text
        assert res.json()["turn"]["narrative"] == "You lift the coil of rope."

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()
    assert state["state"]["inventory"] == [{"name": "Hemp rope", "qty": 2}]
    assert state["state"]["stats"] == {"gold": 9}
    assert state["revision"] == 2  # one per committed change

    log = c.get(f"/api/v1/stories/{sid}/state/changes", headers=h(c)).json()["changes"]
    assert [row["op"] for row in log] == ["stat.set", "item.add"]  # newest first
    assert {row["status"] for row in log} == {"committed"}
    assert {row["origin"] for row in log} == {"model"}
    assert log[0]["result"] == {"stat": "gold", "value": 9, "created": True}


def test_the_model_cannot_hand_itself_the_gold(bootstrapped_client):
    """The narrative still ships — a refused number is not the player's
    problem — but the document does not move, and the refusal is on the
    record with its code."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    with scripted(
        c,
        reply(
            "You are suddenly unimaginably rich.",
            [{"op": "stat.set", "name": "gold", "value": 10**9}],
        ),
    ):
        res = c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Claim the vault."})
        assert res.status_code == 200, res.text

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()
    assert state["state"]["stats"] == {}
    assert state["revision"] == 0

    log = c.get(f"/api/v1/stories/{sid}/state/changes", headers=h(c)).json()["changes"]
    assert len(log) == 1
    assert log[0]["status"] == "rejected"
    assert log[0]["reason"].startswith("out_of_range")
    # op lives in its own column; the payload is kept exactly as proposed
    assert log[0]["payload"] == {"name": "gold", "value": 10**9}


def test_prose_about_a_gain_moves_nothing(bootstrapped_client):
    """No clean JSON, no changes — the parser refuses to salvage state from a
    regex, so a rambling reply cannot reorder an inventory by accident."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    with scripted(
        c, "You pick up the crown, gain 500 gold and become king. Changes: gold +500, item crown added."
    ):
        res = c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Loot the tomb."})
        assert res.status_code == 200, res.text

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()
    untouched = dict(state["state"])
    untouched.pop("version")
    assert untouched == {
        "stats": {},
        "inventory": [],
        "equipment": {},
        "quests": [],
        "relationships": {},
        "flags": {},
        "checks": [],
    }
    assert c.get(f"/api/v1/stories/{sid}/state/changes", headers=h(c)).json()["changes"] == []


def test_a_partial_turn_keeps_what_was_earned(bootstrapped_client):
    """Verdicts are per proposal: refusing the invented gold must not also
    eat the rope that was legitimately picked up in the same reply."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    with scripted(
        c,
        reply(
            "You take the rope and the key.",
            [
                {"op": "item.add", "name": "Hemp rope"},
                {"op": "stat.set", "name": "gold", "value": 10**9},
                {"op": "quest.add", "name": "Open the sea gate"},
            ],
        ),
    ):
        c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Salvage."})

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()
    assert [i["name"] for i in state["state"]["inventory"]] == ["Hemp rope"]
    assert [q["name"] for q in state["state"]["quests"]] == ["Open the sea gate"]
    assert state["state"]["stats"] == {}


# -------------------------------------------------------------------- the dice


def test_a_check_is_decided_by_the_server_then_narrated(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    res = c.post(
        f"/api/v1/stories/{sid}/checks", headers=h(c), json={"dc": 12, "skill": "stealth", "bonus": 2}
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "committed"
    assert body["result"]["dc"] == 12 and body["result"]["bonus"] == 2
    assert body["result"]["success"] is (
        body["result"]["total"] + body["result"]["bonus"] >= 12
    )

    # The next turn's prompt carries the outcome, so the GM narrates the roll
    # it was given instead of quietly rolling its own in prose.
    with scripted(c, reply("The guard walks past you.")) as gw:
        c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Freeze."})
    prompt = gw.prompts[0]
    assert "Recent rolls" in prompt
    assert "stealth DC12" in prompt


def test_a_check_with_invented_dice_is_refused(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    res = c.post(
        f"/api/v1/stories/{sid}/checks", headers=h(c), json={"dc": 10, "expression": "banana"}
    )
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "rejected"
    assert res.json()["reason"].startswith("bad_dice")

    # and a target outside the schema never reaches the resolver at all
    assert c.post(f"/api/v1/stories/{sid}/checks", headers=h(c), json={"dc": 0}).status_code == 422


# ----------------------------------------------------------- player-authored writes


def test_player_edits_run_through_the_same_rules(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    res = c.post(
        f"/api/v1/stories/{sid}/state/changes",
        headers=h(c),
        json={
            "changes": [
                {"op": "item.add", "name": "Signal lantern", "qty": 1},
                {"op": "summon.dragon", "name": "Ignore this"},
            ]
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert [v["status"] for v in body["verdicts"]] == ["committed", "rejected"]
    assert body["verdicts"][1]["reason"].startswith("unknown_op")
    assert body["summary"] == "1/2 state changes committed"
    assert [i["name"] for i in body["state"]["inventory"]] == ["Signal lantern"]

    log = c.get(f"/api/v1/stories/{sid}/state/changes", headers=h(c)).json()["changes"]
    assert {row["origin"] for row in log} == {"player"}  # authorship is recorded


def test_the_state_block_is_shown_to_the_player_as_the_model_sees_it(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))
    c.post(
        f"/api/v1/stories/{sid}/state/changes",
        headers=h(c),
        json={"changes": [{"op": "item.add", "name": "Brass key", "qty": 3}]},
    )

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()
    assert "Brass key x3" in state["block"]
    assert "check.roll" in state["ops"]  # the vocabulary is documented, not secret

    with scripted(c, reply("The lock turns.")) as gw:
        c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Unlock it."})
    assert "Brass key x3" in gw.prompts[0]  # same facts, same words


# ------------------------------------------------------------------- isolation


def test_state_follows_story_ownership(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    with as_player(c, "storyowner") as owner, as_player(c, "storythief") as thief:
        sid = new_story(c, ph(owner))

        assert owner.get(f"/api/v1/stories/{sid}/state", headers=ph(owner)).status_code == 200
        assert (
            owner.get(f"/api/v1/stories/{sid}/state/changes", headers=ph(owner)).status_code == 200
        )

        refusals = (
            thief.get(f"/api/v1/stories/{sid}/state", headers=ph(thief)),
            thief.get(f"/api/v1/stories/{sid}/state/changes", headers=ph(thief)),
            thief.post(
                f"/api/v1/stories/{sid}/state/changes",
                headers=ph(thief),
                json={"changes": [{"op": "stat.set", "name": "gold", "value": 5}]},
            ),
            thief.post(f"/api/v1/stories/{sid}/checks", headers=ph(thief), json={"dc": 5}),
        )
        for res in refusals:
            assert res.status_code == 403, res.text
            assert code(res) == "not_your_story", res.text

        # a refusal is a refusal: nothing was written behind it
        state = owner.get(f"/api/v1/stories/{sid}/state", headers=ph(owner)).json()
        assert state["state"]["stats"] == {}
        assert owner.get(f"/api/v1/stories/{sid}/state/changes", headers=ph(owner)).json()["changes"] == []

        for res in (
            thief.get("/api/v1/stories/424242/state", headers=ph(thief)),
            thief.get("/api/v1/stories/424242/state/changes", headers=ph(thief)),
            thief.post("/api/v1/stories/424242/state/changes", headers=ph(thief), json={"changes": []}),
            thief.post("/api/v1/stories/424242/checks", headers=ph(thief), json={"dc": 5}),
        ):
            assert res.status_code == 404, res.text
            assert code(res) == "story_not_found", res.text


def test_state_requires_authentication(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))
    anon = TestClient(c.app)  # the bootstrapped client carries an admin cookie
    for res in (
        anon.get(f"/api/v1/stories/{sid}/state"),
        anon.get(f"/api/v1/stories/{sid}/state/changes"),
        anon.post(f"/api/v1/stories/{sid}/state/changes", json={"changes": []}),
        anon.post(f"/api/v1/stories/{sid}/checks", json={"dc": 5}),
    ):
        assert res.status_code == 401, res.text
        assert code(res) == "auth_required", res.text


# ---------------------------------------------------------------------- events


def test_state_changes_are_durable_events(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))
    with scripted(
        c,
        reply(
            "You pocket the coin.",
            [
                {"op": "item.add", "name": "Silver coin"},
                {"op": "stat.delta", "name": "hp", "delta": -9999},
            ],
        ),
    ):
        c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Pocket the coin."})

    changes = events_of(c, "state.change")
    assert len(changes) == 2
    assert {e["payload"]["status"] for e in changes} == {"committed", "rejected"}
    assert all(e["payload"]["story_id"] == sid for e in changes)
    assert all(e["seq"] for e in changes)  # durable, so a reconnect replays them

    # turn.complete carries the verdicts too: a client need not understand
    # state.change at all to stop showing a gain that never happened.
    complete = events_of(c, "turn.complete")[-1]["payload"]
    assert [c_["status"] for c_ in complete["changes"]] == ["committed", "rejected"]

    # replayable from a later seq, like every other durable event
    after = changes[0]["seq"]
    tail = c.get(f"/api/v1/events?after_seq={after}", headers=h(c)).json()["items"]
    assert [e["type"] for e in tail if e["type"] == "state.change"] == ["state.change"]


# --------------------------------------------------------------- skill sheets


def _character(c, name, stats):
    res = c.post(
        "/api/v1/characters", headers=h(c), json={"name": name, "stats": stats}
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_a_story_begins_with_the_numbers_on_its_character(bootstrapped_client):
    """A check is only as honest as the sheet behind it, and the sheet has to
    exist before the first roll: importing a hero with persuasion 6 should not
    mean rolling untrained forever."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    cid = _character(
        c,
        "Ilva",
        {"attributes": {"grace": 3}, "skills": {"persuasion": 6}, "notes": "loud"},
    )
    sid = c.post(
        "/api/v1/stories",
        headers=h(c),
        json={"title": "Ilva ashore", "premise": "P", "character_id": cid},
    ).json()["story"]["id"]

    state = c.get(f"/api/v1/stories/{sid}/state", headers=h(c)).json()["state"]
    assert state["stats"] == {"grace": 3, "persuasion": 6}

    res = c.post(
        f"/api/v1/stories/{sid}/checks", headers=h(c), json={"dc": 12, "skill": "Persuasion"}
    ).json()
    assert res["status"] == "committed"
    assert res["result"]["source"] == "sheet"
    assert res["result"]["stat"] == "persuasion"
    assert res["result"]["skill_value"] == 6 and res["result"]["bonus"] == 6


def test_two_saves_of_one_character_drift_apart(bootstrapped_client):
    """The library character is a template. Learning in one save must not
    rewrite the other, or the character sheet, or the next campaign starts
    with numbers nobody earned."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    cid = _character(c, "Ilva", {"skills": {"persuasion": 6}})
    made = []
    for title in ("Ilva in the harbour", "Ilva in the hills"):
        made.append(
            c.post(
                "/api/v1/stories",
                headers=h(c),
                json={"title": title, "premise": "P", "character_id": cid},
            ).json()["story"]["id"]
        )
    first, second = made

    c.post(
        f"/api/v1/stories/{first}/state/changes",
        headers=h(c),
        json={"changes": [{"op": "stat.delta", "name": "persuasion", "delta": 4}]},
    )

    def stats_of(story_id):
        return c.get(f"/api/v1/stories/{story_id}/state", headers=h(c)).json()["state"]["stats"]

    assert stats_of(first)["persuasion"] == 10
    assert stats_of(second)["persuasion"] == 6
    assert c.get(f"/api/v1/characters/{cid}", headers=h(c)).json()["stats"] == {
        "skills": {"persuasion": 6}
    }


def test_an_inflated_bonus_is_capped_and_stays_visible(bootstrapped_client):
    """The point is not that +40 is refused — it is that the roll still happens
    with a number that cannot decide anything, and the audit row keeps the
    number someone asked for so the attempt is legible afterwards."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    sid = new_story(c, h(c))

    res = c.post(
        f"/api/v1/stories/{sid}/checks",
        headers=h(c),
        json={"dc": 40, "skill": "stealth", "bonus": 40},
    ).json()
    assert res["status"] == "committed"
    assert res["result"]["bonus"] == sheets.CIRCUMSTANCE_BOUND
    assert res["result"]["bonus_requested"] == 40
    assert res["result"]["success"] is False

    row = c.get(f"/api/v1/stories/{sid}/state/changes", headers=h(c)).json()["changes"][0]
    assert row["op"] == "check.roll"
    assert "40" in json.dumps(row["result"])
