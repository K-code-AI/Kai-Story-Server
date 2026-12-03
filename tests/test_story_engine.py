"""Story Engine: parser, full play loop over HTTP, repair retry, WS stream."""

from __future__ import annotations

import asyncio
import json

import pytest

from app.story.parser import NarrativeStreamParser, ParsedTurn


# ---------- parser ----------


def feed_all(text: str, chunk: int = 7) -> tuple[str, ParsedTurn]:
    p = NarrativeStreamParser()
    streamed = ""
    for i in range(0, len(text), chunk):
        streamed += p.feed(text[i : i + chunk])
    return streamed, p.finish(text)


def test_parser_clean_contract():
    text = '{"narrative": "You open the door.", "choices": ["Look", "Listen"]}'
    streamed, parsed = feed_all(text)
    assert parsed.valid_json
    assert parsed.narrative == "You open the door."
    assert parsed.choices == ["Look", "Listen"]
    # streamed narrative must equal the narrative (minus nothing)
    assert streamed == "You open the door."


def test_parser_escapes():
    text = '{"narrative": "She said \\"hi\\" and left\\nquietly \\u2014 gone", "choices": []}'
    streamed, parsed = feed_all(text)
    assert parsed.narrative == 'She said "hi" and left\nquietly — gone'
    assert streamed == parsed.narrative


def test_parser_markdown_wrapped_and_trailing():
    text = '```json\n{"narrative": "Rain falls.", "choices": ["Umbrella"]}\n```'
    _, parsed = feed_all(text)
    assert parsed.narrative == "Rain falls."
    assert parsed.choices == ["Umbrella"]


def test_parser_salvages_broken_json():
    text = '{"narrative": "Half a story...", "choices": ["A", "B"], '  # truncated
    _, parsed = feed_all(text)
    assert not parsed.valid_json
    assert parsed.narrative == "Half a story..."
    assert parsed.choices == ["A", "B"]


def test_parser_non_json_is_prose():
    text = "Just prose, no JSON anywhere."
    _, parsed = feed_all(text)
    assert parsed.narrative == text
    assert parsed.choices == []


def test_parser_accepts_key_drift():
    # Measured: abliterated Qwen3.6 sometimes emits "narr"/"narration".
    for key in ("narr", "narration"):
        text = f'{{"{key}": "You dive.", "choices": ["Surface"]}}'
        _, parsed = feed_all(text)
        assert parsed.valid_json, key
        assert parsed.narrative == "You dive."
        assert parsed.choices == ["Surface"]


def test_context_echo_is_canonical_json():
    from app.db.models import Story, StoryTurn
    from app.story.engine import assemble_messages

    story = Story(id=1, owner_id=1, title="T", premise="P")
    slipped = StoryTurn(
        seq=1, user_input="act", raw="Plain prose reply.",
        narrative="Plain prose reply.", choices=[],
    )
    failed = StoryTurn(seq=2, user_input="act2", raw="__error__:boom")
    msgs = assemble_messages(story, [slipped, failed], current_action="go")
    roles = [m.role for m in msgs]
    # the failed turn vanishes entirely; the slipped one is replayed as JSON
    assert roles == ["system", "user", "assistant", "user"]
    import json as _json

    echoed = _json.loads(msgs[2].content)
    assert echoed == {"narrative": "Plain prose reply.", "choices": []}
    assert msgs[3].content == "go"


# ---------- repair retry (engine-level, fake gateway) ----------


class FakeGateway:
    """First call returns garbage, second returns valid JSON."""

    def __init__(self) -> None:
        self.calls = 0
        self.json_flags: list[bool] = []

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        self.calls += 1
        self.json_flags.append(json_contract)
        class Meta:
            model = "fake-1"
            dropped_params: list[str] = []

        if self.calls == 1:
            text = "Sorry, I can't format that."
        else:
            text = '{"narrative": "Repaired tale.", "choices": ["Go on"]}'
        yield ("resolved", Meta())
        for i in range(0, len(text), 5):
            yield ("delta", text[i : i + 5])


def test_repair_retry_used():
    from app.story.engine import _generate

    gw = FakeGateway()
    seen: list[str] = []

    async def on_delta(t: str) -> None:
        seen.append(t)

    async def run():
        return await _generate(gw, 1, 1, [], on_delta)

    raw, narrative, choices, model, dropped, proposals = asyncio.run(run())
    assert gw.calls == 2
    assert gw.json_flags == [True, True]  # contract asked on every attempt
    assert narrative == "Repaired tale."
    assert choices == ["Go on"]
    assert model == "fake-1"
    assert proposals == []  # no changes key, so nothing reaches the rules engine
    # first (garbage) call streamed nothing visible (no JSON narrative key)
    assert seen == []


# ---------- full loop over HTTP (mock backend) ----------


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def seed_narrative_mock(c):
    """Point the narrative task at a mock provider via the admin API."""
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "storymock"}).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={"provider_id": prov["id"], "model_id": "storyteller-mock"},
    ).json()
    r = c.put("/api/v1/ai/tasks/narrative", headers=h(c), json={"task": "narrative", "profile_id": prof["id"]})
    assert r.status_code == 200
    return prof


def test_create_story_returns_opening(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    res = c.post(
        "/api/v1/stories",
        headers=h(c),
        json={"title": "Gate of Ash", "premise": "A dying volcano cult.", "character_name": "Vex"},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["story"]["title"] == "Gate of Ash"
    opening = body["opening"]
    assert opening["seq"] == 0
    assert "begin the story" in opening["user_input"]
    assert opening["narrative"]  # mock echoes the opening action
    assert len(opening["choices"]) == 3
    assert opening["model"] == "storyteller-mock"


def test_play_turns_and_transcript(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    story_id = c.post("/api/v1/stories", headers=h(c), json={"title": "T", "premise": "P"}).json()["story"]["id"]

    r = c.post(f"/api/v1/stories/{story_id}/turns", headers=h(c), json={"action": "Light the beacon."})
    assert r.status_code == 200
    t1 = r.json()["turn"]
    assert t1["seq"] == 1
    assert "Light the beacon." in t1["narrative"]

    full = c.get(f"/api/v1/stories/{story_id}", headers=h(c)).json()
    assert [t["seq"] for t in full["turns"]] == [0, 1]

    listing = c.get("/api/v1/stories", headers=h(c)).json()
    assert listing["total"] == 1
    assert listing["items"][0]["last_line"]


def test_events_persisted_deltas_not(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    story_id = c.post("/api/v1/stories", headers=h(c), json={"title": "Ev"}).json()["story"]["id"]
    events = c.get("/api/v1/events?after_seq=0", headers=h(c)).json()["items"]
    types = [e["type"] for e in events]
    assert types.count("turn.started") == 1
    assert types.count("turn.complete") == 1
    assert "turn.delta" not in types  # deltas are live-only


def test_story_permissions(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    c.post(
        "/api/v1/users",
        headers=h(c),
        json={"username": "player2", "password": "passw0rld2", "role": "player"},
    )
    from fastapi.testclient import TestClient

    with TestClient(c.app) as p2:
        p2.post("/api/v1/auth/login", json={"username": "player2", "password": "passw0rld2"})
        own = p2.post("/api/v1/stories", json={"title": "Private"}).json()["story"]
        assert p2.get(f"/api/v1/stories/{own['id']}").status_code == 200
        # admin's story is invisible to player2
        admin_story = c.post("/api/v1/stories", headers=h(c), json={"title": "AdminTale"}).json()["story"]
        assert p2.get(f"/api/v1/stories/{admin_story['id']}").status_code == 403
        assert p2.post(f"/api/v1/stories/{admin_story['id']}/turns", json={"action": "x"}).status_code == 403
        mine = p2.get("/api/v1/stories").json()
        assert [s["title"] for s in mine["items"]] == ["Private"]


def test_ws_receives_deltas_and_complete(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    with c.websocket_connect(f"/ws?token={c.admin_token}") as ws:
        # Order is replay → ready → live: drain until ready.
        for _ in range(50):
            msg = ws.receive_json()
            if msg["type"] == "ready":
                break
        story = c.post("/api/v1/stories", headers=h(c), json={"title": "WS tale"}).json()["story"]
        got_deltas = 0
        got_complete = False
        for _ in range(60):
            msg = ws.receive_json()
            if msg["type"] == "turn.delta" and msg["payload"]["story_id"] == story["id"]:
                assert msg["seq"] is None
                got_deltas += 1
            elif msg["type"] == "turn.complete" and msg["payload"]["story_id"] == story["id"]:
                got_complete = True
                break
        assert got_deltas > 0
        assert got_complete


def test_generation_failure_surfaces(bootstrapped_client):
    c = bootstrapped_client
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "failprov"}).json()
    # profile with no caps → mock supports everything; force failure via model flag not
    # plumbed through DB, so instead: disable the provider after assignment.
    prof = c.post(
        "/api/v1/ai/profiles", headers=h(c), json={"provider_id": prov["id"], "model_id": "m"}
    ).json()
    c.put("/api/v1/ai/tasks/narrative", headers=h(c), json={"task": "narrative", "profile_id": prof["id"]})
    story_id = c.post("/api/v1/stories", headers=h(c), json={"title": "Doomed"}).json()["story"]["id"]
    # delete provider → resolution fails at turn time
    c.delete(f"/api/v1/ai/providers/{prov['id']}", headers=h(c))
    r = c.post(f"/api/v1/stories/{story_id}/turns", headers=h(c), json={"action": "try"})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "generation_failed"
