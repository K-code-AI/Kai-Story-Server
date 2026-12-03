"""Memory v1 through the API: store, correct, recall, and never break a turn.

The point of these tests is the promise, not the parts. A player can see what
the story remembers and fix it; a fact stated twice does not become two
memories; retrieval is bounded so the prompt stays bounded; and every failure
in the memory layer — no embedder, a model that answers garbage, a job that
throws — leaves the story still playable.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.story import memory as rules


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def ph(p):
    return {"Authorization": f"Bearer {p.token}"}


def code(res):
    return res.json().get("error", {}).get("code")


@contextmanager
def as_player(admin, username, password="passw0rld2"):
    res = admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": username, "password": password, "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password, "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


def seed_mock(c, tasks=("narrative", "embeddings", "extraction", "summarize")):
    prov = c.post(
        "/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "memmock"}
    ).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={"provider_id": prov["id"], "model_id": "storyteller-mock"},
    ).json()
    for task in tasks:
        r = c.put(
            f"/api/v1/ai/tasks/{task}",
            headers=h(c),
            json={"task": task, "profile_id": prof["id"]},
        )
        assert r.status_code == 200, r.text
    return prof


def new_story(c, headers, title="Salt and Cinder"):
    res = c.post("/api/v1/stories", headers=headers, json={"title": title, "premise": "P"})
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


def add(c, sid, text, headers=None, **kw):
    body = {"text": text, **kw}
    return c.post(f"/api/v1/stories/{sid}/memories", headers=headers or h(c), json=body)


class FakeGateway:
    """Wraps the real gateway so a test can script one task and watch the rest.

    Delegation matters: the narrative path stays the honest mock backend, so a
    turn here is a real turn with real persistence, and only the piece under
    test is fake.
    """

    def __init__(self, inner, extraction_reply=None, fail=()):
        self.inner = inner
        self.extraction_reply = extraction_reply
        self.fail = set(fail)
        self.calls: list[tuple[str, str]] = []
        self.system_prompt = ""

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def generate(self, task, messages, **kw):
        self.calls.append((task, getattr(messages[-1], "content", "")))
        if task in self.fail:
            raise RuntimeError(f"{task} exploded")
        if task == "extraction" and self.extraction_reply is not None:
            return SimpleNamespace(text=self.extraction_reply, dropped_params=[])
        return await self.inner.generate(task, messages, **kw)

    async def generate_stream(self, task, messages, **kw):
        # The turn itself streams; recording the system prompt here is how we
        # see what the model was actually told, not what we hope it was.
        if task == "narrative" and messages:
            self.system_prompt = getattr(messages[0], "content", "")
        async for item in self.inner.generate_stream(task, messages, **kw):
            yield item


def events(c, after=0):
    return c.get(f"/api/v1/events?after_seq={after}", headers=h(c)).json()["items"]


def wait_for_event(c, type_, after=0, timeout=3.0):
    """Background jobs run on the app loop; poll rather than assume a sleep."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        hit = [e for e in events(c, after) if e["type"] == type_]
        if hit:
            return hit
        time.sleep(0.05)
    return []


# ------------------------------------------------------------------ the store


def test_a_player_memory_is_stored_listed_and_embedded(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))

    res = add(c, sid, "Mira owes the harbourmaster a ledger.", kind="fact", importance=8)
    assert res.status_code == 201, res.text
    mem = res.json()["memory"]
    assert mem["source"] == "player" and mem["importance"] == 8
    assert mem["embedded"] is True and mem["embedding_dim"] == 16

    listed = c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()
    assert listed["total"] == 1
    assert [m["text"] for m in listed["memories"]] == ["Mira owes the harbourmaster a ledger."]
    assert listed["index"]["extension"] == "ready"


def test_a_memory_needs_real_text(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))

    res = add(c, sid, "hmm")
    assert res.status_code == 422, res.text
    assert code(res) == "invalid_memory"
    assert c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["total"] == 0


def test_the_same_fact_twice_is_one_memory(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))

    assert add(c, sid, "The tide gate is sealed until dawn.").status_code == 201
    again = add(c, sid, "   the tide gate is SEALED  until dawn.  ")
    assert again.status_code == 200, again.text
    assert again.json()["status"] in {"unchanged", "updated"}
    assert c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["total"] == 1


def test_edit_replaces_the_text_and_recall_follows(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    mid = add(c, sid, "The key hangs under the third stone.").json()["memory"]["id"]

    res = c.patch(
        f"/api/v1/stories/{sid}/memories/{mid}",
        headers=h(c),
        json={"text": "The key is in the well bucket.", "importance": 9},
    )
    assert res.status_code == 200, res.text
    assert res.json()["memory"]["text"] == "The key is in the well bucket."

    block = c.get(
        f"/api/v1/stories/{sid}/memory/context", headers=h(c), params={"q": "where is the key"}
    ).json()["block"]
    assert "well bucket" in block and "third stone" not in block


def test_a_memory_can_be_pinned_and_unpinned(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    mid = add(c, sid, "Your name is Vess, and you do not forgive.").json()["memory"]["id"]

    pinned = c.patch(
        f"/api/v1/stories/{sid}/memories/{mid}", headers=h(c), json={"pinned": True}
    ).json()["memory"]
    assert pinned["pinned"] is True
    assert c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["memories"][0]["pinned"]

    assert c.patch(
        f"/api/v1/stories/{sid}/memories/{mid}", headers=h(c), json={"pinned": False}
    ).json()["memory"]["pinned"] is False


def test_delete_is_final_and_a_second_delete_is_404(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    mid = add(c, sid, "The ferryman knows your face.").json()["memory"]["id"]

    assert c.delete(f"/api/v1/stories/{sid}/memories/{mid}", headers=h(c)).status_code == 200
    assert c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["total"] == 0
    gone = c.delete(f"/api/v1/stories/{sid}/memories/{mid}", headers=h(c))
    assert gone.status_code == 404 and code(gone) == "memory_not_found"


# ------------------------------------------------------------------- retrieval


def test_pinned_memory_shows_up_whatever_was_asked(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    add(c, sid, "Your sister waits in the northern lighthouse.", pinned=True)
    add(c, sid, "The market sells salted fish and cheap rope.")

    out = c.get(
        f"/api/v1/stories/{sid}/memory/context", headers=h(c), params={"q": "rope"}
    ).json()
    lines = [ln for ln in out["block"].splitlines() if ln.startswith("- ")]
    assert out["block"].startswith(rules.HEADER)
    assert "lighthouse" in lines[0], out["block"]


def test_context_reports_what_it_used(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    for i in range(6):
        add(c, sid, f"Depot {i} holds crates of powdered glass by the quay.")

    out = c.get(
        f"/api/v1/stories/{sid}/memory/context",
        headers=h(c),
        params={"q": "powdered glass", "budget": 60},
    ).json()
    assert out["store"] == 6
    assert 0 < out["used"] < 6, out
    assert out["approx_tokens"] <= 60
    # the block we are told about is literally the block we are shown
    assert out["block"].count("\n- ") == out["used"]


def test_a_story_with_no_memories_offers_an_empty_block(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))

    out = c.get(
        f"/api/v1/stories/{sid}/memory/context", headers=h(c), params={"q": "anything"}
    ).json()
    assert out["block"] == "" and out["used"] == 0 and out["store"] == 0


def test_reindex_reports_the_store_and_the_index(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    add(c, sid, "The bridge toll doubled at midwinter.")
    add(c, sid, "Someone has been reading the harbourmaster's letters.")

    out = c.post(f"/api/v1/stories/{sid}/memory/reindex", headers=h(c)).json()
    assert out["total"] == 2 and out["embedded"] == 2
    assert out["index"]["built"] is True and out["index"]["dim"] == 16


# ------------------------------------------------------------------- ownership


def test_memories_are_scoped_to_their_story(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    a = new_story(c, h(c), "First")
    b = new_story(c, h(c), "Second")
    mid = add(c, a, "The lighthouse keeper saw the signal fire.").json()["memory"]["id"]

    assert c.get(f"/api/v1/stories/{b}/memories", headers=h(c)).json()["total"] == 0
    cross = c.patch(
        f"/api/v1/stories/{b}/memories/{mid}", headers=h(c), json={"pinned": True}
    )
    assert cross.status_code == 404 and code(cross) == "memory_not_found"
    assert c.get(f"/api/v1/stories/{a}/memories", headers=h(c)).json()["memories"][0]["pinned"] is False


def test_other_users_cannot_touch_anothers_memories(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    with as_player(c, "keeper") as owner, as_player(c, "loiterer") as thief:
        sid = new_story(owner, ph(owner))
        mid = add(owner, sid, "You buried the ledger beneath the fig tree.", headers=ph(owner))
        assert mid.status_code == 201, mid.text
        real_id = mid.json()["memory"]["id"]

        refusals = (
            thief.get(f"/api/v1/stories/{sid}/memories", headers=ph(thief)),
            thief.get(f"/api/v1/stories/{sid}/memory/context", headers=ph(thief)),
            thief.post(f"/api/v1/stories/{sid}/memories", headers=ph(thief), json={"text": "a planted memory here"}),
            thief.patch(
                f"/api/v1/stories/{sid}/memories/{real_id}", headers=ph(thief), json={"pinned": True}
            ),
            thief.delete(f"/api/v1/stories/{sid}/memories/{real_id}", headers=ph(thief)),
        )
        for res in refusals:
            assert res.status_code == 403, res.text
            assert code(res) == "not_your_story", res.text

        # nothing happened behind the refusal
        assert owner.get(f"/api/v1/stories/{sid}/memories", headers=ph(owner)).json()["total"] == 1


def test_anonymous_cannot_read_memories(app_obj):
    with TestClient(app_obj) as anon:
        res = anon.get("/api/v1/stories/1/memories")
        assert res.status_code == 401, res.text


# ----------------------------------------------------------- memory in the loop


def test_a_turn_shows_the_model_the_memories(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    add(c, sid, "Mira owes the harbourmaster a ledger.", importance=9)

    fake = FakeGateway(c.app.state.gateway)
    c.app.state.gateway = fake
    try:
        res = c.post(
            f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Ask about the ledger."}
        )
    finally:
        c.app.state.gateway = fake.inner
    assert res.status_code == 200, res.text

    assert rules.HEADER in fake.system_prompt
    assert "Mira owes the harbourmaster a ledger." in fake.system_prompt


def test_a_turn_without_memories_carries_no_memory_section(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))

    fake = FakeGateway(c.app.state.gateway)
    c.app.state.gateway = fake
    try:
        assert c.post(
            f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Look around."}
        ).status_code == 200
    finally:
        c.app.state.gateway = fake.inner

    assert rules.HEADER not in fake.system_prompt


def test_turn_complete_reports_the_memory_it_used(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    add(c, sid, "The tide gate is sealed until dawn.")
    after = len(events(c))

    assert c.post(
        f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Try the gate."}
    ).status_code == 200

    done = [e for e in events(c, after) if e["type"] == "turn.complete"]
    assert len(done) == 1
    memory = done[0]["payload"]["memory"]
    assert memory["store"] == 1 and memory["used"] == 1
    assert memory["approx_tokens"] > 0


def test_extraction_stores_what_the_model_reports(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Begin."})

    reply = json.dumps(
        {
            "memories": [
                {"kind": "event", "text": "Vess signed the harbourmaster's writ.", "importance": 8},
                {"kind": "goal", "text": "Vess wants the ledger before the audit.", "importance": 7},
                {"kind": "nonsense", "text": "The prose was vivid and immersive."},
                {"kind": "fact", "text": "hmm"},
            ]
        }
    )
    fake = FakeGateway(c.app.state.gateway, extraction_reply=reply)
    c.app.state.gateway = fake
    try:
        out = c.post(f"/api/v1/stories/{sid}/memory/extract", headers=h(c))
        assert out.status_code == 200, out.text
        # 3 land: the 9-char stub is refused, an unknown kind becomes a fact
        assert out.json()["extracted"] == 3
        again = c.post(f"/api/v1/stories/{sid}/memory/extract", headers=h(c)).json()
    finally:
        c.app.state.gateway = fake.inner

    assert again["extracted"] == 0, "a rerun must not collect the same facts again"
    stored = c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["memories"]
    assert {m["source"] for m in stored} == {"model"}
    assert {m["kind"] for m in stored} <= set(rules.MEMORY_KINDS)
    assert "event" in {m["kind"] for m in stored}


def test_extraction_that_speaks_prose_stores_nothing(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    c.post(f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": "Begin."})

    fake = FakeGateway(c.app.state.gateway, extraction_reply="Nothing worth recording happened.")
    c.app.state.gateway = fake
    try:
        out = c.post(f"/api/v1/stories/{sid}/memory/extract", headers=h(c)).json()
    finally:
        c.app.state.gateway = fake.inner

    assert out["extracted"] == 0
    assert c.get(f"/api/v1/stories/{sid}/memories", headers=h(c)).json()["total"] == 0


def test_a_broken_memory_job_does_not_break_the_turn(bootstrapped_client):
    c = bootstrapped_client
    seed_mock(c)
    sid = new_story(c, h(c))
    after = len(events(c))

    fake = FakeGateway(c.app.state.gateway, fail={"extraction", "summarize"})
    c.app.state.gateway = fake
    try:
        # extraction only runs every few turns; walk up to the one that trips it
        for i in range(3):
            res = c.post(
                f"/api/v1/stories/{sid}/turns", headers=h(c), json={"action": f"Step {i}."}
            )
    finally:
        c.app.state.gateway = fake.inner

    # the player already has their story; the failure has to stay in the log
    assert res.status_code == 200, res.text
    assert res.json()["turn"]["narrative"]
    errors = wait_for_event(c, "memory.error", after)
    assert errors, "a failed memory job must at least say so"
    assert errors[0]["payload"]["story_id"] == sid
