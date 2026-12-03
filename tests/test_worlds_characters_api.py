"""Worlds / characters / lore API: CRUD, cross-player isolation, story links.

M2a turned worlds, lore and characters into reusable libraries. Their access
rule is the story rule (owners manage their own, admins see all) and stories
may only link entries the caller can already see — a slip here would drop
another player's private setting or cast straight into someone's prompt, so
every refusal below is asserted by status *and* error code, never by "not 200".
"""

from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient

WORLD = {
    "name": "Ashfall Reach",
    "description": "A drowned coast ruled by tide-priests.",
    "rules": "No resurrection. Salt is currency.",
    "tech_level": "late bronze age",
    "magic_level": "rare and costly",
    "tags": ["dark", "nautical"],
}

CHARACTER = {
    "name": "Mira Voss",
    "summary": "Disgraced tide-priest turned smuggler.",
    "personality": "Cynical, loyal to crews she never joined.",
    "appearance": "Salt-bleached braid, one glass eye.",
    "greeting": "You're either late or doomed.",
    "example_dialogs": "— Salt for a story?\n— Two stories.",
    "stats": {"grit": 4, "charm": 2},
    "tags": ["npc", "lead"],
}


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def ph(p):
    return {"Authorization": f"Bearer {p.token}"}


def code(res):
    return res.json()["error"]["code"]


@contextmanager
def as_player(admin, username, password="passw0rld2"):
    """Create a player through the admin API, then hand back a client carrying
    that player's own bearer token (its own cookie jar, so identities can't
    bleed into each other inside one test)."""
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


def seed_narrative_mock(c):
    """Route the narrative task at a mock provider so story creation works."""
    prov = c.post(
        "/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "libmock"}
    ).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={"provider_id": prov["id"], "model_id": "library-mock"},
    ).json()
    r = c.put(
        "/api/v1/ai/tasks/narrative",
        headers=h(c),
        json={"task": "narrative", "profile_id": prof["id"]},
    )
    assert r.status_code == 200, r.text


# ---------- worlds: CRUD ----------


def test_world_crud_roundtrip(bootstrapped_client):
    c = bootstrapped_client
    res = c.post("/api/v1/worlds", headers=h(c), json=WORLD)
    assert res.status_code == 201, res.text
    world = res.json()
    assert world["id"] > 0
    for key, value in WORLD.items():
        assert world[key] == value, key
    assert world["lore"] == []
    assert world["created_at"] and world["updated_at"]

    listed = c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]
    assert [w["id"] for w in listed] == [world["id"]]
    # the list stays cheap: a count, not the lore bodies
    assert listed[0]["lore_count"] == 0
    assert listed[0]["lore"] == []

    fetched = c.get(f"/api/v1/worlds/{world['id']}", headers=h(c))
    assert fetched.status_code == 200
    assert fetched.json()["name"] == WORLD["name"]

    updated = c.put(
        f"/api/v1/worlds/{world['id']}",
        headers=h(c),
        json={**WORLD, "name": "Ashfall Deep", "magic_level": None},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["name"] == "Ashfall Deep"
    assert updated.json()["magic_level"] is None

    assert c.delete(f"/api/v1/worlds/{world['id']}", headers=h(c)).json() == {"ok": True}
    gone = c.get(f"/api/v1/worlds/{world['id']}", headers=h(c))
    assert gone.status_code == 404
    assert code(gone) == "world_not_found"
    assert c.get("/api/v1/worlds", headers=h(c)).json()["worlds"] == []


def test_put_world_is_a_full_replace(bootstrapped_client):
    """PUT takes the whole WorldIn: omitted optional fields go back to null.

    Deliberately pinned so a future PATCH-style client can't quietly blank a
    player's GM rules by sending only the field they edited.
    """
    c = bootstrapped_client
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]
    res = c.put(f"/api/v1/worlds/{wid}", headers=h(c), json={"name": "Bare"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["name"] == "Bare"
    assert body["rules"] is None
    assert body["description"] is None
    assert body["tech_level"] is None
    assert body["tags"] == []


def test_world_payload_validation(bootstrapped_client):
    c = bootstrapped_client
    for broken in (
        {**WORLD, "name": ""},
        {**WORLD, "name": "x" * 201},
        {**WORLD, "description": "x" * 20001},
        {**WORLD, "tags": ["t"] * 21},
    ):
        res = c.post("/api/v1/worlds", headers=h(c), json=broken)
        assert res.status_code == 422, broken
        assert code(res) == "validation_error"
    assert c.get("/api/v1/worlds", headers=h(c)).json()["worlds"] == []


def test_library_requires_authentication(bootstrapped_client):
    # The bootstrapped client holds an admin session cookie, so anonymity
    # needs a fresh cookie jar.
    with TestClient(bootstrapped_client.app) as anon:
        for path in ("/api/v1/worlds", "/api/v1/characters"):
            res = anon.get(path)
            assert res.status_code == 401, path
            assert code(res) == "auth_required"


# ---------- lore entries ----------


def test_lore_entry_crud(bootstrapped_client):
    c = bootstrapped_client
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]

    first = c.post(
        f"/api/v1/worlds/{wid}/lore",
        headers=h(c),
        json={"title": "Tide Codex", "content": "Nine laws.", "tags": ["law"], "pinned": True},
    )
    assert first.status_code == 201, first.text
    pinned = first.json()
    assert pinned["pinned"] is True

    second = c.post(
        f"/api/v1/worlds/{wid}/lore",
        headers=h(c),
        json={"title": "Harbour Rates", "content": "Two shells a night."},
    ).json()
    assert second["pinned"] is False
    assert second["tags"] == []

    world = c.get(f"/api/v1/worlds/{wid}", headers=h(c)).json()
    assert [e["id"] for e in world["lore"]] == [pinned["id"], second["id"]]

    upd = c.put(
        f"/api/v1/worlds/{wid}/lore/{second['id']}",
        headers=h(c),
        json={"title": "Harbour Rates", "content": "Three shells.", "pinned": True},
    )
    assert upd.status_code == 200, upd.text
    assert upd.json()["content"] == "Three shells."
    assert upd.json()["pinned"] is True

    # An entry is only addressable through the world that owns it.
    other = c.post("/api/v1/worlds", headers=h(c), json={**WORLD, "name": "Other"}).json()["id"]
    alien_put = c.put(
        f"/api/v1/worlds/{other}/lore/{pinned['id']}", headers=h(c), json={"title": "nope"}
    )
    assert alien_put.status_code == 404
    assert code(alien_put) == "lore_not_found"
    assert (
        c.delete(f"/api/v1/worlds/{other}/lore/{pinned['id']}", headers=h(c)).status_code == 404
    )
    # ...and the real entry is untouched by those refusals.
    assert c.get(f"/api/v1/worlds/{wid}", headers=h(c)).json()["lore"][0]["title"] == "Tide Codex"

    assert (
        c.delete(f"/api/v1/worlds/{wid}/lore/{second['id']}", headers=h(c)).json() == {"ok": True}
    )
    remaining = c.get(f"/api/v1/worlds/{wid}", headers=h(c)).json()["lore"]
    assert [e["id"] for e in remaining] == [pinned["id"]]
    listed = c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]
    assert next(w for w in listed if w["id"] == wid)["lore_count"] == 1


def test_lore_payload_validation(bootstrapped_client):
    c = bootstrapped_client
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]
    assert (
        code(c.post(f"/api/v1/worlds/{wid}/lore", headers=h(c), json={"title": ""}))
        == "validation_error"
    )
    assert (
        c.post(f"/api/v1/worlds/{wid}/lore", headers=h(c), json={"title": "t", "content": "x" * 20001}).status_code
        == 422
    )
    assert c.get(f"/api/v1/worlds/{wid}", headers=h(c)).json()["lore"] == []


def test_world_delete_cascades_lore(bootstrapped_client):
    from sqlalchemy import select

    from app.db.models import LoreEntry

    c = bootstrapped_client
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]
    c.post(f"/api/v1/worlds/{wid}/lore", headers=h(c), json={"title": "A", "content": "a"})
    c.post(f"/api/v1/worlds/{wid}/lore", headers=h(c), json={"title": "B", "content": "b"})
    with c.app.state.session_factory() as s:
        assert len(s.scalars(select(LoreEntry)).all()) == 2

    assert c.delete(f"/api/v1/worlds/{wid}", headers=h(c)).status_code == 200
    with c.app.state.session_factory() as s:
        assert s.scalars(select(LoreEntry)).all() == []


# ---------- worlds: cross-player isolation ----------


def test_world_isolation_between_players(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "worldowner") as owner, as_player(c, "worldthief") as thief:
        wid = owner.post("/api/v1/worlds", headers=ph(owner), json=WORLD).json()["id"]

        assert [w["id"] for w in owner.get("/api/v1/worlds", headers=ph(owner)).json()["worlds"]] == [wid]
        # not even listed for someone else
        assert thief.get("/api/v1/worlds", headers=ph(thief)).json()["worlds"] == []

        refusals = (
            thief.get(f"/api/v1/worlds/{wid}", headers=ph(thief)),
            thief.put(f"/api/v1/worlds/{wid}", headers=ph(thief), json=WORLD),
            thief.delete(f"/api/v1/worlds/{wid}", headers=ph(thief)),
            thief.post(f"/api/v1/worlds/{wid}/lore", headers=ph(thief), json={"title": "sneak"}),
        )
        for res in refusals:
            assert res.status_code == 403, res.text
            assert code(res) == "not_your_world", res.text

        # nothing changed behind the refusals
        after = owner.get(f"/api/v1/worlds/{wid}", headers=ph(owner))
        assert after.status_code == 200
        assert after.json()["name"] == WORLD["name"]
        assert after.json()["lore"] == []


def test_admin_reaches_any_world(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "worldsmith") as p:
        wid = p.post("/api/v1/worlds", headers=ph(p), json=WORLD).json()["id"]

        assert wid in [w["id"] for w in c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]]
        renamed = c.put(
            f"/api/v1/worlds/{wid}", headers=h(c), json={**WORLD, "name": "Renamed by admin"}
        )
        assert renamed.status_code == 200, renamed.text
        assert c.delete(f"/api/v1/worlds/{wid}", headers=h(c)).status_code == 200
        assert p.get("/api/v1/worlds", headers=ph(p)).json()["worlds"] == []


# ---------- characters: CRUD ----------


def test_character_crud_roundtrip(bootstrapped_client):
    c = bootstrapped_client
    res = c.post("/api/v1/characters", headers=h(c), json=CHARACTER)
    assert res.status_code == 201, res.text
    character = res.json()
    assert character["id"] > 0
    for key, value in CHARACTER.items():
        assert character[key] == value, key
    assert character["source"] == "manual"
    assert character["portrait_ref"] is None

    listed = c.get("/api/v1/characters", headers=h(c)).json()["characters"]
    assert [ch["id"] for ch in listed] == [character["id"]]

    fetched = c.get(f"/api/v1/characters/{character['id']}", headers=h(c))
    assert fetched.status_code == 200
    assert fetched.json()["stats"] == CHARACTER["stats"]

    updated = c.put(
        f"/api/v1/characters/{character['id']}",
        headers=h(c),
        json={**CHARACTER, "name": "Mira Voss-II", "stats": {"grit": 9}},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["name"] == "Mira Voss-II"
    assert updated.json()["stats"] == {"grit": 9}

    assert c.delete(f"/api/v1/characters/{character['id']}", headers=h(c)).json() == {"ok": True}
    gone = c.get(f"/api/v1/characters/{character['id']}", headers=h(c))
    assert gone.status_code == 404
    assert code(gone) == "character_not_found"
    assert c.get("/api/v1/characters", headers=h(c)).json()["characters"] == []


def test_put_character_is_a_full_replace(bootstrapped_client):
    c = bootstrapped_client
    cid = c.post("/api/v1/characters", headers=h(c), json=CHARACTER).json()["id"]
    res = c.put(f"/api/v1/characters/{cid}", headers=h(c), json={"name": "Bare"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["personality"] is None
    assert body["greeting"] is None
    assert body["stats"] == {}
    assert body["tags"] == []


def test_character_payload_validation(bootstrapped_client):
    c = bootstrapped_client
    for broken in (
        {**CHARACTER, "name": ""},
        {**CHARACTER, "name": "x" * 121},
        {**CHARACTER, "greeting": "x" * 4001},
        {**CHARACTER, "tags": ["t"] * 21},
    ):
        res = c.post("/api/v1/characters", headers=h(c), json=broken)
        assert res.status_code == 422, broken
        assert code(res) == "validation_error"
    assert c.get("/api/v1/characters", headers=h(c)).json()["characters"] == []


def test_character_isolation_between_players(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "castowner") as owner, as_player(c, "castthief") as thief:
        cid = owner.post("/api/v1/characters", headers=ph(owner), json=CHARACTER).json()["id"]

        assert thief.get("/api/v1/characters", headers=ph(thief)).json()["characters"] == []
        for res in (
            thief.get(f"/api/v1/characters/{cid}", headers=ph(thief)),
            thief.put(f"/api/v1/characters/{cid}", headers=ph(thief), json=CHARACTER),
            thief.delete(f"/api/v1/characters/{cid}", headers=ph(thief)),
        ):
            assert res.status_code == 403, res.text
            assert code(res) == "not_your_character", res.text

        assert owner.get(f"/api/v1/characters/{cid}", headers=ph(owner)).status_code == 200

        # admin override works here too
        assert cid in [ch["id"] for ch in c.get("/api/v1/characters", headers=h(c)).json()["characters"]]
        assert c.delete(f"/api/v1/characters/{cid}", headers=h(c)).status_code == 200


# ---------- story link validation ----------


def test_story_rejects_unknown_links(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)

    bad_world = c.post(
        "/api/v1/stories", headers=h(c), json={"title": "Ghost world", "world_id": 9999}
    )
    assert bad_world.status_code == 404
    assert code(bad_world) == "world_not_found"

    bad_char = c.post(
        "/api/v1/stories", headers=h(c), json={"title": "Ghost cast", "character_id": 9999}
    )
    assert bad_char.status_code == 404
    assert code(bad_char) == "character_not_found"

    # rejected before any generation, so nothing was persisted
    assert c.get("/api/v1/stories", headers=h(c)).json()["total"] == 0


def test_story_cannot_link_another_players_library(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    with as_player(c, "libowner") as owner, as_player(c, "libthief") as thief:
        wid = owner.post("/api/v1/worlds", headers=ph(owner), json=WORLD).json()["id"]
        cid = owner.post("/api/v1/characters", headers=ph(owner), json=CHARACTER).json()["id"]

        stolen_world = thief.post(
            "/api/v1/stories", headers=ph(thief), json={"title": "Borrowed", "world_id": wid}
        )
        assert stolen_world.status_code == 403
        assert code(stolen_world) == "not_your_world"

        stolen_char = thief.post(
            "/api/v1/stories", headers=ph(thief), json={"title": "Borrowed", "character_id": cid}
        )
        assert stolen_char.status_code == 403
        assert code(stolen_char) == "not_your_character"

        assert thief.get("/api/v1/stories", headers=ph(thief)).json()["total"] == 0

        # the same links work for the player who owns them
        ok = owner.post(
            "/api/v1/stories",
            headers=ph(owner),
            json={"title": "Mine", "world_id": wid, "character_id": cid},
        )
        assert ok.status_code == 201, ok.text
        story = ok.json()["story"]
        assert story["world_id"] == wid
        assert story["character_id"] == cid
        assert ok.json()["opening"]["seq"] == 0


def test_admin_may_link_foreign_entries(bootstrapped_client):
    """Admin visibility is global by design, so linking is allowed too."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    with as_player(c, "reachmaker") as p:
        wid = p.post("/api/v1/worlds", headers=ph(p), json=WORLD).json()["id"]
        cid = p.post("/api/v1/characters", headers=ph(p), json=CHARACTER).json()["id"]
        res = c.post(
            "/api/v1/stories",
            headers=h(c),
            json={"title": "Admin over the Reach", "world_id": wid, "character_id": cid},
        )
        assert res.status_code == 201, res.text
        assert res.json()["story"]["world_id"] == wid
        assert res.json()["story"]["character_id"] == cid


def test_library_delete_keeps_story_and_clears_links(bootstrapped_client):
    c = bootstrapped_client
    seed_narrative_mock(c)
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]
    cid = c.post("/api/v1/characters", headers=h(c), json=CHARACTER).json()["id"]
    sid = c.post(
        "/api/v1/stories",
        headers=h(c),
        json={"title": "Tethered", "world_id": wid, "character_id": cid},
    ).json()["story"]["id"]

    assert c.delete(f"/api/v1/worlds/{wid}", headers=h(c)).status_code == 200
    assert c.delete(f"/api/v1/characters/{cid}", headers=h(c)).status_code == 200

    body = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()
    # losing a library entry must neither eat the story nor leave a dangling id
    assert body["story"]["id"] == sid
    assert body["story"]["world_id"] is None
    assert body["story"]["character_id"] is None
    assert [t["seq"] for t in body["turns"]] == [0]


def test_linked_world_and_character_reach_the_prompt(bootstrapped_client):
    """The link is only worth having if the turn actually carries it."""
    c = bootstrapped_client
    seed_narrative_mock(c)
    wid = c.post("/api/v1/worlds", headers=h(c), json=WORLD).json()["id"]
    cid = c.post("/api/v1/characters", headers=h(c), json=CHARACTER).json()["id"]

    seen: list[str] = []

    class RecordingGateway:
        async def generate_stream(self, task, messages, story_id=None, user_id=None, json_contract=False):
            seen.append(messages[0].content)

            class Meta:
                model = "recorded-1"
                dropped_params: list[str] = []

            yield ("resolved", Meta())
            yield ("delta", '{"narrative": "The tide is out.", "choices": ["Wade out"]}')

    original = c.app.state.gateway
    c.app.state.gateway = RecordingGateway()
    try:
        res = c.post(
            "/api/v1/stories",
            headers=h(c),
            json={"title": "Low Tide", "world_id": wid, "character_id": cid},
        )
    finally:
        c.app.state.gateway = original

    assert res.status_code == 201, res.text
    assert len(seen) == 1
    prompt = seen[0]
    assert "Setting: Ashfall Reach" in prompt
    assert "Hard world rules: No resurrection. Salt is currency." in prompt
    assert "Known lore:" not in prompt  # the world has no entries yet
    assert "Mira Voss" in prompt
    assert "Summary: Disgraced tide-priest turned smuggler." in prompt
