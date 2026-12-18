"""Chapters and scenes over HTTP: what a client can actually rely on.

The play screen and the library are the reason this exists — "continue Chapter
2" on a shelf tile, a background slot per scene — so these tests read the API
the way a client does: create a story, play into it, move the scene, and check
that the numbers on the shelf still describe the story on the server.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

from fastapi.testclient import TestClient


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def code(res):
    return res.json().get("error", {}).get("code")


class ScriptedGateway:
    """One canned reply per call, so a test decides what the model said."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        self.calls += 1
        text = self.replies[min(self.calls - 1, len(self.replies) - 1)]

        class Meta:
            model = "scripted-1"
            dropped_params: list[str] = []

        yield ("resolved", Meta())
        yield ("delta", text)


def reply(narrative="The tide is out.", choices=("Wade out",)):
    return json.dumps(
        {"narrative": narrative, "choices": list(choices), "changes": []}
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


def new_story(c, title="Salt and Cinder", **extra):
    res = c.post(
        "/api/v1/stories", headers=h(c), json={"title": title, "premise": "P", **extra}
    )
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


def play(c, story_id, action="Look around"):
    res = c.post(f"/api/v1/stories/{story_id}/turns", headers=h(c), json={"action": action})
    assert res.status_code == 200, res.text
    return res.json()


def outline(c, story_id):
    res = c.get(f"/api/v1/stories/{story_id}/outline", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def events_of(c, type_):
    items = c.get("/api/v1/events?after_seq=0", headers=h(c)).json()["items"]
    return [e for e in items if e["type"] == type_]


# ------------------------------------------------------------- the first beat


def test_a_new_story_already_has_a_chapter_to_resume_into(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply("Rain on the harbour.")):
        sid = new_story(c)
    data = outline(c, sid)

    assert [ch["position"] for ch in data["chapters"]] == [1]
    assert data["chapters"][0]["title"] == "Chapter 1"
    assert [sc["status"] for sc in data["chapters"][0]["scenes"]] == ["open"]
    assert data["progress"] == {
        "chapter": 1,
        "chapter_title": "Chapter 1",
        "scene": 1,
        "scene_id": data["chapters"][0]["scenes"][0]["id"],
        "scene_title": None,
        "scene_location": None,
        "scene_background_ref": None,
        "latest_art_ref": None,
        "latest_art_slot": None,
        "turns": 1,
    }


def test_turns_are_filed_under_the_open_scene(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 3)):
        sid = new_story(c)
        opening = play(c, sid)
        second = play(c, sid)
    scene_id = outline(c, sid)["chapters"][0]["scenes"][-1]["id"]

    assert opening["turn"]["scene_id"] == scene_id
    assert second["turn"]["scene_id"] == scene_id


def test_the_scene_and_chapter_reach_the_events_a_client_watches(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    started = events_of(c, "turn.started")[-1]["payload"]

    assert started["scene"]["chapter"] == 1
    assert started["scene"]["scene"] == 1


# -------------------------------------------------------------- moving around


def test_opening_a_scene_ends_the_one_before_it(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 2)):
        sid = new_story(c)
        res = c.post(
            f"/api/v1/stories/{sid}/scenes",
            headers=h(c),
            json={"title": "The quay", "location": "Dockside"},
        )
        assert res.status_code == 201, res.text
        opened = res.json()["scene"]

    data = outline(c, sid)
    scenes_ = data["chapters"][0]["scenes"]
    assert [sc["status"] for sc in scenes_] == ["closed", "open"]
    assert opened["position"] == 2 and opened["title"] == "The quay"
    assert data["progress"] == {
        "chapter": 1,
        "chapter_title": "Chapter 1",
        "scene": 2,
        "scene_id": opened["id"],
        "scene_title": "The quay",
        "scene_location": "Dockside",
        "scene_background_ref": None,
        "latest_art_ref": None,
        "latest_art_slot": None,
        "turns": 1,
    }


def test_the_next_turn_happens_in_the_scene_just_opened(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 2)):
        sid = new_story(c)
        opened = c.post(
            f"/api/v1/stories/{sid}/scenes", headers=h(c), json={"title": "The quay"}
        ).json()["scene"]
        played = play(c, sid)

    assert played["turn"]["scene_id"] == opened["id"]


def test_a_new_chapter_opens_its_own_first_scene(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 3)):
        sid = new_story(c)
        c.post(f"/api/v1/stories/{sid}/scenes", headers=h(c), json={"title": "The quay"})
        res = c.post(
            f"/api/v1/stories/{sid}/chapters",
            headers=h(c),
            json={"title": "Ash", "summary": "Two days later"},
        )
        assert res.status_code == 201, res.text

    data = outline(c, sid)
    assert [ch["title"] for ch in data["chapters"]] == ["Chapter 1", "Ash"]
    assert data["chapters"][0]["status"] == "closed"
    assert [sc["position"] for sc in data["chapters"][1]["scenes"]] == [1]
    assert data["progress"]["chapter"] == 2 and data["progress"]["scene"] == 1
    assert events_of(c, "chapter.open")[-1]["payload"]["title"] == "Ash"


def test_closing_a_scene_leaves_the_story_between_beats(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 2)):
        sid = new_story(c)
        res = c.post(f"/api/v1/stories/{sid}/scenes/current/close", headers=h(c))
        assert res.status_code == 200, res.text
        assert res.json()["closed"] is True
        assert res.json()["progress"]["scene"] == 0
        assert c.post(f"/api/v1/stories/{sid}/scenes/current/close", headers=h(c)).json()["closed"] is False
        played = play(c, sid)

    data = outline(c, sid)
    fresh = data["chapters"][0]["scenes"][-1]
    assert played["turn"]["scene_id"] == fresh["id"]
    assert fresh["status"] == "open" and fresh["position"] == 2


# ------------------------------------------------------------------ the slots


def test_a_scene_can_hold_a_picture_before_any_picture_exists(bootstrapped_client):
    """Image generation is M4. The slot is here now so the client has a real
    empty to render instead of inventing one."""
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    scene_id = outline(c, sid)["chapters"][0]["scenes"][0]["id"]

    res = c.patch(
        f"/api/v1/stories/{sid}/scenes/{scene_id}",
        headers=h(c),
        json={"background_ref": "data:scenes/bay7.png", "portrait_ref": "data:cards/vesper.png"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["scene"]["background_ref"] == "data:scenes/bay7.png"
    assert outline(c, sid)["chapters"][0]["scenes"][0]["portrait_ref"] == "data:cards/vesper.png"

    cleared = c.patch(
        f"/api/v1/stories/{sid}/scenes/{scene_id}",
        headers=h(c),
        json={"background_ref": None},
    ).json()["scene"]
    assert cleared["background_ref"] is None


def test_a_scene_can_be_renamed_without_moving_it(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    scene_id = outline(c, sid)["chapters"][0]["scenes"][0]["id"]

    out = c.patch(
        f"/api/v1/stories/{sid}/scenes/{scene_id}",
        headers=h(c),
        json={"title": "  Docking bay 7  "},
    ).json()["scene"]
    assert out["title"] == "Docking bay 7" and out["position"] == 1


def test_only_the_owner_reads_an_outline(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    c.post(
        "/api/v1/users",
        headers=h(c),
        json={"username": "idler", "password": "passw0rld2", "role": "player"},
    )
    with TestClient(c.app) as other:
        tok = other.post(
            "/api/v1/auth/login",
            json={"username": "idler", "password": "passw0rld2", "issue_token": True},
        ).json()["access_token"]
        heads = {"Authorization": f"Bearer {tok}"}
        assert other.get(f"/api/v1/stories/{sid}/outline", headers=heads).status_code == 403
        assert (
            other.post(f"/api/v1/stories/{sid}/scenes", headers=heads, json={}).status_code
            == 403
        )


def test_a_scene_id_from_another_story_is_not_found(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, *([reply()] * 2)):
        mine = new_story(c, title="Mine")
        theirs = new_story(c, title="Theirs")
    foreign = outline(c, theirs)["chapters"][0]["scenes"][0]["id"]

    res = c.patch(
        f"/api/v1/stories/{mine}/scenes/{foreign}", headers=h(c), json={"title": "Yours now"}
    )
    assert res.status_code == 404, res.text
    assert code(res) == "scene_not_found"


def test_an_archived_story_does_not_take_new_chapters(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    c.post(f"/api/v1/stories/{sid}/archive", headers=h(c))

    res = c.post(f"/api/v1/stories/{sid}/chapters", headers=h(c), json={"title": "Later"})
    assert res.status_code == 409, res.text
    assert code(res) == "story_archived"


# ------------------------------------------------------------- shelf metadata


def test_story_tags_survive_a_messy_library_form(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c, tags=["Sci-fi", "sci-fi", "  slow burn ", "", "noir"])
        body = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()
        assert body["story"]["tags"] == ["Sci-fi", "slow burn", "noir"]
        res = c.patch(
            f"/api/v1/stories/{sid}",
            headers=h(c),
            json={"genre": "space opera", "tags": ["NOIR", "political"]},
        )
        assert res.status_code == 200, res.text

    body = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()["story"]
    assert body["tags"] == ["NOIR", "political"]
    assert body["genre"] == "space opera"


def test_the_story_page_carries_the_scene_of_each_turn(bootstrapped_client):
    """A client rendering a transcript groups it by scene, so the grouping has
    to travel with the turns and not only with the outline."""
    c = bootstrapped_client
    with scripted(c, *([reply()] * 2)):
        sid = new_story(c)
        opened = c.post(
            f"/api/v1/stories/{sid}/scenes", headers=h(c), json={"title": "The quay"}
        ).json()["scene"]
        play(c, sid)

    body = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()
    assert [t["scene_id"] for t in body["turns"]] == [
        outline(c, sid)["chapters"][0]["scenes"][0]["id"],
        opened["id"],
    ]


def test_the_shelf_says_where_each_story_stands(bootstrapped_client):
    """Resume-first is a shelf feature: the tile has to carry "Chapter 2 ·
    Scene 3" without the client fetching every story to find out."""
    c = bootstrapped_client
    with scripted(c, *([reply()] * 3)):
        quiet = new_story(c, title="Quiet")
        busy = new_story(c, title="Busy")
        c.post(f"/api/v1/stories/{busy}/scenes", headers=h(c), json={"title": "The quay"})
        play(c, busy)

    items = {s["title"]: s for s in c.get("/api/v1/stories", headers=h(c)).json()["items"]}
    quiet = items["Quiet"]["progress"]
    assert {k: v for k, v in quiet.items() if not k.endswith("_id")} == {
        "chapter": 1,
        "chapter_title": "Chapter 1",
        "scene": 1,
        "scene_title": None,
        "scene_location": None,
        "scene_background_ref": None,
        "latest_art_ref": None,
        "latest_art_slot": None,
        "turns": 1,
    }
    # A shelf tile draws no art, but it names the same row the play screen would
    # ask art for, so the two reads cannot disagree about where a story stands.
    assert quiet["scene_id"]
    assert items["Busy"]["progress"]["scene"] == 2
    assert items["Busy"]["progress"]["scene_title"] == "The quay"
    assert items["Busy"]["progress"]["turns"] == 2
    assert c.get(f"/api/v1/stories/{busy}", headers=h(c)).json()["story"]["progress"] == (
        items["Busy"]["progress"]
    )


def test_progress_names_the_scene_the_play_screen_is_standing_in(bootstrapped_client):
    """Art is asked for one scene at a time, so `progress` names the row and
    says whether a picture already hangs there — a position cannot be PUT on."""
    c = bootstrapped_client
    with scripted(c, reply()):
        sid = new_story(c)
    seen = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()["story"]["progress"]
    assert seen["scene_id"] == outline(c, sid)["chapters"][0]["scenes"][0]["id"]
    assert seen["scene_background_ref"] is None

    patched = c.patch(
        f"/api/v1/stories/{sid}/scenes/{seen['scene_id']}",
        headers=h(c),
        json={"background_ref": "data:media/generated/2026-12-04/scene-7.png"},
    )
    assert patched.status_code == 200, patched.text
    seen = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()["story"]["progress"]
    assert seen["scene_background_ref"] == "data:media/generated/2026-12-04/scene-7.png"

    closed = c.post(f"/api/v1/stories/{sid}/scenes/current/close", headers=h(c))
    assert closed.status_code == 200, closed.text
    seen = c.get(f"/api/v1/stories/{sid}", headers=h(c)).json()["story"]["progress"]
    assert seen["scene_id"] is None
    assert seen["scene_background_ref"] is None
