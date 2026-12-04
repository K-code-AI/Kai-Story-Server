"""The shelf: what one account may show another.

Discovery is the friendliest screen in the product and the one with the sharpest
edges, so most of these tests are about what does *not* appear. A published
story is a card — title, premise, genre, tags, cover, who wrote it — and every
way the transcript could leak into that card is a separate test, because the
tempting implementation (return the story you already loaded) leaks it in one
line. The other half is the flag's default: an upgrade must not share anything,
which is why the first test below starts a story and looks at an empty shelf.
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


def new_story(c, token, title="Salt and Cinder", **extra):
    res = c.post(
        "/api/v1/stories",
        headers={"Authorization": f"Bearer {token}"},
        json={"title": title, "premise": "A harbour that gives things back.", **extra},
    )
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


def play(c, token, story_id, action="Walk the quay", narrative="Gulls. Salt."):
    res = c.post(
        f"/api/v1/stories/{story_id}/turns",
        headers={"Authorization": f"Bearer {token}"},
        json={"action": action},
    )
    assert res.status_code == 200, res.text


def share(c, token, story_id):
    res = c.post(
        f"/api/v1/stories/{story_id}/publish",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 200, res.text
    return res.json()


def shelf(c, **params):
    res = c.get("/api/v1/discover", headers=h(c), params=params)
    assert res.status_code == 200, res.text
    return res.json()


@contextmanager
def as_player(app, username="viewer", password="passw0rld2"):
    """A second account with its own login. The whole point of this file."""
    with TestClient(app) as other:
        login = other.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password, "issue_token": True},
        )
        assert login.status_code == 200, login.text
        other.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield other


def make_player(c, username="viewer", password="passw0rld2"):
    res = c.post(
        "/api/v1/users",
        headers=h(c),
        json={"username": username, "password": password, "role": "player"},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_nothing_is_on_the_shelf_until_somebody_says_so(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    out = shelf(c)
    assert out["items"] == [] and out["total"] == 0
    # And the story knows it is not shared, so a tile can say so.
    got = c.get(f"/api/v1/stories/{story_id}", headers=h(c)).json()["story"]
    assert got["published"] is False and got["published_at"] is None


def test_the_card_is_what_gets_shared(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply("The tide is out. Something is ringing under the water.")):
        story_id = new_story(
            c, c.admin_token, genre="Nautical", tags=["Slow", "slow", "Haunted"]
        )
    body = share(c, c.admin_token, story_id)
    assert body["published"] is True and body["published_at"]
    # The answer says what left the house, in the same words the page will use.
    assert "title" in body["message"] and "not." in body["message"]

    item = shelf(c)["items"][0]
    assert item["id"] == story_id
    assert item["title"] == "Salt and Cinder"
    assert item["premise"] == "A harbour that gives things back."
    assert item["genre"] == "Nautical"
    assert item["tags"] == ["Slow", "Haunted"]  # deduped on the way in, as ever
    assert item["creator"] == "admin"
    assert item["turns"] == 1
    assert item["mine"] is True

    # The part that matters: the pages stay home.
    assert "tide is out" not in json.dumps(item)
    assert not ({"narrative", "turns_list", "turns_items"} & set(item))


def test_a_shared_story_is_still_not_a_story_you_may_read(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    share(c, c.admin_token, story_id)

    make_player(c)
    with as_player(c.app) as viewer:
        out = viewer.get("/api/v1/discover", headers={"Authorization": f"Bearer {viewer.token}"})
        assert out.status_code == 200, out.text
        assert out.json()["items"][0]["id"] == story_id
        # Browsing the shelf does not open the book.
        got = viewer.get(
            f"/api/v1/stories/{story_id}",
            headers={"Authorization": f"Bearer {viewer.token}"},
        )
        assert got.status_code == 403
        assert code(got) == "not_your_story"
        # A reader sees their own name on nothing, and the author's on everything.
        assert out.json()["items"][0]["mine"] is False


def test_taking_it_down_takes_it_off_the_shelf(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    share(c, c.admin_token, story_id)
    assert shelf(c)["total"] == 1

    res = c.delete(f"/api/v1/stories/{story_id}/publish", headers=h(c))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["published"] is False
    # Taken down is not the same as never shared: the date stays on the card.
    assert body["published_at"]
    assert shelf(c)["items"] == []
    # Twice is not an error — the second tap means the same thing as the first.
    assert c.delete(f"/api/v1/stories/{story_id}/publish", headers=h(c)).status_code == 200
    # And the story itself is untouched, still playable.
    with scripted(c, reply("Back at the quay.")):
        play(c, c.admin_token, story_id)


def test_the_filter_chips_are_the_genres_that_hold_stories(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply(), reply(), reply()):
        sea = new_story(c, c.admin_token, title="Salt and Cinder", genre="Nautical")
        ghosts = new_story(c, c.admin_token, title="The Long Corridor", genre="Ghost story")
        plain = new_story(c, c.admin_token, title="Weather", genre=None)
    for sid in (sea, ghosts, plain):
        share(c, c.admin_token, sid)

    out = shelf(c)
    assert out["genres"] == [
        {"genre": "Ghost story", "count": 1},
        {"genre": "Nautical", "count": 1},
    ]
    # A genre nobody set is not a chip: no reader is filtering for it.
    assert "Weather" in [i["title"] for i in out["items"]]

    one = shelf(c, genre="nautical")  # the chip a reader taps is not case-perfect
    assert [i["title"] for i in one["items"]] == ["Salt and Cinder"]
    assert one["total"] == 1
    assert shelf(c, genre="Pastoral")["items"] == []
    assert plain


def test_a_tag_filter_cannot_match_inside_another_tag(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token, tags=["sci-fi"])
    share(c, c.admin_token, story_id)

    assert shelf(c, tag="sci-fi")["total"] == 1
    assert shelf(c, tag="SCI-FI")["total"] == 1
    # `sci` is a prefix of the stored tag, not the tag. The quotes in the match
    # are the whole difference between a filter and a substring search.
    assert shelf(c, tag="sci")["items"] == []
    assert shelf(c, tag="fantasy")["items"] == []


def test_the_shelf_can_sort_by_how_deep_a_story_goes(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply(), reply("Gulls."), reply("Salt."), reply("Bell."), reply()):
        long_one = new_story(c, c.admin_token, title="The Long Shore")
        short_one = new_story(c, c.admin_token, title="One Evening")
        play(c, c.admin_token, long_one)
        play(c, c.admin_token, long_one, action="Ring the bell", narrative="Bell.")
    share(c, c.admin_token, long_one)
    share(c, c.admin_token, short_one)

    deep = shelf(c, sort="turns")["items"]
    assert [i["title"] for i in deep] == ["The Long Shore", "One Evening"]
    assert [i["turns"] for i in deep] == [3, 1]


def test_a_story_put_away_leaves_the_shelf(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    share(c, c.admin_token, story_id)
    assert shelf(c)["total"] == 1

    c.post(f"/api/v1/stories/{story_id}/archive", headers=h(c))
    # A tile that opens a story nobody can add to is a broken promise twice:
    # to the reader, and to the author who meant it to be over.
    assert shelf(c)["items"] == []


def test_an_archived_story_cannot_be_shared(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    c.post(f"/api/v1/stories/{story_id}/archive", headers=h(c))

    res = c.post(f"/api/v1/stories/{story_id}/publish", headers=h(c))
    assert res.status_code == 403
    assert code(res) == "story_archived"
    assert shelf(c)["items"] == []


def test_a_switched_off_account_is_not_still_speaking(bootstrapped_client):
    c = bootstrapped_client
    user_id = make_player(c, username="shelver", password="passw0rld3")
    with as_player(c.app, "shelver", "passw0rld3") as shelver:
        token = shelver.token
        with scripted(c, reply("Their own tale.")):
            story_id = new_story(c, token, title="Their Own Tale")
        share(c, token, story_id)
        assert [i["creator"] for i in shelf(c)["items"]] == ["shelver"]
        assert shelf(c)["items"][0]["mine"] is False

    c.delete(f"/api/v1/users/{user_id}", headers=h(c))
    # The disable said this account is not in use. Its stories staying out here,
    # under its name, is the one thing still contradicting that.
    assert shelf(c)["items"] == []


def new_world(c, token, name="The Drowned Coast"):
    res = c.post(
        "/api/v1/worlds",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": name, "description": "A coast that was a city once."},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def new_character(c, token, name="Ilse Marren"):
    res = c.post(
        "/api/v1/characters",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": name, "appearance": "Red braids, a burn across the jaw"},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def tap(c, token, story_id):
    res = c.post(
        f"/api/v1/discover/{story_id}/play",
        headers={"Authorization": f"Bearer {token}"},
    )
    return res


def test_a_tile_starts_your_story_and_not_theirs(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply("The tide is out.")):
        story_id = new_story(
            c, c.admin_token, title="Salt and Cinder", genre="Nautical", tags=["Slow"]
        )
    share(c, c.admin_token, story_id)
    make_player(c)

    with as_player(c.app) as viewer:
        with scripted(c, reply("A different tide entirely.")):
            res = tap(c, viewer.token, story_id)
        assert res.status_code == 201, res.text
        body = res.json()
        fork_id = body["story"]["id"]
        assert fork_id != story_id
        # The reader gets a first turn of their own, not the author's first turn.
        assert body["opening"]["narrative"] == "A different tide entirely."
        assert body["credit"] == {
            "story_id": story_id,
            "title": "Salt and Cinder",
            "creator": "admin",
        }
        assert body["story"]["published"] is False  # a fork is private until shared
        mine = viewer.get(
            "/api/v1/stories", headers={"Authorization": f"Bearer {viewer.token}"}
        ).json()["items"]
        assert [s["id"] for s in mine] == [fork_id]

    # The source is still one story: a fork writes a new row and never touches
    # the one it came from. (An admin's list holds the household's stories,
    # which is why the fork turns up here as well.)
    rows = c.get("/api/v1/stories", headers=h(c)).json()["items"]
    assert [s["id"] for s in rows].count(story_id) == 1
    assert fork_id in [s["id"] for s in rows]


def test_a_fork_cannot_reach_the_author_s_library(bootstrapped_client):
    """The card is a summary of a world, and a summary is all anybody was handed."""
    c = bootstrapped_client
    world_id = new_world(c, c.admin_token)
    character_id = new_character(c, c.admin_token)
    with scripted(c, reply()):
        story_id = new_story(
            c,
            c.admin_token,
            world_id=world_id,
            character_id=character_id,
            character_name="Ilse Marren",
        )
    share(c, c.admin_token, story_id)
    make_player(c)

    with as_player(c.app) as viewer:
        with scripted(c, reply("A stranger walks the quay.")):
            body = tap(c, viewer.token, story_id).json()
        assert body["story"]["character_name"] == "Ilse Marren"  # a name is just text
        assert body["story"]["world_id"] is None
        assert body["story"]["character_id"] is None


def test_the_shelf_does_not_confirm_what_is_private(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token)
    # Not shared yet, and never existed: the same answer, so an id is not a door.
    assert code(tap(c, c.admin_token, story_id)) == "not_shared"
    assert tap(c, c.admin_token, story_id).status_code == 404
    assert code(tap(c, c.admin_token, 999999)) == "not_shared"

    share(c, c.admin_token, story_id)
    c.post(f"/api/v1/stories/{story_id}/archive", headers=h(c))
    assert code(tap(c, c.admin_token, story_id)) == "not_shared"


def test_a_fork_says_whose_telling_it_branches_from(bootstrapped_client):
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token, title="Salt and Cinder")
        own = new_story(c, c.admin_token, title="Something of My Own")
    share(c, c.admin_token, story_id)
    make_player(c)

    with as_player(c.app) as viewer:
        with scripted(c, reply("Again, differently.")):
            fork_id = tap(c, viewer.token, story_id).json()["story"]["id"]
        got = viewer.get(
            f"/api/v1/stories/{fork_id}",
            headers={"Authorization": f"Bearer {viewer.token}"},
        ).json()
        assert got["origin"] == {
            "story_id": story_id,
            "title": "Salt and Cinder",
            "creator": "admin",
        }
    # A story nobody branched from says nothing about it.
    assert c.get(f"/api/v1/stories/{own}", headers=h(c)).json()["origin"] is None


def test_a_forks_tags_are_its_own(bootstrapped_client):
    """A JSON column written through two rows is one tag list wearing two stories."""
    c = bootstrapped_client
    with scripted(c, reply()):
        story_id = new_story(c, c.admin_token, tags=["Slow", "Haunted"])
    share(c, c.admin_token, story_id)
    make_player(c)

    with as_player(c.app) as viewer:
        with scripted(c, reply("Alone with the gulls.")):
            fork_id = tap(c, viewer.token, story_id).json()["story"]["id"]
        res = viewer.patch(
            f"/api/v1/stories/{fork_id}",
            headers={"Authorization": f"Bearer {viewer.token}"},
            json={"tags": ["Alone"]},
        )
        assert res.status_code == 200, res.text
        assert res.json()["tags"] == ["Alone"]

    source = c.get(f"/api/v1/stories/{story_id}", headers=h(c)).json()["story"]
    assert source["tags"] == ["Slow", "Haunted"]
