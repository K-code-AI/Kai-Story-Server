"""The world half of the shelf.

A setting is the third thing a table hands across — after the story you finished
and the character you made — and it shares the character's rule rather than the
story's, because a world has no transcript: its rules and its lore are exactly
what you would ask another player for. So the interesting tests are about the
book. An entry arrives with its trigger words, its place in the order and its off
switch, because a copy that flattened a lorebook into paragraphs would share the
words and lose the machine. And a copy is a book of the reader's own: new entry
rows, editable, still theirs after the author comes down from the shelf.

Provenance is the one thing that stays home, on the world and on every entry.
"""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager

from fastapi.testclient import TestClient

BOOK = {
    "world_name": "Ashfall Reach",
    "description": "A drowned coast ruled by tide-priests.",
    "extra_metadata": {"tags": ["nautical"]},
    "entries": {
        "2": {
            "uid": 2,
            "key": ["tide-priest"],
            "comment": "Who holds a harbour",
            "content": "A tide-priest owns the harbour and every body it gives back.",
            "constant": False,
            "disable": False,
            "order": 20,
        },
        "0": {
            "uid": 0,
            "key": [],
            "comment": "Salt is currency",
            "content": "Nothing is bought with coin here.",
            "constant": True,
            "disable": False,
            "order": 10,
        },
        "1": {
            "uid": 1,
            "key": ["the bell"],
            "comment": "The drowned bell",
            "content": "It rings before a wreck.",
            "constant": False,
            "disable": True,
            "order": 30,
            "sticky": 3,
        },
    },
}


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


def code(res):
    return res.json().get("error", {}).get("code")


def new_world(c, name="The Hollow Court", **extra) -> int:
    body = {
        "name": name,
        "description": "A palace where every door remembers who opened it.",
        "rules": "Nobody in this place is what they were when they entered.",
        "tech_level": "gaslamp",
        "magic_level": "quiet",
        "tags": ["gothic", "court"],
        **extra,
    }
    res = c.post("/api/v1/worlds", headers=h(c), json=body)
    assert res.status_code == 201, res.text
    return res.json()["id"]


def add_lore(c, world_id, title, content="", **extra) -> int:
    body = {"title": title, "content": content, **extra}
    res = c.post(f"/api/v1/worlds/{world_id}/lore", headers=h(c), json=body)
    assert res.status_code == 201, res.text
    return res.json()["id"]


def import_book(c, payload=BOOK, filename="ashfall.json") -> int:
    raw = base64.b64encode(json.dumps(payload).encode("utf-8")).decode()
    res = c.post(
        "/api/v1/worlds/import", headers=h(c), json={"file_b64": raw, "filename": filename}
    )
    assert res.status_code == 201, res.text
    res = c.post("/api/v1/worlds/import/confirm", headers=h(c), json={"token": res.json()["token"]})
    assert res.status_code == 201, res.text
    return res.json()["id"]


def share(c, world_id) -> dict:
    res = c.post(f"/api/v1/worlds/{world_id}/publish", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def unshare(c, world_id) -> dict:
    res = c.delete(f"/api/v1/worlds/{world_id}/publish", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def shelf(c, **params) -> dict:
    res = c.get("/api/v1/discover/worlds", headers=h(c), params=params)
    assert res.status_code == 200, res.text
    return res.json()


def card(c, world_id, who=None):
    return c.get(f"/api/v1/discover/worlds/{world_id}", headers=h(who or c))


def add(c, world_id, who=None):
    return c.post(f"/api/v1/discover/worlds/{world_id}/add", headers=h(who or c))


@contextmanager
def as_player(app, username="viewer", password="passw0rld2"):
    with TestClient(app) as other:
        login = other.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password, "issue_token": True},
        )
        assert login.status_code == 200, login.text
        other.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield other


def make_player(c, username="viewer", password="passw0rld2") -> int:
    res = c.post(
        "/api/v1/users",
        headers=h(c),
        json={"username": username, "password": password, "role": "player"},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def mine(c):
    res = c.get("/api/v1/worlds", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()["worlds"]


def test_a_library_world_is_not_on_the_shelf(bootstrapped_client):
    c = bootstrapped_client
    world_id = new_world(c)
    out = shelf(c)
    assert out["items"] == [] and out["total"] == 0 and out["tags"] == []
    row = c.get(f"/api/v1/worlds/{world_id}", headers=h(c)).json()
    assert row["published"] is False and row["published_at"] is None


def test_a_shared_tile_is_a_name_and_the_size_of_the_book(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = new_world(c)
    add_lore(c, world_id, "The doors", "They open for the guilty first.", keys=["door"])
    share(c, world_id)

    tile = shelf(c)["items"][0]
    assert tile["name"] == "The Hollow Court"
    assert tile["creator"] == "admin" and tile["mine"] is True
    # How much lore a setting holds is the one number that tells a three-line
    # place from somebody's campaign, and it is counted without shipping the lore.
    assert tile["entries"] == 1
    assert "rules" not in tile and "entries" in tile and "lore" not in tile


def test_the_answer_says_what_left_the_house(bootstrapped_client):
    c = bootstrapped_client
    out = share(c, new_world(c))
    assert "rules" in out["message"] and "lore" in out["message"]
    # The trigger words are in the sentence on purpose: they are the part a
    # person would not think to look for, and they go out with the book.
    assert "words" in out["message"]
    assert out["published"] is True and out["published_at"]


def test_the_whole_setting_travels_in_the_books_own_order(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = new_world(c)
    add_lore(c, world_id, "Late note", "Background, no keys.", sort_order=90)
    add_lore(c, world_id, "Standing rule", "Always in the room.", constant=True, sort_order=5)
    share(c, world_id)

    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        body = card(c, world_id).json()
        assert body["rules"] == "Nobody in this place is what they were when they entered."
        assert body["tech_level"] == "gaslamp"
        assert body["magic_level"] == "quiet"
        assert [e["title"] for e in body["entries"]] == ["Standing rule", "Late note"]
        assert body["entries"][0]["constant"] is True
        assert body["creator"] == "admin" and body["added"] is False


def test_where_the_book_came_from_stays_with_the_author(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = import_book(c)
    share(c, world_id)

    body = card(c, world_id).json()
    assert "source_meta" not in body
    for entry in body["entries"]:
        # Not even the field names: `unmodelled` is a page about the file you
        # imported, and a stranger's file is nobody's business.
        assert set(entry) == {
            "title",
            "content",
            "tags",
            "pinned",
            "keys",
            "constant",
            "enabled",
            "sort_order",
            "position",
            "depth",
        }
    bell = next(e for e in body["entries"] if e["title"] == "The drowned bell")
    assert bell["keys"] == ["the bell"]


def test_a_book_that_says_not_now_still_says_it(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = import_book(c)
    share(c, world_id)
    body = card(c, world_id).json()
    assert len(body["entries"]) == 3
    bell = next(e for e in body["entries"] if e["title"] == "The drowned bell")
    # Dropping a switched-off entry would lose the fact that the book has one.
    # The reader can turn it back on in their own copy; that is their call.
    assert bell["enabled"] is False
    assert shelf(c)["items"][0]["entries"] == 3


def test_an_added_world_is_yours_to_edit(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = import_book(c)
    share(c, world_id)

    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        res = add(viewer, world_id)
        assert res.status_code == 201, res.text
        body = res.json()
        copy_id = body["world"]["id"]
        assert copy_id != world_id
        assert body["credit"] == {
            "world_id": world_id,
            "name": "Ashfall Reach",
            "creator": "admin",
        }
        assert len(body["world"]["lore"]) == 3
        assert "3 lore entries" in body["message"]

        # New rows, not the author's rows under a new owner: the ids differ, and
        # the copy's entry can be rewritten without touching the book it came from.
        theirs = {e["id"] for e in c.get(f"/api/v1/worlds/{world_id}", headers=h(c)).json()["lore"]}
        mine_entries = {e["id"]: e for e in body["world"]["lore"]}
        assert theirs.isdisjoint(mine_entries)
        salt = next(e for e in mine_entries.values() if e["title"] == "Salt is currency")
        edited = viewer.put(
            f"/api/v1/worlds/{copy_id}/lore/{salt['id']}",
            headers=h(viewer),
            json={"title": "Salt is currency", "content": "Everything here is bought with salt.", "constant": True},
        )
        assert edited.status_code == 200, edited.text
        author = c.get(f"/api/v1/worlds/{world_id}", headers=h(c)).json()
        original = next(e for e in author["lore"] if e["title"] == "Salt is currency")
        assert original["content"].startswith("Nothing is bought")

        # And the author's entry ids are not a way into the copy or out of it.
        assert (
            viewer.put(
                f"/api/v1/worlds/{copy_id}/lore/{sorted(theirs)[0]}",
                headers=h(viewer),
                json={"title": "Somebody else's page"},
            ).status_code
            == 404
        )


def test_a_second_tap_does_not_mean_two_books(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = import_book(c)
    share(c, world_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        first = add(viewer, world_id)
        second = add(viewer, world_id)
        assert first.status_code == 201 and second.status_code == 200
        assert second.json()["already"] is True
        assert second.json()["world"]["id"] == first.json()["world"]["id"]
        assert len(mine(viewer)) == 1
        # The list answer carries a count, not the book: a library of lorebooks
        # is not something a grid should load one row at a time.
        assert mine(viewer)[0]["lore_count"] == 3
        # And the card page knows, so the button can say *in your library*.
        assert card(viewer, world_id).json()["added"] is True


def test_you_do_not_add_a_setting_you_wrote(bootstrapped_client):
    c = bootstrapped_client
    world_id = new_world(c)
    share(c, world_id)
    res = add(c, world_id)
    assert res.status_code == 409 and code(res) == "already_yours"


def test_the_shelf_does_not_confirm_a_private_setting(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        private = new_world(viewer, name="A Place Nobody Shared")
        for target in (private, private + 999):
            got = card(viewer, target)
            assert got.status_code == 404 and code(got) == "not_shared"
            tapped = add(viewer, target)
            assert tapped.status_code == 404 and code(tapped) == "not_shared"


def test_taking_a_setting_down_leaves_the_copies_alone(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    world_id = import_book(c)
    share(c, world_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        copy_id = add(viewer, world_id).json()["world"]["id"]
        unshare(c, world_id)
        assert shelf(c)["items"] == []
        still = viewer.get(f"/api/v1/worlds/{copy_id}", headers=h(viewer))
        assert still.status_code == 200, still.text
        # A borrowed book does not come back, and the reader keeps the whole of it.
        assert len(still.json()["lore"]) == 3
        assert still.json()["origin"]["creator"] == "admin"
        assert code(card(c, world_id)) == "not_shared"
        assert code(add(c, world_id)) == "not_shared"


def test_a_switched_off_account_s_settings_stop_answering(bootstrapped_client):
    c = bootstrapped_client
    user_id = make_player(c, username="shelver", password="passw0rld3")
    with as_player(c.app, "shelver", "passw0rld3") as shelver:
        world_id = new_world(shelver, name="Her Own Place")
        share(shelver, world_id)
    assert [i["creator"] for i in shelf(c)["items"]] == ["shelver"]

    c.delete(f"/api/v1/users/{user_id}", headers=h(c))
    assert shelf(c)["items"] == []
    assert code(card(c, world_id)) == "not_shared"
    assert code(add(c, world_id)) == "not_shared"


def test_the_chips_are_the_tags_that_hold_settings(bootstrapped_client):
    c = bootstrapped_client
    shelver_id = make_player(c, username="shelver", password="passw0rld3")
    share(c, new_world(c, tags=["sea", "ghost"]))
    share(c, new_world(c, name="Second", tags=["sea"]))
    with as_player(c.app, "shelver", "passw0rld3") as shelver:
        share(shelver, new_world(shelver, name="Third", tags=["ghost"]))

    tags = {t["tag"]: t["count"] for t in shelf(c)["tags"]}
    assert tags == {"sea": 2, "ghost": 2}
    c.delete(f"/api/v1/users/{shelver_id}", headers=h(c))
    assert {t["tag"]: t["count"] for t in shelf(c)["tags"]} == {"sea": 2, "ghost": 1}


def test_a_tag_filter_cannot_match_inside_another_tag(bootstrapped_client):
    c = bootstrapped_client
    share(c, new_world(c, tags=["low-fantasy"]))
    assert shelf(c, tag="low")["items"] == []
    assert [i["name"] for i in shelf(c, tag="low-fantasy")["items"]] == ["The Hollow Court"]


def test_a_setting_sorts_by_recency_and_by_how_much_lore_it_has(bootstrapped_client):
    c = bootstrapped_client
    thin = new_world(c, name="Thin Place")
    thick = new_world(c, name="Thick Place")
    for n in range(3):
        add_lore(c, thick, f"Entry {n}", "Lore.")
    # Shared thin-last so the two sorts cannot agree by accident: newest share
    # first puts the stub on top, and the size of the book puts it at the bottom.
    share(c, thick)
    share(c, thin)

    assert [i["name"] for i in shelf(c)["items"]] == ["Thin Place", "Thick Place"]
    # On a setting, "deepest" means "most lore" — the story shelf's `turns` has no
    # meaning here, and the shelf says so instead of sorting by a column of zeroes.
    assert [i["name"] for i in shelf(c, sort="entries")["items"]] == [
        "Thick Place",
        "Thin Place",
    ]
    res = c.get("/api/v1/discover/worlds", headers=h(c), params={"sort": "turns"})
    assert res.status_code == 422


def test_search_reaches_a_name_and_a_line_about_the_place(bootstrapped_client):
    c = bootstrapped_client
    share(c, new_world(c, name="Vesper Station", description="A depot at the edge."))
    share(c, new_world(c, name="Ondre's Kitchen", description="A tavern with a grudge."))
    assert [i["name"] for i in shelf(c, q="vesp")["items"]] == ["Vesper Station"]
    assert [i["name"] for i in shelf(c, q="grudge")["items"]] == ["Ondre's Kitchen"]
    assert shelf(c, q="nowhere at all")["items"] == []
