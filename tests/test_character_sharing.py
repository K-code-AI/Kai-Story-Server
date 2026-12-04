"""The character half of the shelf.

A story and a character share the word *share* and not much else. A story has
pages, so publishing one is a decision about who may see what happened; a
character is a card, and a card is the thing players have always handed each
other. So the interesting tests here are not the ones about what is withheld —
the card travels whole — they are the ones about what a copy *is*: owned,
editable, tagged by the person who added her, and still hers after the author
comes down from the shelf.

The one thing that does stay home is provenance. `source_meta` is the history of
the file somebody imported, and a shared card that carried it would be reporting
where the author's copy came from to a stranger who asked about the character.
"""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager

from fastapi.testclient import TestClient


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


def code(res):
    return res.json().get("error", {}).get("code")


def card_doc(name="Vesper", **extra) -> dict:
    data = {
        "name": name,
        "description": "A lighthouse keeper who counts ships.",
        "personality": "Patient, literal, slow to trust a boat.",
        "scenario": "A fog-bound island.",
        "first_mes": "You came on the last boat.",
        "mes_example": "{{user}}: Hello\n{{char}}: Few do.",
        "creator_notes": "Original note, kept for the author.",
        "system_prompt": "",
        "post_history_instructions": "",
        "alternate_greetings": [],
        "tags": ["keeper", "sea"],
        "extensions": {},
    }
    data.update(extra)
    return {"spec": "chara_card_v2", "spec_version": "2.0", "data": data}


def import_card(c, doc, filename="vesper.json"):
    """A card that arrived from a file, so its provenance is real."""
    raw = json.dumps(doc).encode("utf-8")
    res = c.post(
        "/api/v1/characters/import",
        headers=h(c),
        json={"file_b64": base64.b64encode(raw).decode(), "filename": filename},
    )
    assert res.status_code == 201, res.text
    token = res.json()["token"]
    res = c.post(
        "/api/v1/characters/import/confirm", headers=h(c), json={"token": token}
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def new_character(c, name="Ilse Marren", **extra) -> int:
    body = {
        "name": name,
        "summary": "Reads the harbour the way others read a face.",
        "personality": "Keeps score of favours.",
        "appearance": "Red braids, a burn across the jaw.",
        "greeting": "You're late. The tide wasn't.",
        "example_dialogs": "{{user}}: What did you see?\n{{char}}: A boat that wasn't.",
        "stats": {"nerve": 4},
        "tags": ["harbour", "keeper"],
        **extra,
    }
    res = c.post("/api/v1/characters", headers=h(c), json=body)
    assert res.status_code == 201, res.text
    return res.json()["id"]


def share(c, character_id) -> dict:
    res = c.post(f"/api/v1/characters/{character_id}/publish", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def unshare(c, character_id) -> dict:
    res = c.delete(f"/api/v1/characters/{character_id}/publish", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def card_shelf(c, **params) -> dict:
    res = c.get("/api/v1/discover/characters", headers=h(c), params=params)
    assert res.status_code == 200, res.text
    return res.json()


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


def add(c, character_id):
    return c.post(f"/api/v1/discover/characters/{character_id}/add", headers=h(c))


def mine(c):
    res = c.get("/api/v1/characters", headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()["characters"]


def test_a_library_character_is_not_on_the_shelf(bootstrapped_client):
    c = bootstrapped_client
    character_id = new_character(c)
    out = card_shelf(c)
    assert out["items"] == [] and out["total"] == 0
    row = c.get(f"/api/v1/characters/{character_id}", headers=h(c)).json()
    assert row["published"] is False and row["published_at"] is None
    # An upgrade adds a shelf to a library that already exists. It must not
    # empty it into the street on the way in.
    assert out["tags"] == []


def test_a_shared_card_is_the_character_whole(bootstrapped_client):
    c = bootstrapped_client
    other_id = make_player(c)  # noqa: F841 — the shelf needs a second pair of eyes
    character_id = new_character(c)
    share(c, character_id)

    tile = card_shelf(c)["items"][0]
    assert tile["name"] == "Ilse Marren"
    assert tile["creator"] == "admin"
    assert tile["mine"] is True
    assert tile["tags"] == ["harbour", "keeper"]
    # A grid of cards is not the cards: a tile carries the line about them, and
    # the twenty thousand characters behind it are one request away.
    assert "personality" not in tile and "example_dialogs" not in tile

    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        card = viewer.get(
            f"/api/v1/discover/characters/{character_id}", headers=h(viewer)
        )
        assert card.status_code == 200, card.text
        body = card.json()
        assert body["personality"] == "Keeps score of favours."
        assert body["greeting"] == "You're late. The tide wasn't."
        assert body["example_dialogs"].startswith("{{user}}")
        assert body["stats"] == {"nerve": 4}
        assert body["creator"] == "admin"
        assert body["added"] is False


def test_the_answer_says_what_left_the_house(bootstrapped_client):
    c = bootstrapped_client
    out = share(c, new_character(c))
    # The screen quotes this rather than paraphrasing it, so the two can never
    # disagree about what a tap exposed.
    assert "personality" in out["message"] and "portrait" in out["message"]
    assert out["published"] is True and out["published_at"]


def test_where_the_card_came_from_stays_with_the_author(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    character_id = import_card(c, card_doc())
    own = c.get(f"/api/v1/characters/{character_id}", headers=h(c)).json()
    assert own["source"] == "card_v2"
    share(c, character_id)

    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        card = viewer.get(
            f"/api/v1/discover/characters/{character_id}", headers=h(viewer)
        ).json()
        assert "source_meta" not in card and "source" not in card
        added = add(viewer, character_id).json()["character"]
        # The copy knows it was borrowed, and nothing else about the file that
        # made the author's copy.
        assert added["source"] == "shared"
        assert "source_meta" not in added


def test_an_added_character_is_yours_to_edit(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    character_id = new_character(c)
    share(c, character_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        res = add(viewer, character_id)
        assert res.status_code == 201, res.text
        body = res.json()
        copy_id = body["character"]["id"]
        assert body["credit"] == {
            "character_id": character_id,
            "name": "Ilse Marren",
            "creator": "admin",
        }
        assert copy_id != character_id

        edited = viewer.put(
            f"/api/v1/characters/{copy_id}",
            headers=h(viewer),
            json={
                "name": "Ilse Marren",
                "summary": "Now a smuggler, in this player's telling.",
                "tags": ["harbour", "smuggler"],
            },
        )
        assert edited.status_code == 200, edited.text
        assert edited.json()["summary"].startswith("Now a smuggler")

    author = c.get(f"/api/v1/characters/{character_id}", headers=h(c)).json()
    assert author["summary"].startswith("Reads the harbour")
    assert author["tags"] == ["harbour", "keeper"]


def test_a_copy_s_tags_are_its_own(bootstrapped_client):
    """One JSON list written through two rows is one list wearing two owners."""
    c = bootstrapped_client
    make_player(c)
    character_id = new_character(c)
    share(c, character_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        copy_id = add(viewer, character_id).json()["character"]["id"]
        viewer.put(
            f"/api/v1/characters/{copy_id}",
            headers=h(viewer),
            json={"name": "Ilse Marren", "tags": ["mine"]},
        )
    assert c.get(f"/api/v1/characters/{character_id}", headers=h(c)).json()["tags"] == [
        "harbour",
        "keeper",
    ]


def test_a_second_tap_on_the_same_tile_does_not_me_two_of_them(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    character_id = new_character(c)
    share(c, character_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        first = add(viewer, character_id)
        second = add(viewer, character_id)
        assert first.status_code == 201 and second.status_code == 200
        assert second.json()["already"] is True
        assert second.json()["character"]["id"] == first.json()["character"]["id"]
        assert len(mine(viewer)) == 1
        # And the card page knows, so the button can say *in your cast*.
        card = viewer.get(
            f"/api/v1/discover/characters/{character_id}", headers=h(viewer)
        ).json()
        assert card["added"] is True


def test_you_do_not_add_a_card_you_wrote(bootstrapped_client):
    c = bootstrapped_client
    character_id = new_character(c)
    share(c, character_id)
    res = add(c, character_id)
    assert res.status_code == 409
    assert code(res) == "already_yours"


def test_the_shelf_does_not_confirm_a_private_card(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        private = new_character(viewer, name="A Name Nobody Shared")
        for target in (private, private + 999):
            got = viewer.get(f"/api/v1/discover/characters/{target}", headers=h(c))
            assert got.status_code == 404, got.text
            assert code(got) == "not_shared", got.text
            tapped = c.post(
                f"/api/v1/discover/characters/{target}/add", headers=h(c)
            )
            assert tapped.status_code == 404 and code(tapped) == "not_shared"


def test_taking_a_card_down_leaves_the_copies_alone(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    character_id = new_character(c)
    share(c, character_id)
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        copy_id = add(viewer, character_id).json()["character"]["id"]
        unshare(c, character_id)
        assert card_shelf(c)["items"] == []
        # A card that was handed over does not come back. Unsharing is about who
        # finds her next, not about undoing who already did.
        still = viewer.get(f"/api/v1/characters/{copy_id}", headers=h(viewer))
        assert still.status_code == 200, still.text
        assert code(
            viewer.get(
                f"/api/v1/discover/characters/{character_id}", headers=h(viewer)
            )
        ) == "not_shared"
        # The copy still says whose card it was borrowed from.
        assert viewer.get(
            f"/api/v1/characters/{copy_id}", headers=h(viewer)
        ).json()["origin"]["creator"] == "admin"


def test_a_switched_off_account_s_cards_stop_answering(bootstrapped_client):
    c = bootstrapped_client
    user_id = make_player(c, username="shelver", password="passw0rld3")
    with as_player(c.app, "shelver", "passw0rld3") as shelver:
        character_id = new_character(shelver, name="Her Own Person")
        share(shelver, character_id)
    assert [i["creator"] for i in card_shelf(c)["items"]] == ["shelver"]

    c.delete(f"/api/v1/users/{user_id}", headers=h(c))
    assert card_shelf(c)["items"] == []
    # The grid hid her. The id is the part a person remembers, so the door has to
    # hold the same line the shelf does.
    assert code(
        c.get(f"/api/v1/discover/characters/{character_id}", headers=h(c))
    ) == "not_shared"
    assert code(add(c, character_id)) == "not_shared"


def test_the_chips_are_the_tags_that_hold_cards(bootstrapped_client):
    c = bootstrapped_client
    shelver_id = make_player(c, username="shelver", password="passw0rld3")
    share(c, new_character(c, tags=["sea", "ghost"]))
    share(c, new_character(c, name="Second", tags=["sea"]))
    with as_player(c.app, "shelver", "passw0rld3") as shelver:
        share(shelver, new_character(shelver, name="Third", tags=["ghost"]))

    tags = {t["tag"]: t["count"] for t in card_shelf(c)["tags"]}
    assert tags == {"sea": 2, "ghost": 2}
    # A chip nobody can answer with is worse than no chip at all.
    c.delete(f"/api/v1/users/{shelver_id}", headers=h(c))
    tags = {t["tag"]: t["count"] for t in card_shelf(c)["tags"]}
    assert tags == {"sea": 2, "ghost": 1}


def test_a_tag_filter_cannot_match_inside_another_tag(bootstrapped_client):
    c = bootstrapped_client
    share(c, new_character(c, tags=["sci-fi"]))
    assert card_shelf(c, tag="sci")["items"] == []
    assert [i["name"] for i in card_shelf(c, tag="sci-fi")["items"]] == [
        "Ilse Marren"
    ]


def test_a_card_sorts_by_recency_and_editing_only(bootstrapped_client):
    c = bootstrapped_client
    first = new_character(c, name="First Out")
    second = new_character(c, name="Second Out")
    share(c, first)
    share(c, second)
    assert [i["name"] for i in card_shelf(c)["items"]] == [
        "Second Out",
        "First Out",
    ]
    # `updated` answers *which one has been worked on lately*, so the test has to
    # work on one: sharing both at once leaves the two timestamps a hair apart in
    # the wrong direction.
    c.put(
        "/api/v1/characters/" + str(first),
        headers=h(c),
        json={"name": "First Out", "summary": "Rewritten."},
    )
    assert [i["name"] for i in card_shelf(c, sort="updated")["items"]] == [
        "First Out",
        "Second Out",
    ]
    assert [i["name"] for i in card_shelf(c)["items"]] == [
        "Second Out",
        "First Out",
    ]
    # A character has no turns. A sort that promised them would be a column of
    # zeroes about nothing.
    res = c.get(
        "/api/v1/discover/characters", headers=h(c), params={"sort": "turns"}
    )
    assert res.status_code == 422


def test_search_reaches_a_name_and_a_line_about_them(bootstrapped_client):
    c = bootstrapped_client
    share(c, new_character(c, name="Vesper", summary="A keeper who counts ships."))
    share(c, new_character(c, name="Ondre", summary="A cook who owes nobody."))
    assert [i["name"] for i in card_shelf(c, q="vesp")["items"]] == ["Vesper"]
    assert [i["name"] for i in card_shelf(c, q="cook")["items"]] == ["Ondre"]
    assert card_shelf(c, q="nobody but us")["items"] == []
