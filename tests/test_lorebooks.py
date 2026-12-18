"""Importing a SillyTavern lorebook: what arrives, and what is said about what does not.

A World Info file is the most common thing a player already owns — hundreds of
entries, written over months, with trigger words that are the whole point of the
book. So the tests here are not "does it parse" but "does the book still mean
what it meant": a keyed entry answers its word and not the alphabet, a standing
rule is always there, a disabled entry is kept and never sent, and every knob Kai
cannot turn is named out loud at import time rather than discovered ten turns
later when a rule is missing from the game.
"""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import worlds as worlds_api
from app.db.models import LoreEntry
from app.io_adapters import lorebooks
from app.story.engine import _world_block

# ---------------------------------------------------------------- fixtures

WORLD_INFO_V2 = {
    "world_name": "Ashfall Reach",
    "description": "A drowned coast ruled by tide-priests.",
    "scan_depth": 2,
    "token_budget": 2048,
    "extra_metadata": {"tags": ["nautical", "dark"]},
    "entries": {
        "2": {
            "uid": 2,
            "key": ["tide-priest", "harbormaster"],
            "keysecondary": [],
            "comment": "Who holds a harbour",
            "content": "A tide-priest owns the harbour and every body it gives back.",
            "constant": False,
            "disable": False,
            "order": 20,
            "position": 0,
            "depth": 2,
        },
        "0": {
            "uid": 0,
            "key": [],
            "comment": "Salt is currency",
            "content": "Nothing is bought with coin here.",
            "constant": True,
            "disable": False,
            "order": 10,
            "position": 0,
        },
        "1": {
            "uid": 1,
            "key": ["the bell"],
            "comment": "The drowned bell",
            "content": "It rings before a wreck.",
            "constant": False,
            "disable": True,
            "order": 30,
            "position": 4,
            "use_regex": False,
            "sticky": 3,
        },
    },
}

WORLD_INFO_V1 = {
    "world_name": "Old export",
    "entries": [
        {
            "uid": 0,
            "key": "lantern, lamp, light",
            "comment": "Lights",
            "content": "Oil is scarce.",
            "constant": False,
            "disable": False,
            "order": 100,
        }
    ],
}

CARD_WITH_BOOK = {
    "spec": "chara_card_v2",
    "name": "Mira Voss",
    "description": "Smuggler.",
    "character_book": {
        "name": "Mira's book",
        "entries": [
            {
                "id": 0,
                "keys": ["crew"],
                "secondary_keys": ["ship"],
                "name": "Her crew",
                "content": "Loyal to crews she never joined.",
                "enabled": True,
                "insertion_order": 12,
                "constant": False,
            },
            {
                "id": 1,
                "keys": ["glass eye"],
                "name": "The eye",
                "content": "It counts debts.",
                "enabled": False,
                "insertion_order": 40,
            },
        ],
    },
}


def book_bytes(payload) -> str:
    return base64.b64encode(json.dumps(payload).encode()).decode()


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def code(res):
    return res.json()["error"]["code"]


@contextmanager
def as_player(admin, username, password="passw0rld2"):
    """A second account with its own client, so ownership cannot bleed."""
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


def ph(p):
    return {"Authorization": f"Bearer {p.token}"}


def entry(book, title):
    for e in book.entries:
        if e.title == title:
            return e
    raise AssertionError(f"no entry titled {title!r} in {[e.title for e in book.entries]}")


# ------------------------------------------------------------------ parsing


def test_the_book_is_named_and_its_entries_keep_their_order():
    book = lorebooks.parse_lorebook(WORLD_INFO_V2)
    assert book.name == "Ashfall Reach"
    assert book.origin == "world-info"
    # A dict keyed by uid is not an ordering; the file's numbers are.
    assert [e.title for e in book.entries] == [
        "Salt is currency",
        "The drowned bell",
        "Who holds a harbour",
    ]
    assert book.constants == 1
    assert book.keyed == 2
    assert book.disabled == 1
    assert book.scan_depth == 2
    assert book.tags == ["nautical", "dark"]


def test_trigger_words_and_the_off_switch_survive():
    book = lorebooks.parse_lorebook(WORLD_INFO_V2)
    harbour = entry(book, "Who holds a harbour")
    assert harbour.keys == ["tide-priest", "harbormaster"]
    assert harbour.constant is False
    assert harbour.enabled is True
    assert harbour.sort_order == 20
    bell = entry(book, "The drowned bell")
    assert bell.enabled is False, "a disabled entry is the author's off switch, not our delete button"


def test_a_v1_key_is_one_string_holding_several_words():
    book = lorebooks.parse_lorebook(WORLD_INFO_V1)
    assert entry(book, "Lights").keys == ["lantern", "lamp", "light"]


def test_a_card_carries_its_book_and_lends_it_a_name():
    card = dict(CARD_WITH_BOOK)
    book = lorebooks.parse_lorebook(card)
    assert book.origin == "character_book"
    assert book.name == "Mira's book"
    crew = entry(book, "Her crew")
    assert crew.keys == ["crew"]
    assert crew.secondary == ["ship"]
    assert crew.sort_order == 12
    assert entry(book, "The eye").enabled is False


def test_a_book_nested_under_the_card_payload_is_still_found():
    book = lorebooks.parse_lorebook({"data": CARD_WITH_BOOK})
    assert book.origin == "character_book"
    assert len(book.entries) == 2


def test_a_world_info_file_wrapped_in_a_key_is_still_a_book():
    book = lorebooks.parse_lorebook({"world_info": WORLD_INFO_V1})
    assert book.name == "Old export"


def test_knobs_kai_cannot_turn_are_named_with_their_counts():
    book = lorebooks.parse_lorebook(WORLD_INFO_V2)
    joined = " | ".join(book.unacted)
    assert "regular expressions" in joined
    assert "sticky or cooldown" in joined
    # A knob that is not in the file must not be claimed about it.
    assert "vector recall" not in joined


def test_a_plain_book_promises_nothing_it_did_not_ask_for():
    assert lorebooks.parse_lorebook(WORLD_INFO_V1).unacted == []


def test_secondary_keys_stay_on_the_entry_and_are_said_out_loud():
    """The AND-half of a file has a place in the file and nowhere in Kai to
    act: it rides along in source_meta for the way back out, and the import
    says plainly that it is not honoured here."""
    payload = {"world_name": "W",
               "entries": [{"uid": 0, "comment": "C", "content": "x",
                            "keysecondary": ["and this"]}]}
    book = lorebooks.parse_lorebook(payload)
    assert book.entries[0].source_meta["keysecondary"] == ["and this"]
    assert any("secondary" in line for line in book.unacted)


def test_a_kai_written_file_brings_its_own_rules_back():
    """Rules, tech and magic have no World Info field. A file Kai wrote keeps
    them under x-kai, so an export→import round trip does not lose the part of
    a world you cannot recover from its entries."""
    payload = dict(WORLD_INFO_V1)
    payload["x-kai"] = {"rules": "Salt buys bread.",
                        "tech_level": "bronze", "magic_level": "low"}
    book = lorebooks.parse_lorebook(payload)
    fields = lorebooks.world_fields(book)
    assert fields["rules"] == "Salt buys bread."
    assert fields["tech_level"] == "bronze"
    assert fields["magic_level"] == "low"


def test_a_file_nobody_marked_as_kai_claims_no_kai_facts():
    book = lorebooks.parse_lorebook(WORLD_INFO_V1)
    assert book.kai == {}
    fields = lorebooks.world_fields(book)
    assert fields["rules"] is None and fields["tech_level"] is None


def test_nothing_in_an_entry_is_thrown_away():
    book = lorebooks.parse_lorebook(WORLD_INFO_V2)
    meta = entry(book, "The drowned bell").source_meta
    assert meta["use_regex"] is False
    assert meta["sticky"] == 3


def test_a_title_longer_than_the_column_is_clipped_not_rejected():
    payload = {"world_name": "W", "entries": [{"uid": 0, "comment": "x" * 900, "content": "y"}]}
    assert len(lorebooks.parse_lorebook(payload).entries[0].title) == lorebooks.TITLE_CHARS


def test_position_is_kept_as_written_and_never_guessed():
    book = lorebooks.parse_lorebook(WORLD_INFO_V2)
    assert entry(book, "The drowned bell").position == "4"
    assert entry(book, "Salt is currency").position == "0"
    # -1 means something in ST's prompt layout. Kai records it and does not act.
    odd = lorebooks.parse_lorebook({"world_name": "W", "entries": [{"uid": 0, "position": -1}]})
    assert odd.entries[0].position == "-1"
    assert odd.entries[0].enabled is True


def test_a_file_that_is_not_json_says_so():
    for bad, wanted in ((b"\xff\xfe not json", "not_text"), (b"{oops", "not_json")):
        try:
            lorebooks.parse_lorebook(bad)
        except lorebooks.LorebookError as exc:
            assert exc.code == wanted
        else:
            raise AssertionError(f"{bad!r} parsed as a lorebook")


def test_a_json_object_that_is_not_a_book_names_what_it_actually_saw():
    try:
        lorebooks.parse_lorebook({"settings": {"theme": "dark"}, "version": 3})
    except lorebooks.LorebookError as exc:
        assert exc.code == "not_a_lorebook"
        assert "settings" in exc.message
    else:
        raise AssertionError("a preset parsed as a lorebook")


def test_a_list_is_not_a_book():
    try:
        lorebooks.parse_lorebook("[1, 2, 3]")
    except lorebooks.LorebookError as exc:
        assert exc.code == "not_a_lorebook"
    else:
        raise AssertionError("an array parsed as a lorebook")


def test_a_book_too_big_to_import_is_refused_before_it_is_read(monkeypatch):
    monkeypatch.setattr(lorebooks, "MAX_LOREBOOK_BYTES", 64)
    try:
        lorebooks.parse_lorebook(json.dumps(WORLD_INFO_V2))
    except lorebooks.LorebookError as exc:
        assert exc.code == "file_too_large"
    else:
        raise AssertionError("an oversized book was read anyway")


def test_entries_that_are_not_objects_are_skipped_and_said():
    payload = {"world_name": "W", "entries": [{"uid": 0, "content": "keep"}, "junk", 7]}
    book = lorebooks.parse_lorebook(payload)
    assert len(book.entries) == 1
    assert any("skipped" in w for w in book.warnings)


# ------------------------------------------------------- what reaches a turn


def lore(title, *, keys=None, constant=False, pinned=False, enabled=True, order=100, eid=1):
    return LoreEntry(
        id=eid,
        title=title,
        content=f"{title} text",
        keys=keys or [],
        constant=constant,
        pinned=pinned,
        enabled=enabled,
        sort_order=order,
    )


def world(entries):
    class W:
        name = "Ashfall Reach"
        description = None
        tech_level = None
        magic_level = None
        rules = None
        lore = entries

    return W


def block(entries, match_text=""):
    return _world_block(world(entries), match_text)


def test_a_keyed_entry_waits_for_its_word():
    entries = [
        lore("The drowned bell", keys=["bell"], eid=1),
        lore("Harbour law", keys=["harbour"], eid=2),
    ]
    assert "The drowned bell" in block(entries, "someone rings the bell tonight")
    assert "Harbour law" not in block(entries, "someone rings the bell tonight")
    assert "Harbour law" in block(entries, "the harbour at low water")


def test_a_keyed_entry_that_never_came_up_loses_to_background():
    """The budget goes to what the scene is about, not to the first row in a table."""
    filler = "x" * 700
    entries = [
        lore("Absent", keys=["leviathan"], eid=1),
        lore("Weather", eid=2),
        lore("More weather", eid=3),
    ]
    for e in entries:
        e.content = filler
    text = block(entries, "a cold morning on the wall")
    assert "- Absent:" not in text
    assert "- Weather:" in text
    assert "- More weather:" in text


def test_constants_and_pins_outrank_a_trigger():
    entries = [
        lore("Trigger", keys=["bell"], order=1, eid=1),
        lore("Standing rule", constant=True, order=99, eid=2),
        lore("Pinned by the player", pinned=True, order=99, eid=3),
    ]
    for e in entries:
        e.content = "y" * 700
    text = block(entries, "the bell rings")
    assert "- Pinned by the player:" in text
    assert "- Standing rule:" in text
    assert "- Trigger:" not in text


def test_an_entry_switched_off_is_never_sent_even_when_its_word_is_there():
    entries = [lore("Quiet", keys=["bell"], enabled=False)]
    assert "Quiet" not in block(entries, "the bell rings")


def test_entries_without_keys_behave_exactly_as_they_always_did():
    """Hand-written lore predates trigger words; it must not need them."""
    entries = [lore("Old", eid=2), lore("Older", pinned=True, eid=1)]
    text = block(entries, "")
    assert "Old" in text and "Older" in text
    assert text.index("- Older:") < text.index("- Old:")


# ------------------------------------------------------------------ over HTTP


def preview(c, payload, headers=None):
    return c.post(
        "/api/v1/worlds/import",
        headers=headers or h(c),
        json={"file_b64": book_bytes(payload), "filename": "ashfall.json"},
    )


def test_a_preview_says_what_the_book_holds_and_creates_nothing(bootstrapped_client):
    c = bootstrapped_client
    res = preview(c, WORLD_INFO_V2)
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["is_duplicate"] is False
    assert body["preview"]["name"] == "Ashfall Reach"
    assert body["preview"]["entries"] == 3
    assert body["preview"]["constants"] == 1
    assert body["preview"]["disabled"] == 1
    assert len(body["preview"]["sample"]) == 3
    assert any("regular expressions" in line for line in body["preview"]["unacted"])
    assert c.get("/api/v1/worlds", headers=h(c)).json()["worlds"] == []


def test_confirming_writes_the_book_as_somebody_elses_world(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "reader") as p:
        token = preview(c, WORLD_INFO_V2, headers=ph(p)).json()["token"]
        res = c.post(
            "/api/v1/worlds/import/confirm", headers=ph(p), json={"token": token}
        )
        assert res.status_code == 201, res.text
        world_id = res.json()["id"]
        assert res.json()["imported"]["entries"] == 3
        mine = c.get("/api/v1/worlds", headers=ph(p)).json()["worlds"]
        assert [w["id"] for w in mine] == [world_id]
    # The admin can see every world, but a player's list is the proof of ownership.
    with as_player(c, "another") as q:
        assert c.get(f"/api/v1/worlds/{world_id}", headers=ph(q)).status_code == 403


def test_the_keys_and_the_off_switch_are_stored_not_just_reported(bootstrapped_client):
    c = bootstrapped_client
    token = preview(c, WORLD_INFO_V2).json()["token"]
    out = c.post("/api/v1/worlds/import/confirm", headers=h(c), json={"token": token}).json()
    by_title = {e["title"]: e for e in out["lore"]}
    harbour = by_title["Who holds a harbour"]
    assert harbour["keys"] == ["tide-priest", "harbormaster"]
    assert by_title["Salt is currency"]["constant"] is True
    assert by_title["The drowned bell"]["enabled"] is False
    assert "use_regex" in by_title["The drowned bell"]["unmodelled"]


def test_the_same_book_twice_is_refused_and_the_token_survives_for_a_yes(bootstrapped_client):
    c = bootstrapped_client
    token = preview(c, WORLD_INFO_V2).json()["token"]
    assert c.post(
        "/api/v1/worlds/import/confirm", headers=h(c), json={"token": token}
    ).status_code == 201

    again = preview(c, WORLD_INFO_V2)
    assert again.json()["is_duplicate"] is True
    refused = c.post(
        "/api/v1/worlds/import/confirm", headers=h(c), json={"token": again.json()["token"]}
    )
    assert refused.status_code == 409
    assert code(refused) == "duplicate_world"
    forced = c.post(
        "/api/v1/worlds/import/confirm",
        headers=h(c),
        json={"token": again.json()["token"], "force": True},
    )
    assert forced.status_code == 201, forced.text
    assert forced.json()["name"] == "Ashfall Reach"


def test_a_fixed_book_is_added_to_the_world_you_already_have(bootstrapped_client):
    c = bootstrapped_client
    first = preview(c, WORLD_INFO_V2).json()["token"]
    world_id = c.post(
        "/api/v1/worlds/import/confirm", headers=h(c), json={"token": first}
    ).json()["id"]

    edited = json.loads(json.dumps(WORLD_INFO_V2))
    edited["entries"]["9"] = {"uid": 9, "comment": "The lighthouse", "content": "Lit by debt."}
    token = preview(c, edited).json()["token"]
    res = c.post(
        "/api/v1/worlds/import/confirm",
        headers=h(c),
        json={"token": token, "world_id": world_id},
    )
    assert res.status_code == 201, res.text
    assert res.json()["imported"] == {
        "entries": 1,
        "already_there": 3,
        "origin": "world-info",
        "unacted": res.json()["imported"]["unacted"],
        "warnings": res.json()["imported"]["warnings"],
    }
    titles = {e["title"] for e in c.get(f"/api/v1/worlds/{world_id}", headers=h(c)).json()["lore"]}
    assert "The lighthouse" in titles
    assert len(titles) == 4


def test_a_book_cannot_be_added_to_somebody_elses_world(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "owner") as p:
        token = preview(c, WORLD_INFO_V2, headers=ph(p)).json()["token"]
        world_id = c.post(
            "/api/v1/worlds/import/confirm", headers=ph(p), json={"token": token}
        ).json()["id"]
    with as_player(c, "invader") as q:
        steal = preview(c, WORLD_INFO_V1, headers=ph(q)).json()["token"]
        res = c.post(
            "/api/v1/worlds/import/confirm",
            headers=ph(q),
            json={"token": steal, "world_id": world_id},
        )
        assert res.status_code == 403
        assert code(res) == "not_your_world"


def test_a_preview_belongs_to_the_person_who_uploaded_it(bootstrapped_client):
    c = bootstrapped_client
    with as_player(c, "quiet") as p, as_player(c, "nosy") as q:
        token = preview(c, WORLD_INFO_V2, headers=ph(p)).json()["token"]
        stolen = c.post("/api/v1/worlds/import/confirm", headers=ph(q), json={"token": token})
        assert stolen.status_code == 403
        assert code(stolen) == "not_your_import"
        # The attempt destroyed nothing: the owner can still say yes.
        assert c.post(
            "/api/v1/worlds/import/confirm", headers=ph(p), json={"token": token}
        ).status_code == 201


def test_an_admin_confirming_leaves_the_book_with_the_person_who_uploaded_it(bootstrapped_client):
    """Admins may act for a player; that does not make the player's setting theirs."""
    c = bootstrapped_client
    with as_player(c, "absent") as p:
        token = preview(c, WORLD_INFO_V1, headers=ph(p)).json()["token"]
        out = c.post("/api/v1/worlds/import/confirm", headers=h(c), json={"token": token})
        assert out.status_code == 201, out.text
        mine = c.get("/api/v1/worlds", headers=ph(p)).json()["worlds"]
        assert [w["id"] for w in mine] == [out.json()["id"]]


def test_an_unknown_token_is_not_an_import(bootstrapped_client):
    res = bootstrapped_client.post(
        "/api/v1/worlds/import/confirm", headers=h(bootstrapped_client), json={"token": "not-a-real-token-42"}
    )
    assert res.status_code == 404
    assert code(res) == "import_expired"


def test_a_file_that_is_not_a_lorebook_is_a_refusal_with_a_reason(bootstrapped_client):
    res = preview(bootstrapped_client, {"settings": {"theme": "dark"}})
    assert res.status_code == 400
    assert code(res) == "not_a_lorebook"
    assert "settings" in res.json()["error"]["message"]


def test_a_card_file_is_accepted_here_because_it_carries_a_book(bootstrapped_client):
    res = preview(bootstrapped_client, CARD_WITH_BOOK)
    assert res.status_code == 201, res.text
    assert res.json()["preview"]["origin"] == "character_book"


def test_a_pending_preview_cannot_be_confirmed_twice(bootstrapped_client):
    c = bootstrapped_client
    token = preview(c, WORLD_INFO_V1).json()["token"]
    first = c.post("/api/v1/worlds/import/confirm", headers=h(c), json={"token": token})
    assert first.status_code == 201
    second = c.post("/api/v1/worlds/import/confirm", headers=h(c), json={"token": token})
    assert second.status_code == 404


def test_the_lore_endpoints_carry_the_new_fields(bootstrapped_client):
    c = bootstrapped_client
    world_id = c.post("/api/v1/worlds", headers=h(c), json={"name": "Handmade"}).json()["id"]
    created = c.post(
        f"/api/v1/worlds/{world_id}/lore",
        headers=h(c),
        json={"title": "The bell", "content": "It rings first.", "keys": ["bell"], "constant": True},
    ).json()
    assert created["keys"] == ["bell"]
    assert created["constant"] is True
    assert created["enabled"] is True
    assert created["unmodelled"] == []

    edited = c.put(
        f"/api/v1/worlds/{world_id}/lore/{created['id']}",
        headers=h(c),
        json={"title": "The bell", "content": "It rings first.", "keys": [], "enabled": False},
    ).json()
    assert edited["keys"] == []
    assert edited["enabled"] is False
    assert edited["constant"] is False, "PUT is a whole entry, not a patch"


def test_the_import_routes_are_documented():
    app = FastAPI()
    app.include_router(worlds_api.router, prefix="/api/v1")
    paths = {path for path in app.openapi()["paths"]}
    assert "/api/v1/worlds/import" in paths
    assert "/api/v1/worlds/import/confirm" in paths
