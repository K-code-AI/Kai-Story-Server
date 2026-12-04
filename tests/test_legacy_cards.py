"""Cards from before the card spec, which is most of the cards people own.

A character downloaded from an old Tavern install is not a `chara_card_v2`
object: it is Tavern's own character object, where the name is `char_name`, the
conversation the owner was having is filed inside the card as `chat`, and the
world that character lives in rides along as `world_book`. None of that is
exotic — it is what is sitting in people's `characters/` folders — and all of it
fails quietly in a reader built only for the spec: the import succeeds, the
library gains "Unnamed character", 412 messages vanish without a word, and the
setting that made the character make sense is nowhere.

So these tests read a legacy card the way a person would notice it: is she
called Marisol, is her world here, and did anybody tell me about the chat log.
"""

from __future__ import annotations

import base64
import io
import json
import zipfile

import pytest

from app.io_adapters import cards, lorebooks, png


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


def code(res):
    return res.json().get("error", {}).get("code")


def legacy_book() -> dict:
    return {
        "world_name": "Cape Yarrow",
        "entries": {
            "0": {
                "uid": 0,
                "key": ["lamp", "wick"],
                "keysecondary": ["trim"],
                "comment": "The lamp",
                "content": "The lamp is trimmed every four hours.",
                "constant": False,
                "disable": False,
                "order": 10,
            },
            "1": {
                "uid": 1,
                "key": [],
                "comment": "The weather",
                "content": "Weather here is a person, not a condition.",
                "constant": True,
                "disable": False,
                "order": 20,
            },
        },
    }


def carry_object(name="Marisol", messages=412, **extra) -> dict:
    """A Tavern character object as it was written before any card spec."""
    obj = {
        "char_name": name,
        "description": "Keeps the lighthouse at Cape Yarrow.",
        "personality": "Patient with strangers, not with weather.",
        "first_mes": "You're the relief? The lamp needs trimming.",
        "mes_example": "",
        "talkativeness": "0.5",
        "create_date": "2023-03-04T10:00:00.000Z",
        "char_word": "marisol",
        "avatar": "marisol.png",
        "last_msg": messages,
        "chat": [{"name": name, "msg": f"Log line {i}."} for i in range(messages)],
        "world_book": legacy_book(),
        "metadata": {"notes": ""},
    }
    obj.update(extra)
    return obj


def carry_json(**kwargs) -> bytes:
    return json.dumps(carry_object(**kwargs)).encode()


# ------------------------------------------------------------------ the name


def test_a_card_from_an_old_drawer_arrives_with_a_name():
    doc = cards.decode_payload(carry_json())
    fields = cards.character_fields(doc)
    assert fields["name"] == "Marisol"
    assert fields["greeting"].startswith("You're the relief")
    assert fields["summary"].startswith("Keeps the lighthouse")
    assert fields["source"] == "card_v1"


def test_the_reader_says_which_spelling_it_had_to_reach_for():
    doc = cards.decode_payload(carry_json())
    assert cards.LEGACY_NAME_WARNING in doc.warnings


def test_a_card_that_has_both_names_is_read_by_the_one_the_spec_defines():
    obj = carry_object()
    obj["name"] = "Marisol Okonkwo"
    doc = cards.decode_payload(json.dumps(obj))
    assert cards.character_fields(doc)["name"] == "Marisol Okonkwo"
    assert cards.LEGACY_NAME_WARNING not in doc.warnings


def test_a_card_with_no_name_anywhere_says_what_it_is():
    obj = carry_object()
    del obj["char_name"]
    doc = cards.decode_payload(json.dumps(obj))
    assert cards.character_fields(doc)["name"] == "Unnamed character"


# --------------------------------------------------------- the chat inside it


def test_a_card_carrying_its_owners_conversation_says_so():
    doc = cards.decode_payload(carry_json())
    assert any("chat log of 412 messages" in w for w in doc.warnings)
    # Reported as stored-but-unused, so the person can see the conversation is
    # in the file and simply not in Kai.
    for field in ("chat", "last_msg", "talkativeness", "char_word", "avatar"):
        assert field in doc.unacted


def test_one_message_is_a_message():
    doc = cards.decode_payload(carry_json(messages=1))
    assert any("chat log of 1 message." in w for w in doc.warnings)


def test_a_card_without_a_conversation_says_nothing_about_one():
    obj = carry_object()
    del obj["chat"]
    del obj["last_msg"]
    doc = cards.decode_payload(json.dumps(obj))
    assert not [w for w in doc.warnings if "chat log" in w]
    assert "chat" not in doc.unacted


# ------------------------------------------------------------------ the round trip


def fake_character(doc, name="Marisol Okonkwo"):
    class Ch:
        pass

    ch = Ch()
    ch.name = name
    ch.summary = "Keeps the lighthouse at Cape Yarrow."
    ch.personality = "Stubborn about the weather."
    ch.greeting = "Come in out of it."
    ch.example_dialogs = ""
    ch.tags = ["coast"]
    ch.source_meta = cards.source_meta_for(doc)
    return ch


def test_an_edited_legacy_card_does_not_disagree_with_itself():
    doc = cards.decode_payload(carry_json())
    out = cards.build_doc(fake_character(doc))
    # Two spellings of one name, and the tools that read only the old one must
    # not be told a different story than the tools that read the new one.
    assert out.data["name"] == "Marisol Okonkwo"
    assert out.data["char_name"] == "Marisol Okonkwo"


def test_the_rest_of_an_old_card_comes_back_exactly_as_it_went_in():
    doc = cards.decode_payload(carry_json())
    original = doc.data
    out = cards.build_doc(fake_character(doc))
    for key in ("talkativeness", "char_word", "avatar", "metadata", "create_date"):
        assert out.data[key] == original[key]
    assert out.data["world_book"] == legacy_book()


# ---------------------------------------------------------------- the png layer


def test_a_keyword_in_capitals_is_still_a_card():
    doc = cards.decode_payload(carry_json())
    base = cards.placeholder_png("Marisol")
    image = png.set_text(base, "CCV3", base64.b64encode(cards.encode_payload(doc, cards.SPEC_V3)))
    read = cards.card_from_png(image)
    assert cards.card_name(read) == "Marisol"
    assert read.spec == cards.SPEC_V3


def test_a_v2_chunk_in_capitals_is_still_a_card():
    doc = cards.decode_payload(carry_json())
    base = cards.placeholder_png("Marisol")
    image = png.set_text(base, "Chara", base64.b64encode(cards.encode_payload(doc, cards.SPEC_V2)))
    assert cards.card_name(cards.card_from_png(image)) == "Marisol"


def test_a_v3_asset_chunk_is_not_mistaken_for_the_card():
    base = cards.placeholder_png("Marisol")
    image = png.set_text(base, "chara-ext-asset_:turnaround", b"aGVsbG8=")
    with pytest.raises(cards.CardError) as excinfo:
        cards.card_from_png(image)
    assert excinfo.value.code == "no_card_in_png"


# ------------------------------------------------------------------- through the api


def test_the_preview_names_the_character_the_file_calls_her(bootstrapped_client):
    client = bootstrapped_client
    res = client.post(
        "/api/v1/characters/import",
        json={"file_b64": b64(carry_json()), "filename": "marisol.json"},
        headers=h(client),
    )
    assert res.status_code == 201, res.text
    preview = res.json()["preview"]
    assert preview["name"] == "Marisol"
    assert any("char_name" in w for w in preview["warnings"])
    assert "chat" in preview["unacted"]


def test_confirming_an_old_card_leaves_its_history_in_the_file(bootstrapped_client):
    client = bootstrapped_client
    res = client.post(
        "/api/v1/characters/import",
        json={"file_b64": b64(carry_json()), "filename": "marisol.json"},
        headers=h(client),
    )
    token = res.json()["token"]
    made = client.post(
        "/api/v1/characters/import/confirm", json={"token": token}, headers=h(client)
    )
    assert made.status_code == 201, made.text
    character = made.json()
    assert character["name"] == "Marisol"
    assert any("chat log" in w for w in character["card"]["warnings"])

    exported = client.get(f"/api/v1/characters/{character['id']}/export?format=json", headers=h(client))
    assert exported.status_code == 200, exported.text
    card = json.loads(exported.content)["data"]
    assert card["char_name"] == "Marisol"
    assert len(card["chat"]) == 412
    assert card["world_book"] == legacy_book()


def test_the_book_inside_an_old_card_comes_in_as_a_world(bootstrapped_client):
    client = bootstrapped_client
    res = client.post(
        "/api/v1/worlds/import",
        json={"file_b64": b64(carry_json()), "filename": "marisol.json"},
        headers=h(client),
    )
    assert res.status_code == 201, res.text
    preview = res.json()["preview"]
    assert preview["name"] == "Cape Yarrow"
    assert preview["entries"] == 2

    made = client.post(
        "/api/v1/worlds/import/confirm", json={"token": res.json()["token"]}, headers=h(client)
    )
    assert made.status_code == 201, made.text


# ------------------------------------------------------------------ in a folder


def zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path, data in entries.items():
            archive.writestr(path, data)
    return buf.getvalue()


def upload(c, raw: bytes, filename="drawer.zip"):
    res = c.post(
        "/api/v1/migration/import",
        json={"file_b64": b64(raw), "filename": filename},
        headers=h(c),
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_an_old_card_in_a_folder_brings_its_world_too(bootstrapped_client):
    client = bootstrapped_client
    plan = upload(client, zip_bytes({"characters/marisol.json": carry_json()}))
    row = plan["items"][0]
    assert row["name"] == "Marisol"
    assert row["kind"] == "character + world"
    assert row["notes"] == ["carries its lorebook (2 entries)"]

    made = client.post(
        "/api/v1/migration/import/confirm",
        json={"token": plan["token"]},
        headers=h(client),
    )
    assert made.status_code == 201, made.text
    result = made.json()
    assert result["characters"] == 1
    assert result["worlds"] == 1
    assert result["lore_entries"] == 2


def test_a_book_named_after_nothing_borrows_the_characters_name(bootstrapped_client):
    obj = carry_object()
    del obj["world_book"]["world_name"]
    book = lorebooks.parse_lorebook(json.dumps(obj))
    assert book.name == "Marisol lore"
    assert book.origin == "world_book"
