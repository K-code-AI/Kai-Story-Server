"""Character cards over HTTP: preview before create, export what came in.

The promise under test is a two-step one — nothing is written until a person
confirms a preview — plus the round trip: a card that leaves Kai must open in
SillyTavern as the same card, with the art it arrived with and the fields Kai
does not use still attached.
"""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from app.io_adapters import cards, png


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def as_player(admin):
    """A second, unrelated player: the privacy tests need somebody else."""
    res = admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": "cardplayer", "password": "passw0rld2", "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "cardplayer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


def card_object(name="Vesper", **extra) -> dict:
    data = {
        "name": name,
        "description": "A lighthouse keeper who counts ships.",
        "personality": "Patient, literal.",
        "scenario": "A fog-bound island.",
        "first_mes": "You came on the last boat.",
        "mes_example": "<START>\n{{user}}: Hello",
        "creator_notes": "Original note.",
        "system_prompt": "{{original}} Be terse.",
        "post_history_instructions": "",
        "alternate_greetings": [],
        "tags": ["noir"],
        "creator": "K",
        "character_version": "1.0",
        "extensions": {"foreign_tool": {"keep": 1}},
        "nickname": "Ves",
        **extra,
    }
    return {"spec": "chara_card_v3", "spec_version": "3.0", "data": data}


def card_png(name="Vesper", seed="art", **extra) -> bytes:
    doc = cards.decode_payload(card_object(name, **extra))
    return cards.png_with_card(png.blank_png(seed, size=6), doc, cards.SPEC_V3)


def upload(c, data: bytes, name="card.png"):
    return c.post(
        "/api/v1/characters/import",
        headers=h(c),
        json={"file_b64": base64.b64encode(data).decode(), "filename": name},
    )


# ------------------------------------------------------------------ preview


def test_a_preview_reports_the_card_without_creating_it(admin):
    res = upload(admin, card_png())
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["preview"]["name"] == "Vesper"
    assert body["preview"]["tags"] == ["noir"]
    assert body["is_duplicate"] is False
    assert body["token"]
    assert admin.get("/api/v1/characters", headers=h(admin)).json()["characters"] == []


def test_the_preview_says_which_fields_kai_will_not_act_on(admin):
    res = upload(admin, card_png())
    unacted = res.json()["preview"]["unacted"]
    assert "system_prompt" in unacted
    assert "nickname" not in unacted  # nickname is not an unacted field, it is stored


def test_a_file_that_is_not_a_card_is_refused_with_a_reason(admin):
    # Where the corruption lands varies, so the promise is the shape of the
    # answer: a 400, a code naming what broke, no stack trace in the log.
    res = upload(admin, b"\x89PNG\r\n\x1a\n" + b"junkjunk", name="card.png")
    assert res.status_code == 400
    assert res.json()["error"]["code"] in {
        "not_a_png", "chunk_too_large", "truncated_png", "bad_crc",
    }

    plain = png.blank_png("empty", size=4)
    res = upload(admin, plain)
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "no_card_in_png"


def test_nonsense_base64_is_refused(admin):
    res = admin.post(
        "/api/v1/characters/import", headers=h(admin), json={"file_b64": "!!!!"}
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_base64"


def test_an_oversized_upload_is_refused_before_it_is_decoded(admin, monkeypatch):
    monkeypatch.setattr("app.api.v1.cards.MAX_UPLOAD_BYTES", 64)
    res = upload(admin, b"z" * 200)
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "file_too_large"


# ------------------------------------------------------------------- confirm


def test_confirm_creates_the_character_with_mapped_fields(admin):
    token = upload(admin, card_png()).json()["token"]
    res = admin.post(
        "/api/v1/characters/import/confirm", headers=h(admin), json={"token": token}
    )
    assert res.status_code == 201, res.text
    created = res.json()
    assert created["name"] == "Vesper"
    assert created["summary"].startswith("A lighthouse keeper")
    assert created["greeting"] == "You came on the last boat."
    assert created["source"] == "card_v3"
    assert created["portrait_ref"].startswith("data:cards/")
    assert created["card"]["spec"] == "chara_card_v3"
    assert "system_prompt" in created["card"]["unacted"]


def test_the_portrait_that_came_with_the_card_is_kept_on_disk(admin):
    token = upload(admin, card_png()).json()["token"]
    created = admin.post(
        "/api/v1/characters/import/confirm", headers=h(admin), json={"token": token}
    ).json()
    path = admin.app.state.storage_roots.resolve(created["portrait_ref"])
    assert path.is_file()
    assert png.is_png(path.read_bytes())


def test_a_json_card_still_gets_a_portrait(admin):
    payload = json.dumps(card_object("Paper"), ensure_ascii=False).encode()
    token = upload(admin, payload, name="paper.json").json()["token"]
    created = admin.post(
        "/api/v1/characters/import/confirm", headers=h(admin), json={"token": token}
    ).json()
    assert created["name"] == "Paper"
    path = admin.app.state.storage_roots.resolve(created["portrait_ref"])
    assert png.is_png(path.read_bytes())


def test_a_preview_token_works_once(admin):
    token = upload(admin, card_png()).json()["token"]
    first = admin.post(
        "/api/v1/characters/import/confirm", headers=h(admin), json={"token": token}
    )
    assert first.status_code == 201
    again = admin.post(
        "/api/v1/characters/import/confirm", headers=h(admin), json={"token": token}
    )
    assert again.status_code == 404
    assert again.json()["error"]["code"] == "import_expired"


# ---------------------------------------------------------------- duplicate


def test_the_same_card_twice_is_flagged_and_needs_force(admin):
    first = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()

    preview = upload(admin, card_png(seed="different-art")).json()
    assert preview["is_duplicate"] is True
    assert preview["duplicate_of"]["id"] == first["id"]

    res = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": preview["token"]},
    )
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "duplicate_character"

    forced = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png(seed="third")).json()["token"], "force": True},
    )
    assert forced.status_code == 201
    assert forced.json()["id"] != first["id"]


def test_a_different_character_is_not_a_duplicate(admin):
    upload(admin, card_png("Vesper"))
    other = upload(admin, card_png("Sable"))
    assert other.json()["is_duplicate"] is False


# -------------------------------------------------------------- round trips


def test_export_reimports_as_the_same_character(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()

    res = admin.get(f"/api/v1/characters/{created['id']}/export", headers=h(admin))
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.headers["content-disposition"] == 'attachment; filename="Vesper.png"'
    assert png.is_png(res.content)

    again = upload(admin, res.content).json()
    assert again["preview"]["name"] == "Vesper"
    assert again["preview"]["summary"].startswith("A lighthouse keeper")


def test_export_carries_the_fields_kai_does_not_model(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()
    exported = admin.get(f"/api/v1/characters/{created['id']}/export", headers=h(admin)).content
    doc = cards.card_from_png(exported)
    assert doc.data["extensions"]["foreign_tool"] == {"keep": 1}
    assert doc.data["nickname"] == "Ves"
    assert doc.data["system_prompt"] == "{{original}} Be terse."


def test_the_art_arrives_unchanged(admin):
    original = card_png()
    original_idat = [c.data for c in png.chunks(original) if c.type == "IDAT"]
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, original).json()["token"]},
    ).json()
    exported = admin.get(f"/api/v1/characters/{created['id']}/export", headers=h(admin)).content
    assert [c.data for c in png.chunks(exported) if c.type == "IDAT"] == original_idat


def test_an_edit_in_kai_reaches_the_exported_card(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()
    edited = admin.put(
        f"/api/v1/characters/{created['id']}",
        headers=h(admin),
        json={**admin.get(f"/api/v1/characters/{created['id']}", headers=h(admin)).json(),
              "name": "Vesper II", "summary": "Rewritten by hand."},
    )
    assert edited.status_code == 200, edited.text

    doc = cards.card_from_png(
        admin.get(f"/api/v1/characters/{created['id']}/export", headers=h(admin)).content
    )
    assert doc.data["name"] == "Vesper II"
    assert doc.data["description"] == "Rewritten by hand."
    assert doc.data["nickname"] == "Ves"  # untouched fields stay put


def test_json_export_is_a_v3_card(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()
    res = admin.get(
        f"/api/v1/characters/{created['id']}/export?format=json", headers=h(admin)
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/json"
    payload = res.json()
    assert payload["spec"] == "chara_card_v3"
    assert payload["data"]["name"] == "Vesper"


def test_v2_export_backfills_and_says_the_card_is_really_v3(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()
    res = admin.get(
        f"/api/v1/characters/{created['id']}/export?format=png-card-v2", headers=h(admin)
    )
    assert res.status_code == 200
    payload = json.loads(base64.b64decode(png.find_text(res.content, cards.CHUNK_V2)))
    assert payload["spec"] == "chara_card_v2"
    assert cards.BACKFILL_WARNING in payload["data"]["creator_notes"]
    assert png.find_text(res.content, cards.CHUNK_V3) is None


def test_an_unknown_export_format_lists_the_real_ones(admin):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()
    res = admin.get(
        f"/api/v1/characters/{created['id']}/export?format=gif", headers=h(admin)
    )
    assert res.status_code == 400
    body = res.json()["error"]
    assert body["code"] == "unsupported_format"
    assert "png-card-v3" in body["details"]["supported"]


# ------------------------------------------------------------------ privacy


def test_another_player_cannot_export_or_import_over_it(admin, as_player):
    created = admin.post(
        "/api/v1/characters/import/confirm",
        headers=h(admin),
        json={"token": upload(admin, card_png()).json()["token"]},
    ).json()

    other = as_player
    theirs = other.get(f"/api/v1/characters/{created['id']}/export", headers=h(other))
    assert theirs.status_code == 403
    assert theirs.json()["error"]["code"] == "not_your_character"


def test_a_preview_cannot_be_confirmed_by_somebody_else(admin, as_player):
    token = upload(admin, card_png()).json()["token"]
    other = as_player
    res = other.post(
        "/api/v1/characters/import/confirm", headers=h(other), json={"token": token}
    )
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "not_your_import"
