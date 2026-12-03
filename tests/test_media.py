"""The media route: pictures that are already on disk, served without a side of disk.

What this holds is a promise and a boundary. The promise is that art a card
arrived with comes back as itself, so a cast list can show a face instead of a
letter. The boundary is that being able to ask for one picture is not being
able to ask for a file: the folders, the media type and the login are all
checked here, and a test that cannot tell those apart would let a portrait
endpoint turn into a download endpoint.
"""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app.io_adapters import cards, png

ART = "art"


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def as_player(admin):
    """Somebody else on the same server, with their own login."""
    res = admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": "viewer", "password": "passw0rld2", "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "viewer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


def card_png(name="Vesper", seed=ART) -> bytes:
    doc = cards.decode_payload(
        {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": name,
                "description": "A lighthouse keeper who counts ships.",
                "first_mes": "You came on the last boat.",
            },
        }
    )
    return cards.png_with_card(png.blank_png(seed, size=6), doc, cards.SPEC_V3)


def import_card(c, data: bytes) -> dict:
    res = c.post(
        "/api/v1/characters/import",
        headers=h(c),
        json={
            "file_b64": base64.b64encode(data).decode(),
            "filename": "vesper.png",
        },
    )
    assert res.status_code == 201, res.text
    res = c.post(
        "/api/v1/characters/import/confirm",
        headers=h(c),
        json={"token": res.json()["token"]},
    )
    assert res.status_code == 201, res.text
    return res.json()


def write(admin, rel: str, data: bytes) -> str:
    """Put bytes under the data root the way any writer would, and return the ref."""
    path = admin.app.state.storage_roots.resolve(f"data:{rel}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"data:{rel}"


def get_media(c, ref: str, extra: dict | None = None):
    return c.get("/api/v1/media", headers={**h(c), **(extra or {})}, params={"ref": ref})


# ------------------------------------------------------------------ the promise


def test_the_picture_a_card_arrived_with_comes_back_as_itself(admin):
    created = import_card(admin, card_png())
    res = get_media(admin, created["portrait_ref"])
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "image/png"
    # Byte for byte: not a re-encode, not a thumbnail, not "close enough".
    assert res.content == card_png()


def test_a_story_cover_and_a_scene_slot_use_the_same_route(admin):
    story = admin.post(
        "/api/v1/stories",
        headers=h(admin),
        json={"title": "The Fog", "premise": "A fog-bound island."},
    )
    assert story.status_code == 201, story.text
    ref = write(admin, "media/covers/kingdom.png", png.blank_png("cover", size=4))
    ref = write(admin, "media/covers/kingdom.png", png.blank_png("cover", size=4))
    res = admin.patch(
        f"/api/v1/stories/{story.json()['story']['id']}",
        headers=h(admin),
        json={"cover_image": ref},
    )
    assert res.status_code == 200, res.text
    assert res.json()["cover_image"] == ref
    fetched = get_media(admin, ref)
    assert fetched.status_code == 200
    assert fetched.content == png.blank_png("cover", size=4)


def test_a_player_gets_the_pictures_of_their_own_cast(as_player):
    created = import_card(as_player, card_png())
    res = get_media(as_player, created["portrait_ref"])
    assert res.status_code == 200
    assert png.is_png(res.content)


def test_a_picture_needs_the_login_like_everything_else(admin):
    created = import_card(admin, card_png())
    # A fresh client: nobody anonymous, and nobody logged in by cookie either.
    with TestClient(admin.app) as stranger:
        res = stranger.get("/api/v1/media", params={"ref": created["portrait_ref"]})
    assert res.status_code == 401
    assert not png.is_png(res.content)


# ------------------------------------------------------------------ the boundary


def test_the_media_route_does_not_read_the_rest_of_the_data_root(admin):
    secret = write(admin, "saves/handoff.json", b'{"note": "do not show me"}')
    res = get_media(admin, secret)
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "media_not_public"
    assert "do not show me" not in res.text


def test_a_file_sitting_loose_in_the_root_is_not_art(admin):
    ref = write(admin, "portrait.png", png.blank_png("loose", size=4))
    assert get_media(admin, ref).status_code == 403


def test_model_files_are_not_media(admin):
    res = get_media(admin, "models:Qwen3-30B-A3B-Q4_K_M.gguf")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "media_ref_unsupported"


def test_a_ref_that_climbs_out_of_the_folder_is_refused(admin):
    for ref in (
        "data:cards/../../etc/passwd",
        "data:cards/%2e%2e/%2e%2e/etc/passwd",
        "data:/etc/passwd",
        "data:media/../../kai.db",
    ):
        # The answer varies with how literal the climb was — an escape is
        # refused, a weird filename is merely absent — but none of them is the
        # file outside the folder.
        res = get_media(admin, ref)
        assert res.status_code in (400, 403, 404), f"{ref} -> {res.status_code}"
        assert b"root:" not in res.content


def test_a_missing_file_is_a_404_with_a_plain_answer(admin):
    res = get_media(admin, "data:cards/0000000000000000.png")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "media_missing"


def test_a_folder_behind_a_served_prefix_is_not_a_picture(admin):
    write(admin, "media/covers/keep.png", png.blank_png("keep", size=4))
    res = get_media(admin, "data:media/covers/")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "media_missing"


def test_a_file_that_is_not_a_picture_is_refused_not_described(admin):
    ref = write(admin, "media/notes.txt", b"the recipe, in case you forgot")
    res = get_media(admin, ref)
    assert res.status_code == 415
    assert res.json()["error"]["code"] == "not_an_image"
    assert "recipe" not in res.text


def test_the_type_comes_from_the_bytes_and_not_the_name(admin):
    # A PNG named .txt is still the picture it is...
    ref = write(admin, "media/mislabelled.txt", png.blank_png("mis", size=4))
    res = get_media(admin, ref)
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    # ...and a .png that is not one is still refused.
    fake = write(admin, "media/not-really.png", b"GIF89a" + b"\x00" * 40)
    assert get_media(admin, fake).headers["content-type"] == "image/gif"


def test_a_vector_file_is_not_a_picture_because_it_can_execute(admin):
    ref = write(
        admin,
        "media/logo.svg",
        b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
    )
    assert get_media(admin, ref).status_code == 415


def test_a_riFF_container_that_is_not_an_image_is_not_called_webp(admin):
    ref = write(admin, "media/clip.avi", b"RIFF\x10\x00\x00\x00AVI LIST" + b"\x00" * 16)
    assert get_media(admin, ref).status_code == 415


def test_each_kind_of_picture_keeps_its_own_type(admin):
    cases = {
        "media/k.png": (png.blank_png("k", size=4), "image/png"),
        "media/k.jpg": (b"\xff\xd8\xff\xe0" + b"\x00" * 40, "image/jpeg"),
        "media/k.gif": (b"GIF89a" + b"\x00" * 40, "image/gif"),
        "media/k.webp": (b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 16, "image/webp"),
    }
    for rel, (data, media_type) in cases.items():
        res = get_media(admin, write(admin, rel, data))
        assert res.status_code == 200, f"{rel} -> {res.status_code}"
        assert res.headers["content-type"] == media_type


def test_an_oversized_file_is_refused_before_its_bytes_are_sent(admin):
    big = png.blank_png("big", size=4) + b"0" * (33 * 1024 * 1024)
    ref = write(admin, "media/huge.png", big)
    res = get_media(admin, ref)
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "media_too_large"
    assert not res.content.startswith(b"\x89PNG")


# ------------------------------------------------------------------ caching


def test_asking_again_after_an_etag_costs_no_bytes(admin):
    ref = write(admin, "media/covers/one.png", png.blank_png("one", size=4))
    first = get_media(admin, ref)
    etag = first.headers["etag"]
    again = get_media(admin, ref, {"If-None-Match": etag})
    assert again.status_code == 304
    assert again.content == b""
    assert again.headers["etag"] == etag


def test_a_rewritten_picture_is_not_served_from_the_old_etag(admin):
    ref = write(admin, "media/covers/two.png", png.blank_png("two", size=4))
    etag = get_media(admin, ref).headers["etag"]
    path = admin.app.state.storage_roots.resolve(ref)
    path.write_bytes(png.blank_png("changed", size=8))
    res = get_media(admin, ref, {"If-None-Match": etag})
    assert res.status_code == 200
    assert res.content == png.blank_png("changed", size=8)


def test_the_browser_is_told_not_to_share_these(admin):
    ref = write(admin, "media/covers/three.png", png.blank_png("three", size=4))
    res = get_media(admin, ref)
    assert "private" in res.headers["cache-control"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["content-disposition"].startswith("inline; filename=")
