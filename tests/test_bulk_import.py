"""A whole folder in one upload.

The interesting cases here are not "does zipfile parse" — they are the two ways
a stranger's archive can hurt you and the one way it can waste your evening. The
hurt: an entry whose name climbs out of the archive, and an entry whose header
says twenty bytes and whose bytes say five thousand. The waste: a real folder,
which is ninety cards plus `__MACOSX`, plus a folder of portraits that were never
cards, plus the preset you did not mean to include — and if the import says
nothing about the last three, you cannot tell an empty library from a skipped
one.

So the tests read the manifest as a person reads it: what will arrive, what is
already here, and why each passed-over file was passed over.
"""

from __future__ import annotations

import base64
import io
import json
import stat
import struct
import zipfile
from contextlib import contextmanager

from fastapi.testclient import TestClient

from app.io_adapters import cards, png

BOOK = {
    "world_name": "Ashfall Reach",
    "description": "A drowned coast.",
    "entries": {
        "0": {
            "uid": 0,
            "key": ["tide-priest"],
            "comment": "Who holds a harbour",
            "content": "A tide-priest owns the harbour.",
            "constant": False,
            "disable": False,
            "order": 10,
        },
        "1": {
            "uid": 1,
            "key": [],
            "comment": "Salt is currency",
            "content": "Nothing is bought with coin here.",
            "constant": True,
            "disable": False,
            "order": 20,
        },
    },
}


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


def code(res):
    return res.json().get("error", {}).get("code")


def card_object(name="Vesper", **extra) -> dict:
    data = {
        "name": name,
        "description": "Runs the last boat out of Ashfall.",
        "personality": "Quiet, exacting.",
        "first_mes": "You came on the last boat.",
        "mes_example": "",
        "creator_notes": "",
        "system_prompt": "",
        "post_history_instructions": "",
        "alternate_greetings": [],
        "tags": ["noir"],
        "creator": "K",
        "character_version": "1.0",
        "extensions": {},
        **extra,
    }
    return {"spec": "chara_card_v3", "spec_version": "3.0", "data": data}


def card_json(name="Vesper", **extra) -> bytes:
    return json.dumps(card_object(name, **extra)).encode()


def card_png(name="Vesper", seed="art") -> bytes:
    doc = cards.decode_payload(card_object(name))
    return cards.png_with_card(png.blank_png(seed, size=6), doc, cards.SPEC_V3)


def zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, data in entries.items():
            zf.writestr(path, data)
    return buf.getvalue()


def zip_entries(build) -> bytes:
    """A zip whose entries need the low-level API (odd names, odd headers)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        build(zf)
    return buf.getvalue()


def claim_smaller(raw: bytes, claimed: int) -> bytes:
    """Rewrite one member's declared size, leaving the real bytes behind it.

    This is the zip bomb's signature: the header is a promise somebody can lie
    about, and a reader that trusts it allocates whatever the lie says.
    """
    out = bytearray(raw)
    local = out.find(b"PK\x03\x04")
    central = out.find(b"PK\x01\x02")
    assert local >= 0 and central >= 0
    out[local + 22 : local + 26] = struct.pack("<I", claimed)
    out[central + 24 : central + 28] = struct.pack("<I", claimed)
    return bytes(out)


def seed_card(c, raw: bytes, name="card.json") -> dict:
    """One card through the single-file door, so duplicates have something to match."""
    res = c.post(
        "/api/v1/characters/import",
        headers=h(c),
        json={"file_b64": base64.b64encode(raw).decode(), "filename": name},
    )
    assert res.status_code == 201, res.text
    done = c.post(
        "/api/v1/characters/import/confirm", headers=h(c), json={"token": res.json()["token"]}
    )
    assert done.status_code == 201, done.text
    return done.json()


def upload(c, raw: bytes, name="library.zip"):
    return c.post(
        "/api/v1/migration/import",
        headers=h(c),
        json={"file_b64": base64.b64encode(raw).decode(), "filename": name},
    )


def confirm(c, token: str, **body):
    return c.post(
        "/api/v1/migration/import/confirm", headers=h(c), json={"token": token, **body}
    )


def preview(c, entries: dict[str, bytes]) -> dict:
    res = upload(c, zip_bytes(entries))
    assert res.status_code == 201, res.text
    return res.json()


def mine(c):
    chars = c.get("/api/v1/characters", headers=h(c)).json()["characters"]
    worlds = c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]
    return chars, worlds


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


# ------------------------------------------------------------------- the manifest


def test_a_folder_arrives_as_rows_not_as_one_big_maybe(bootstrapped_client):
    c = bootstrapped_client
    body = preview(
        c,
        {
            "characters/vesper.png": card_png("Vesper"),
            "characters/ondre.json": card_json("Ondre"),
            "worlds/ashfall.json": json.dumps(BOOK),
        },
    )
    assert body["counts"] == {
        "characters": 2,
        "worlds": 1,
        "lore_entries": 2,
        "already_here": 0,
        "passed_over": 0,
    }
    # Names from inside the files, not from the paths: a manifest that says
    # `characters/ondre.json` is not something a person can recognise.
    assert {i["name"] for i in body["items"]} == {"Vesper", "Ondre", "Ashfall Reach"}
    assert mine(c) == ([], [])

    res = confirm(c, body["token"])
    assert res.status_code == 201, res.text
    out = res.json()
    assert out["characters"] == 2 and out["worlds"] == 1 and out["lore_entries"] == 2
    assert "2 characters" in out["message"] and "1 worlds (2 lore entries)" in out["message"]
    chars, worlds = mine(c)
    assert sorted(x["name"] for x in chars) == ["Ondre", "Vesper"]
    assert [w["name"] for w in worlds] == ["Ashfall Reach"]
    assert worlds[0]["lore_count"] == 2


def test_a_preview_creates_nothing(bootstrapped_client):
    c = bootstrapped_client
    preview(c, {"a.png": card_png("Vesper"), "b.json": json.dumps(BOOK)})
    assert mine(c) == ([], [])


def test_a_picture_is_named_as_a_picture(bootstrapped_client):
    c = bootstrapped_client
    body = preview(
        c,
        {
            "portraits/vesper.jpg": b"\xff\xd8\xff\xe0 not really a jpeg",
            "characters/ondre.json": card_json("Ondre"),
        },
    )
    assert body["counts"]["characters"] == 1
    assert body["counts"]["passed_over"] == 1
    assert body["skipped"] == [{"path": "portraits/vesper.jpg", "reason": "a picture with no card in it"}]


def test_a_png_that_is_only_art_is_not_an_error(bootstrapped_client):
    c = bootstrapped_client
    body = preview(c, {"portraits/plain.png": png.blank_png("plain", size=6)})
    assert body["counts"]["characters"] == 0
    assert body["skipped"][0]["reason"] == "a picture with no card in it"


def test_something_that_is_neither_is_said_so(bootstrapped_client):
    c = bootstrapped_client
    body = preview(
        c,
        {
            "presets/kai-preset.json": json.dumps({"temperature": 1.1, "top_p": 0.9}),
            "list.json": json.dumps([1, 2, 3]),
            "notes/readme.txt": b"just notes",
        },
    )
    reasons = {s["path"]: s["reason"] for s in body["skipped"]}
    assert reasons["presets/kai-preset.json"] == "neither a character card nor a lorebook"
    assert reasons["list.json"] == "a JSON list or value, not a card or a book"
    assert reasons["notes/readme.txt"].endswith("Kai has no reader for")


def test_the_folder_a_computer_leaves_behind_is_passed_over(bootstrapped_client):
    c = bootstrapped_client
    body = preview(
        c,
        {
            "__MACOSX/._vesper.png": b"resource fork",
            ".DS_Store": b"finder",
            "characters/.DS_Store": b"finder",
            "characters/ondre.json": card_json("Ondre"),
        },
    )
    assert body["counts"]["characters"] == 1
    assert body["counts"]["passed_over"] == 3


def test_an_archive_inside_the_archive_waits_its_turn(bootstrapped_client):
    c = bootstrapped_client
    inner = zip_bytes({"deep/ondre.json": card_json("Deeper")})
    body = preview(c, {"outer.zip": inner, "characters/ondre.json": card_json("Ondre")})
    assert body["counts"]["characters"] == 1
    assert body["skipped"][0]["reason"].startswith("an archive inside the archive")


# ------------------------------------------------------------------- the guards


def test_an_entry_that_climbs_out_of_the_archive_refuses_the_whole_thing(bootstrapped_client):
    c = bootstrapped_client

    def build(zf):
        zf.writestr("characters/ondre.json", card_json("Ondre"))
        zf.writestr("../outside.json", card_json("Not In The Library"))

    res = upload(c, zip_entries(build))
    assert res.status_code == 400 and code(res) == "archive_path_escape"
    # Nothing was created on the way to the refusal, and nothing was written
    # anywhere: a member becomes a row under a digest, never a file under a name.
    assert mine(c) == ([], [])


def test_an_absolute_path_is_refused_too(bootstrapped_client):
    c = bootstrapped_client
    res = upload(c, zip_bytes({"/etc/hosts.json": card_json("Nope")}))
    assert res.status_code == 400 and code(res) == "archive_path_escape"


def test_windows_separators_are_normalised_not_refused(bootstrapped_client):
    c = bootstrapped_client
    res = upload(c, zip_bytes({"characters\\Ondre.png": card_png("Ondre")}))
    assert res.status_code == 201, res.text
    assert res.json()["items"][0]["path"] == "characters/Ondre.png"


def test_a_file_that_is_not_a_zip_says_so(bootstrapped_client):
    c = bootstrapped_client
    res = upload(c, b"this is a text file somebody renamed to .zip")
    assert res.status_code == 400 and code(res) == "not_a_zip"


def test_too_many_files_is_refused_before_any_of_them_are_read(
    bootstrapped_client, monkeypatch
):
    from app.io_adapters import archive

    monkeypatch.setattr(archive, "MAX_MEMBERS", 3)
    entries = {f"c{i}.json": card_json(f"Card {i}") for i in range(6)}
    res = upload(c := bootstrapped_client, zip_bytes(entries))
    assert res.status_code == 400 and code(res) == "archive_too_many_files"


def test_an_archive_that_claims_to_expand_forever_is_refused(
    bootstrapped_client, monkeypatch
):
    from app.io_adapters import archive

    monkeypatch.setattr(archive, "MAX_TOTAL_BYTES", 200)
    entries = {"c1.json": card_json("One"), "c2.json": card_json("Two")}
    res = upload(c := bootstrapped_client, zip_bytes(entries))
    assert res.status_code == 400 and code(res) == "archive_expands_too_much"


def test_a_file_bigger_than_a_card_or_a_book_is_not_read(bootstrapped_client, monkeypatch):
    from app.io_adapters import archive

    monkeypatch.setattr(archive, "MAX_MEMBER_BYTES", 200)
    res = upload(c := bootstrapped_client, zip_bytes({"big.json": card_json("Vesper", description="x" * 4000)}))
    assert res.status_code == 201, res.text
    assert res.json()["counts"]["characters"] == 0
    assert res.json()["skipped"][0]["reason"] == "bigger than 200 bytes"


def test_a_header_that_lies_about_its_size_is_stopped_at_the_cap(monkeypatch):
    """The cap is applied to the bytes, not to the promise in front of them.

    `file_size` is a claim a writer controls, so the read goes one byte past the
    limit and anything that comes back past it is a member that was never what it
    said. A whole archive cannot be forged here as easily as this reads, because
    `zipfile` checks the CRC on the way out — which is the other half of why a
    lying member never becomes a row, tested just below.
    """
    from app.io_adapters import archive

    monkeypatch.setattr(archive, "MAX_MEMBER_BYTES", 200)

    class LyingZip:
        def open(self, info):
            return io.BytesIO(b"x" * 5000)

    info = zipfile.ZipInfo("big.json")
    info.file_size = 20
    skipped: list[dict] = []
    assert archive._read_member(LyingZip(), info, "big.json", skipped) is None
    assert skipped[0]["reason"] == "bigger than its own header claimed"


def test_a_member_whose_bytes_disagree_with_its_header_never_becomes_a_row(
    bootstrapped_client,
):
    raw = claim_smaller(zip_bytes({"big.json": card_json("Vesper", description="x" * 4000)}), 20)
    res = upload(c := bootstrapped_client, raw)
    assert res.status_code == 201, res.text
    assert res.json()["counts"]["characters"] == 0
    assert "could not be read" in res.json()["skipped"][0]["reason"]


def test_a_link_to_something_outside_is_passed_over(bootstrapped_client):
    c = bootstrapped_client

    def build(zf):
        info = zipfile.ZipInfo("characters/secret.json")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/home/somebody/.ssh/id_ed25519")
        zf.writestr("characters/ondre.json", card_json("Ondre"))

    res = upload(c, zip_entries(build))
    assert res.status_code == 201, res.text
    assert res.json()["counts"]["characters"] == 1
    assert "outside the archive" in res.json()["skipped"][0]["reason"]


def test_ninety_things_is_still_one_upload(bootstrapped_client):
    """A real `characters/` folder, at the size one actually is.

    The point is not that it finishes — it is that the manifest still says one row
    per thing at that size, and that a folder which repeats itself (the same book
    exported twice, a card in `characters/` and again in `backup/`) says so instead
    of quietly doubling the library.
    """
    c = bootstrapped_client
    entries = {f"characters/c{i:02d}.json": card_json(f"Card {i}") for i in range(80)}
    entries.update({f"worlds/w{i}.json": json.dumps(BOOK) for i in range(10)})
    entries["characters/duplicate.json"] = entries["characters/c00.json"]
    entries["characters/vesper.png"] = card_png("Vesper")

    body = preview(c, entries)
    assert body["counts"]["characters"] == 81
    # Ten copies of one book are one book; the card twice is one card.
    assert body["counts"]["worlds"] == 1
    assert body["counts"]["lore_entries"] == 2
    assert body["counts"]["already_here"] == 10

    out = confirm(c, body["token"]).json()
    assert out["characters"] == 81 and out["worlds"] == 1 and out["already_there"] == 10
    chars, worlds = mine(c)
    assert len(chars) == 81 and len(worlds) == 1


# ---------------------------------------------------------------- the decisions


def test_a_card_you_already_own_is_reported_and_left_alone(bootstrapped_client):
    c = bootstrapped_client
    raw = card_json("Ondre")
    # Seeded through the single-file door on purpose: "you already have this"
    # has to mean the same thing from both doors, or a folder import is a way to
    # get a second copy of a card you imported last week.
    seeded = seed_card(c, raw, name="ondre.json")

    body = preview(c, {"ondre.json": raw, "vesper.png": card_png("Vesper")})
    by_name = {i["name"]: i for i in body["items"]}
    assert by_name["Ondre"]["already_here"] is True
    assert by_name["Vesper"]["already_here"] is False
    assert body["counts"]["already_here"] == 1

    out = confirm(c, body["token"]).json()
    assert out["characters"] == 1 and out["already_there"] == 1
    assert "left 1 you already had alone" in out["message"]
    chars, _ = mine(c)
    # The card that was already here is still one card, still the one it was.
    assert sorted(x["name"] for x in chars) == ["Ondre", "Vesper"]
    assert [x["id"] for x in chars if x["id"] == seeded["id"]] == [seeded["id"]]

    forced = confirm(c, preview(c, {"ondre.json": raw})["token"], force=True)
    assert forced.json()["characters"] == 1
    # `force` is the one decision about a folder, so the second copy is what a
    # person asked for here — not a silent merge into the card already on the shelf.
    assert sorted(x["name"] for x in mine(c)[0]) == ["Ondre", "Ondre", "Vesper"]
    assert len({x["id"] for x in mine(c)[0]}) == 3


def test_a_folder_of_things_you_already_have_is_a_refusal_not_a_green_tick(
    bootstrapped_client,
):
    c = bootstrapped_client
    body = preview(c, {"ondre.json": card_json("Ondre")})
    confirm(c, body["token"])
    again = preview(c, {"ondre.json": card_json("Ondre")})
    res = confirm(c, again["token"])
    assert res.status_code == 409 and code(res) == "nothing_imported"
    # The preview survives the refusal, because "bring them in anyway" is the
    # same token with force on it.
    assert confirm(c, again["token"], force=True).status_code == 201


def test_a_card_that_carries_its_book_bring_both(bootstrapped_client):
    c = bootstrapped_client
    doc = card_object("Vesper")
    doc["data"]["character_book"] = {
        "entries": {
            "0": {
                "uid": 0,
                "key": ["boat"],
                "comment": "The last boat",
                "content": "One boat leaves Ashfall, and it leaves early.",
                "constant": False,
                "disable": False,
            }
        }
    }
    body = preview(c, {"vesper.json": json.dumps(doc)})
    assert body["counts"]["characters"] == 1 and body["counts"]["worlds"] == 1
    item = body["items"][0]
    assert item["kind"] == "character + world"
    assert item["notes"] == ["carries its lorebook (1 entries)"]

    out = confirm(c, body["token"]).json()
    assert out["characters"] == 1 and out["worlds"] == 1 and out["lore_entries"] == 1
    _, worlds = mine(c)
    book = c.get(f"/api/v1/worlds/{worlds[0]['id']}", headers=h(c)).json()
    assert book["lore"][0]["keys"] == ["boat"]


def test_the_art_on_a_card_survives_the_folder(bootstrapped_client):
    c = bootstrapped_client
    confirm(c, preview(c, {"vesper.png": card_png("Vesper")})["token"])
    character = mine(c)[0][0]
    assert character["portrait_ref"]
    path = c.app.state.storage_roots.resolve(character["portrait_ref"])
    assert path.is_file() and png.is_png(path.read_bytes())


def test_somebody_elses_preview_is_not_a_door(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    token = preview(c, {"ondre.json": card_json("Ondre")})["token"]
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        res = viewer.post(
            "/api/v1/migration/import/confirm", headers=h(viewer), json={"token": token}
        )
        assert res.status_code == 403 and code(res) == "not_your_import"
    assert mine(c) == ([], [])


def test_a_player_gets_their_own_library_from_a_folder(bootstrapped_client):
    c = bootstrapped_client
    make_player(c)
    make_player(c, username="other", password="passw0rld3")
    with as_player(c.app, "viewer", "passw0rld2") as viewer:
        res = viewer.post(
            "/api/v1/migration/import",
            headers=h(viewer),
            json={
                "file_b64": base64.b64encode(zip_bytes({"ondre.json": card_json("Ondre")})).decode(),
                "filename": "mine.zip",
            },
        )
        assert res.status_code == 201, res.text
        done = viewer.post(
            "/api/v1/migration/import/confirm",
            headers=h(viewer),
            json={"token": res.json()["token"]},
        )
        assert done.status_code == 201, done.text
        brought = viewer.get("/api/v1/characters", headers=h(viewer)).json()["characters"]
        assert [x["name"] for x in brought] == ["Ondre"]
    # A second player did not just get somebody else's folder.
    with as_player(c.app, "other", "passw0rld3") as other:
        assert other.get("/api/v1/characters", headers=h(other)).json()["characters"] == []
