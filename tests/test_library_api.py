"""The model library over HTTP: an admin's view of this machine's files.

Two things are worth proving through the transport. One is the door — this API
names paths and deletes gigabytes, so a player must not reach any of it. The
other is that the answers stay honest about the filesystem: a scan that finds
what someone dropped in, a placement that reports *hardlink* when it linked, a
preview that describes a file without adding it to anything, a delete that does
not touch bytes unless it was told to.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from helpers import write_gguf, write_safetensors


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def as_player(admin):
    admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": "libplayer", "password": "passw0rld2", "role": "player"},
    )
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "libplayer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


def models(client):
    base = client.app.state.storage_roots.root_path("models")
    base.mkdir(parents=True, exist_ok=True)
    return base


def story_model(directory, name="llama-3-8b-heretic-Q4_K_M.gguf", label="Llama 3 8B Heretic"):
    return write_gguf(
        directory,
        name,
        [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, label),
            ("general.file_type", 4, 16),
            ("tokenizer.ggml.model", 8, "gpt2"),
        ],
    )


def scan(c, root="models"):
    res = c.post("/api/v1/library/scan", headers=h(c), json={"root": root})
    assert res.status_code == 200, res.text
    return res.json()


def assets(c, **params):
    res = c.get("/api/v1/library/assets", headers=h(c), params=params)
    assert res.status_code == 200, res.text
    return res.json()["assets"]


def test_an_empty_library_says_so_instead_of_failing(admin):
    assert assets(admin) == []
    report = admin.get("/api/v1/library/report", headers=h(admin)).json()
    assert report["assets"] == 0 and report["attention"] == []
    assert set(report["roots"]) == {"data", "models", "comfyui"}
    assert "free_bytes" in report["roots"]["models"]


def test_a_scan_catalogues_what_someone_dropped_in(admin):
    base = models(admin)
    story_model(base)
    write_safetensors(base / "comfyui", "dream.safetensors", ["model.diffusion_model.weight"])

    out = scan(admin)
    assert out["seen"] == 2 and len(out["created"]) == 2

    listed = assets(admin)
    assert {a["format"] for a in listed} == {"gguf", "diffusion-checkpoint"}
    by_engine = {a["format"]: a["engines"] for a in listed}
    assert by_engine["gguf"] == ["llamacpp"] and by_engine["diffusion-checkpoint"] == ["comfyui"]
    assert all(a["locations"][0]["present"] for a in listed)
    # The ref is what leaves the server, never an absolute path.
    assert all(a["locations"][0]["ref"].startswith(("models:", "comfyui:")) for a in listed)


def test_running_the_scan_again_changes_nothing(admin):
    story_model(models(admin))
    assert len(scan(admin)["created"]) == 1
    second = scan(admin)
    assert second["created"] == [] and second["known"] == 1
    assert len(assets(admin)) == 1


def test_one_asset_answers_for_both_of_its_locations(admin):
    base = models(admin)
    first = story_model(base / "llamacpp")
    story_model(base / "copies", name="renamed-copy.gguf")  # identical bytes
    scan(admin)
    (asset,) = assets(admin)
    assert len(asset["locations"]) == 2
    assert asset["missing_everywhere"] is False
    detail = admin.get(f"/api/v1/library/assets/{asset['id']}", headers=h(admin)).json()["asset"]
    assert detail["checksum"] == asset["checksum"]
    # The copy's own name says nothing about its quant, so the header enum answers.
    assert detail["quant"] == "q4_k"


def test_placing_known_content_links_it_instead_of_copying(admin):
    source = story_model(models(admin))
    (asset,) = scan(admin)["created"]
    res = admin.post(
        f"/api/v1/library/assets/{asset['id']}/place",
        headers=h(admin),
        json={"root": "comfyui", "path": "checkpoints/heretic.gguf"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["method"] == "hardlink"
    assert body["file"]["ref"] == "comfyui:checkpoints/heretic.gguf"

    target = admin.app.state.storage_roots.resolve(body["file"]["ref"])
    assert target.stat().st_ino == source.stat().st_ino
    assert len(assets(admin)) == 1  # still one model, now in two places


def test_placing_refuses_to_overwrite_and_to_escape(admin):
    story_model(models(admin))
    (asset,) = scan(admin)["created"]
    roots = admin.app.state.storage_roots
    taken = roots.root_path("comfyui") / "checkpoints" / "keep.gguf"
    taken.parent.mkdir(parents=True, exist_ok=True)
    taken.write_bytes(b"not yours")

    res = admin.post(
        f"/api/v1/library/assets/{asset['id']}/place",
        headers=h(admin),
        json={"root": "comfyui", "path": "checkpoints/keep.gguf"},
    )
    assert res.status_code == 409 and res.json()["error"]["code"] == "path_taken"
    assert taken.read_bytes() == b"not yours"

    escape = admin.post(
        f"/api/v1/library/assets/{asset['id']}/place",
        headers=h(admin),
        json={"root": "comfyui", "path": "../escaped.gguf"},
    )
    assert escape.status_code == 400
    assert escape.json()["error"]["code"] == "path_escape"


def test_placing_something_whose_bytes_are_gone_says_which(admin):
    path = story_model(models(admin))
    (asset,) = scan(admin)["created"]
    path.unlink()
    res = admin.post(
        f"/api/v1/library/assets/{asset['id']}/place",
        headers=h(admin),
        json={"root": "comfyui", "path": "checkpoints/heretic.gguf"},
    )
    assert res.status_code == 409 and res.json()["error"]["code"] == "no_copy_available"
    listed = assets(admin)[0]
    assert listed["missing_everywhere"] is True


def test_the_report_names_the_models_that_need_a_decision(admin):
    write_gguf(
        models(admin),
        "llama-3-8b-instruct-Q4_K_M.gguf",
        [("general.architecture", 8, "llama"), ("general.name", 8, "Llama 3 8B Instruct")],
    )
    scan(admin)
    report = admin.get("/api/v1/library/report", headers=h(admin)).json()
    assert report["by_format"] == {"gguf": 1}
    assert report["attention"][0]["why"] == ["guarded base with no de-censoring detected"]


def test_a_preview_describes_a_file_without_cataloguing_it(admin, tmp_path):
    outside = write_gguf(
        tmp_path, "somewhere-else.gguf", [("general.architecture", 8, "qwen2")]
    )
    res = admin.post("/api/v1/library/preview", headers=h(admin), json={"path": str(outside)})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["format"] == "gguf" and body["engines"] == ["llamacpp"]
    assert assets(admin) == []  # looking is not registering

    missing = admin.post(
        "/api/v1/library/preview", headers=h(admin), json={"path": str(tmp_path / "nope.gguf")}
    ).json()
    # A typo gets the same shape as an answer, so the caller never has to
    # branch on "did I get a description or an error".
    assert missing["format"] == "unknown" and missing["engines"] == []
    assert missing["notes"] == ["there is no file at that path"]


def test_forgetting_a_model_keeps_its_bytes_until_asked(admin):
    path = story_model(models(admin))
    (asset,) = scan(admin)["created"]

    res = admin.delete(f"/api/v1/library/assets/{asset['id']}", headers=h(admin))
    assert res.status_code == 200, res.text
    assert path.is_file() and assets(admin) == []

    # Forgetting a row does not delete anything, so the next scan finds the
    # bytes again — which is also how a second model joins the list.
    second = story_model(models(admin), name="second-Q5_K_M.gguf", label="Second")
    scan(admin)
    by_name = {a["display_name"]: a for a in assets(admin)}
    assert set(by_name) == {"Llama 3 8B Heretic", "Second"}

    admin.delete(
        f"/api/v1/library/assets/{by_name['Second']['id']}",
        headers=h(admin),
        params={"delete_files": True},
    )
    assert not second.exists()
    assert path.is_file()  # only the one model was asked for
    assert [a["display_name"] for a in assets(admin)] == ["Llama 3 8B Heretic"]


def test_assets_can_be_filtered_by_the_engine_that_can_load_them(admin):
    base = models(admin)
    story_model(base)
    write_safetensors(base, "vae-ft-mage.safetensors", ["vae.decoder.weight"])
    (base / "legacy.ckpt").write_bytes(b"\x80\x02cos")
    scan(admin)
    assert len(assets(admin)) == 3
    assert [a["format"] for a in assets(admin, engine="llamacpp")] == ["gguf"]
    assert [a["format"] for a in assets(admin, fmt="vae")] == ["vae"]
    # The other useful question: what is taking space and can never be loaded.
    assert [a["format"] for a in assets(admin, engine="none")] == ["torch-archive"]
    assert assets(admin, engine="llamacpp", fmt="vae") == []


def test_the_library_is_admin_only(admin, as_player):
    calls = [
        ("get", "/api/v1/library/assets", {}),
        ("get", "/api/v1/library/report", {}),
        ("post", "/api/v1/library/scan", {"json": {"root": "models"}}),
        ("post", "/api/v1/library/preview", {"json": {"path": "/tmp/whatever.gguf"}}),
        ("delete", "/api/v1/library/assets/1", {}),
    ]
    for method, url, extra in calls:
        res = getattr(as_player, method)(url, headers=h(as_player), **extra)
        assert res.status_code == 403, (method, url, res.status_code)

    with TestClient(admin.app) as anon:
        assert anon.get("/api/v1/library/assets").status_code == 401
        assert anon.post("/api/v1/library/scan", json={"root": "models"}).status_code == 401
