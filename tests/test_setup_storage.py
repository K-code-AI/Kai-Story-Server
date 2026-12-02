"""Wizard steps 1–3 + storage roots + the relative-path rule."""

from __future__ import annotations

import pytest

from app.storage.roots import StorageError, StorageRoots


def test_preflight_report_shape(client):
    res = client.post("/api/v1/system/preflight")
    assert res.status_code == 200
    body = res.json()
    assert body["overall"] in ("ok", "warn", "fail")
    ids = {c["id"] for c in body["checks"]}
    assert {"gpu", "ram", "cpu", "disk", "python", "sqlite"} <= ids
    for check in body["checks"]:
        assert check["status"] in ("ok", "warn", "fail")
        assert check["detail"]


def test_storage_prebootstrap_is_public_and_unchosen(client):
    res = client.get("/api/v1/system/storage")
    assert res.status_code == 200
    body = res.json()
    assert set(body["roots"]) == {"data", "models", "comfyui"}
    assert body["roots_all_chosen"] is False


def test_storage_requires_absolute_paths(client):
    res = client.put("/api/v1/system/storage", json={"data": "relative/path"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "not_absolute"


def test_wizard_flow_and_relock(bootstrapped_client):
    c = bootstrapped_client
    res = c.get("/api/v1/system/info")
    assert res.json()["setup_complete"] is True
    # After bootstrap, system config is admin-gated: anonymous is rejected.
    anon = c.app  # noqa: F841 (keep reference explicit)
    from fastapi.testclient import TestClient

    with TestClient(c.app) as fresh:
        assert fresh.get("/api/v1/system/storage").status_code == 401
        assert fresh.post("/api/v1/system/preflight").status_code == 401
        # ... but the admin bearer token still works.
        h = {"Authorization": f"Bearer {c.admin_token}"}
        assert fresh.get("/api/v1/system/storage", headers=h).status_code == 200


def test_double_bootstrap_blocked(bootstrapped_client):
    from fastapi.testclient import TestClient

    with TestClient(bootstrapped_client.app) as fresh:
        res = fresh.post(
            "/api/v1/setup/admin", json={"username": "evil", "password": "evilpass123"}
        )
        assert res.status_code == 409
        assert res.json()["error"]["code"] == "already_bootstrapped"


def test_roots_persist_across_reload(tmp_path):
    cfg = tmp_path / "storage.json"
    roots = StorageRoots.load(cfg, tmp_path / "home")
    roots.roots["models"].path = tmp_path / "big-drive"
    roots.roots["models"].chosen = True
    roots.save()
    reloaded = StorageRoots.load(cfg, tmp_path / "home")
    assert reloaded.roots["models"].path == tmp_path / "big-drive"
    assert reloaded.roots["models"].chosen is True
    assert reloaded.roots["data"].chosen is False


def test_relative_path_rule_resolves(tmp_path):
    roots = StorageRoots.load(tmp_path / "storage.json", tmp_path / "home")
    p = roots.resolve("models:qwen3-30b/model.gguf")
    assert p == (tmp_path / "home" / "models" / "qwen3-30b" / "model.gguf")


@pytest.mark.parametrize(
    "bad_ref",
    [
        "just/relative/path",          # no root prefix
        "models:/etc/passwd",          # absolute relative part
        "models:../../etc/passwd",     # traversal
        "models:ok/../..",             # traversal mid-path
        "elsewhere:something",         # unknown root
        "models:",                     # empty relative part
    ],
)
def test_relative_path_rule_rejects(tmp_path, bad_ref):
    roots = StorageRoots.load(tmp_path / "storage.json", tmp_path / "home")
    with pytest.raises(StorageError):
        roots.resolve(bad_ref)


def test_relativize_roundtrip(tmp_path):
    roots = StorageRoots.load(tmp_path / "storage.json", tmp_path / "home")
    base = roots.root_path("data")
    base.mkdir(parents=True, exist_ok=True)
    target = base / "images" / "scene-01.png"
    ref = roots.relativize("data", target)
    assert ref == "data:images/scene-01.png"
    assert roots.resolve(ref) == target
