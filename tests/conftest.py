"""Test fixtures: isolated KAI_HOME per test, migrations applied for real."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def hermetic_services(monkeypatch):
    """No test may touch the real Basalt or the real ComfyUI.

    The scheduler and the engine default to the live addresses on the card, so
    a suite that booted the app and finished a turn would sleep the real
    Basalt and free the real ComfyUI — and leave them that way until a hand
    killed ComfyUI and sent a wake. Point both at a dead port: a handoff then
    finds nothing to hand off to, pays nothing, and touches nothing.
    """
    monkeypatch.setenv("KAI_COMFY_URL", "http://127.0.0.1:9")
    from app.runtime import gpu as gpu_mod

    monkeypatch.setattr(gpu_mod, "DEFAULT_BASALT_URL", "http://127.0.0.1:9")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    home_dir = tmp_path / "kai-home"
    monkeypatch.setenv("KAI_HOME", str(home_dir))
    import app.core.config as config_mod

    config_mod.get_settings.cache_clear()
    yield home_dir
    config_mod.get_settings.cache_clear()


@pytest.fixture()
def app_obj(home):
    from app.core.config import Settings
    from app.main import create_app

    settings = Settings(home=home, run_migrations=True, cookie_secure=False)
    return create_app(settings)


@pytest.fixture()
def client(app_obj):
    with TestClient(app_obj) as c:
        yield c


def bootstrap(client, username="admin", password="supersecret123"):
    """Run wizard steps 2–3: choose roots, create admin, complete setup.

    Returns the bearer token of the admin (for WS / API tests)."""
    roots_dir = client.app.state.settings.home.parent / "chosen-roots"
    res = client.put(
        "/api/v1/system/storage",
        json={
            "data": str(roots_dir / "data"),
            "models": str(roots_dir / "models"),
            "comfyui": str(roots_dir / "comfyui"),
        },
    )
    assert res.status_code == 200, res.text
    res = client.post(
        "/api/v1/setup/admin", json={"username": username, "password": password}
    )
    assert res.status_code == 201, res.text
    # session cookie is set on this client now; also mint a bearer token
    res = client.post("/api/v1/auth/tokens", json={"name": "test"})
    assert res.status_code == 201, res.text
    token = res.json()["token"]
    res = client.post("/api/v1/setup/complete")
    assert res.status_code == 200, res.text
    return token


@pytest.fixture()
def bootstrapped_client(client):
    token = bootstrap(client)
    client.admin_token = token  # type: ignore[attr-defined]
    return client


@pytest.fixture()
def player_client(bootstrapped_client):
    """Somebody else on the same server, with their own login and no admin rights."""
    admin = bootstrapped_client
    res = admin.post(
        "/api/v1/users",
        headers={"Authorization": f"Bearer {admin.admin_token}"},
        json={"username": "viewer", "password": "passw0rld2", "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "viewer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        yield player
