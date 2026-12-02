from __future__ import annotations


def test_healthz(client):
    res = client.get("/healthz")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_system_info_prebootstrap(client):
    res = client.get("/api/v1/system/info")
    assert res.status_code == 200
    body = res.json()
    assert body["setup_complete"] is False
    assert body["has_users"] is False


def test_protected_before_bootstrap(client):
    # With no users yet, player APIs are still closed.
    res = client.get("/api/v1/stories")
    assert res.status_code == 401
    body = res.json()
    assert body["error"]["code"] == "auth_required"


def test_openapi_contract_available(client):
    res = client.get("/openapi.json")
    assert res.status_code == 200
    spec = res.json()
    assert spec["info"]["title"] == "Kai-Story Server"
    for path in (
        "/api/v1/system/info",
        "/api/v1/auth/login",
        "/api/v1/stories",
        "/api/v1/users",
    ):
        assert path in spec["paths"], path
