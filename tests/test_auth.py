"""Multi-user auth: sessions, bearer tokens, roles, revocation."""

from __future__ import annotations

from fastapi.testclient import TestClient


def admin_headers(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def test_login_session_cookie_and_me(bootstrapped_client):
    fresh = TestClient(bootstrapped_client.app)
    with fresh:
        res = fresh.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "supersecret123"},
        )
        assert res.status_code == 200
        assert res.json()["user"]["role"] == "admin"
        me = fresh.get("/api/v1/auth/me")
        assert me.status_code == 200
        assert me.json()["username"] == "admin"
        # logout kills the session
        assert fresh.post("/api/v1/auth/logout").status_code == 200
        assert fresh.get("/api/v1/auth/me").status_code == 401


def test_bad_credentials(bootstrapped_client):
    fresh = TestClient(bootstrapped_client.app)
    with fresh:
        res = fresh.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "wrong-one"}
        )
        assert res.status_code == 401
        assert res.json()["error"]["code"] == "bad_credentials"


def test_admin_creates_player_and_roles_are_enforced(bootstrapped_client):
    c = bootstrapped_client
    res = c.post(
        "/api/v1/users",
        headers=admin_headers(c),
        json={"username": "player1", "password": "playerpass1", "role": "player"},
    )
    assert res.status_code == 201
    assert res.json()["role"] == "player"

    fresh = TestClient(c.app)
    with fresh:
        assert (
            fresh.post(
                "/api/v1/auth/login",
                json={"username": "player1", "password": "playerpass1"},
            ).status_code
            == 200
        )
        # players cannot administer users
        assert fresh.get("/api/v1/users").status_code == 403
        # ... but they can read stories
        assert fresh.get("/api/v1/stories").status_code == 200


def test_bearer_token_lifecycle(bootstrapped_client):
    c = bootstrapped_client
    res = c.post("/api/v1/auth/tokens", json={"name": "phone"})
    assert res.status_code == 201
    body = res.json()
    token = body["token"]
    assert token.startswith("kas_")

    fresh = TestClient(c.app)
    with fresh:
        me = fresh.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        # revoke via admin's session
        res = c.delete(f"/api/v1/auth/tokens/{body['item']['id']}")
        assert res.status_code == 200
        assert (
            fresh.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
            ).status_code
            == 401
        )


def test_disable_user_revokes_everything(bootstrapped_client):
    c = bootstrapped_client
    c.post(
        "/api/v1/users",
        headers=admin_headers(c),
        json={"username": "player2", "password": "playerpass2", "role": "player"},
    )
    fresh = TestClient(c.app)
    with fresh:
        fresh.post(
            "/api/v1/auth/login",
            json={"username": "player2", "password": "playerpass2"},
        )
        assert fresh.get("/api/v1/auth/me").status_code == 200

    # admin disables player2
    users = c.get("/api/v1/users", headers=admin_headers(c)).json()
    pid = next(u["id"] for u in users if u["username"] == "player2")
    assert c.delete(f"/api/v1/users/{pid}", headers=admin_headers(c)).status_code == 200

    with TestClient(c.app) as fresh2:
        assert (
            fresh2.post(
                "/api/v1/auth/login",
                json={"username": "player2", "password": "playerpass2"},
            ).status_code
            == 403
        )


def test_login_can_issue_bearer_token(bootstrapped_client):
    fresh = TestClient(bootstrapped_client.app)
    with fresh:
        res = fresh.post(
            "/api/v1/auth/login",
            json={
                "username": "admin",
                "password": "supersecret123",
                "issue_token": True,
                "token_name": "phone-pwa",
            },
        )
        assert res.status_code == 200
        token = res.json()["access_token"]
        assert token and token.startswith("kas_")
        me = fresh.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200


def test_cors_echoes_origin(bootstrapped_client):
    res = bootstrapped_client.options(
        "/api/v1/system/info",
        headers={"Origin": "http://192.168.1.50:5173", "Access-Control-Request-Method": "GET"},
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://192.168.1.50:5173"


def test_cannot_disable_last_admin(bootstrapped_client):
    c = bootstrapped_client
    users = c.get("/api/v1/users", headers=admin_headers(c)).json()
    aid = next(u["id"] for u in users if u["username"] == "admin")
    res = c.delete(f"/api/v1/users/{aid}", headers=admin_headers(c))
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "self_disable"
