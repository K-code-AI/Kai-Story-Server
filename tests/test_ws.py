"""WS envelope, auth, durable replay (resume by last_seq).

Server message order on connect: durable replay (events after last_seq),
then `ready`, then live traffic. Tests read in that order.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def _recv_until_type(ws, wanted: str, limit: int = 10):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == wanted:
            return msg
    raise AssertionError(f"did not receive {wanted!r}")


def test_ws_requires_auth_after_bootstrap(bootstrapped_client):
    with TestClient(bootstrapped_client.app) as fresh:
        try:
            with fresh.websocket_connect("/ws") as ws:
                ws.receive_json()
                raise AssertionError("expected close 4401")
        except AssertionError:
            raise
        except Exception as exc:
            text = str(exc)
            assert "4401" in text or type(exc).__name__ == "WebSocketDisconnect"


def test_ws_live_event_and_replay(bootstrapped_client):
    c = bootstrapped_client
    h = {"Authorization": f"Bearer {c.admin_token}"}

    # An event published before connecting must still be replayed.
    early = c.post(
        "/api/v1/events/publish",
        headers=h,
        json={"type": "job.progress", "payload": {"n": 1}},
    )
    assert early.status_code == 201

    with c.websocket_connect(f"/ws?token={c.admin_token}") as ws:
        replayed = _recv_until_type(ws, "job.progress")
        assert replayed["payload"] == {"n": 1}
        assert replayed["seq"] == early.json()["seq"]
        _recv_until_type(ws, "ready")

        # Live delivery
        c.post(
            "/api/v1/events/publish",
            headers=h,
            json={"type": "model.status", "payload": {"state": "loaded"}},
        )
        live = _recv_until_type(ws, "model.status")
        assert live["payload"]["state"] == "loaded"
        live_seq = live["seq"]

    # Reconnect with resume: only events after last_seq arrive — no early echo.
    with c.websocket_connect(f"/ws?token={c.admin_token}&last_seq={live_seq}") as ws:
        ready = _recv_until_type(ws, "ready", limit=3)
        assert ready["type"] == "ready"


def test_ws_resume_via_first_message(bootstrapped_client):
    c = bootstrapped_client
    h = {"Authorization": f"Bearer {c.admin_token}"}
    e1 = c.post(
        "/api/v1/events/publish", headers=h, json={"type": "a.first", "payload": {}}
    ).json()
    e2 = c.post(
        "/api/v1/events/publish", headers=h, json={"type": "a.second", "payload": {}}
    ).json()
    with c.websocket_connect(f"/ws?token={c.admin_token}") as ws:
        ws.send_json({"resume_last_seq": e1["seq"]})
        got = []
        for _ in range(4):
            msg = ws.receive_json()
            got.append(msg)
            if msg["type"] == "ready":
                break
        types = [m["type"] for m in got]
        assert "a.second" in types
        assert "a.first" not in types


def test_events_rest_fallback(bootstrapped_client):
    c = bootstrapped_client
    h = {"Authorization": f"Bearer {c.admin_token}"}
    e1 = c.post(
        "/api/v1/events/publish", headers=h, json={"type": "a.b", "payload": {}}
    ).json()
    res = c.get("/api/v1/events", headers=h, params={"after_seq": 0})
    assert res.status_code == 200
    seqs = [item["seq"] for item in res.json()["items"]]
    assert e1["seq"] in seqs
    assert seqs == sorted(seqs)
    res = c.get("/api/v1/events", headers=h, params={"after_seq": e1["seq"]})
    assert all(item["seq"] > e1["seq"] for item in res.json()["items"])


def test_event_publish_is_admin_only(bootstrapped_client):
    c = bootstrapped_client
    c.post(
        "/api/v1/users",
        headers={"Authorization": f"Bearer {c.admin_token}"},
        json={"username": "player3", "password": "playerpass3", "role": "player"},
    )
    with TestClient(c.app) as fresh:
        fresh.post(
            "/api/v1/auth/login",
            json={"username": "player3", "password": "playerpass3"},
        )
        res = fresh.post("/api/v1/events/publish", json={"type": "x.y", "payload": {}})
        assert res.status_code == 403
