"""AI configuration API: providers, profiles, routing, presets, probes."""

from __future__ import annotations

import pytest


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def test_kinds_reports_tasks_and_params(bootstrapped_client):
    res = bootstrapped_client.get("/api/v1/ai/kinds", headers=h(bootstrapped_client))
    assert res.status_code == 200
    body = res.json()
    assert "mock" in body["provider_kinds"]
    assert "narrative" in body["tasks"]
    assert "temperature" in body["sampling_params"]


def test_provider_create_never_leaks_secret(bootstrapped_client):
    c = bootstrapped_client
    res = c.post(
        "/api/v1/ai/providers",
        headers=h(c),
        json={"kind": "openai_compat", "name": "or", "base_url": "https://openrouter.ai/api/v1", "api_key": "sk-secret"},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["has_secret"] is True
    assert "sk-secret" not in res.text  # never serialized

    listing = c.get("/api/v1/ai/providers", headers=h(c)).json()
    assert any(p["name"] == "or" for p in listing)
    assert "sk-secret" not in c.get("/api/v1/ai/providers", headers=h(c)).text


def test_profile_and_task_routing(bootstrapped_client):
    c = bootstrapped_client
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "m1"}).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={"provider_id": prov["id"], "model_id": "mock-a"},
    ).json()
    assert prof["caps"]["embeddings"] is True

    res = c.put(
        f"/api/v1/ai/tasks/narrative",
        headers=h(c),
        json={"task": "narrative", "profile_id": prof["id"]},
    )
    assert res.status_code == 200

    tasks = c.get("/api/v1/ai/tasks", headers=h(c)).json()
    assert tasks["narrative"]["model"] == "mock-a"


def test_embeddings_routing_requires_capability(bootstrapped_client):
    c = bootstrapped_client
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "m2"}).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={
            "provider_id": prov["id"],
            "model_id": "no-embed",
            "caps": {"supported_params": ["temperature"], "embeddings": False, "streaming": True},
        },
    ).json()
    res = c.put(
        "/api/v1/ai/tasks/embeddings", headers=h(c), json={"task": "embeddings", "profile_id": prof["id"]}
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "no_embedding_support"


def test_preset_upsert_and_selection(bootstrapped_client):
    c = bootstrapped_client
    res = c.post(
        "/api/v1/ai/presets",
        headers=h(c),
        json={"name": "Roleplay", "params": {"temperature": 1.1, "min_p": 0.05}},
    )
    assert res.status_code == 201
    # unknown param rejected
    bad = c.post(
        "/api/v1/ai/presets",
        headers=h(c),
        json={"name": "Broken", "params": {"vibes": 9}},
    )
    assert bad.status_code == 400

    sel = c.put("/api/v1/ai/tasks/dialogue/preset/Roleplay", headers=h(c))
    assert sel.status_code == 200
    tasks = c.get("/api/v1/ai/tasks", headers=h(c)).json()
    assert tasks["dialogue"]["active_preset"] == "Roleplay"


def test_chat_test_endpoint_uses_mock(bootstrapped_client):
    c = bootstrapped_client
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "m3"}).json()
    prof = c.post(
        "/api/v1/ai/profiles", headers=h(c), json={"provider_id": prov["id"], "model_id": "mock-t"}
    ).json()
    res = c.post("/api/v1/ai/test", headers=h(c), json={"profile_id": prof["id"], "prompt": "hi"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert "hi" in body["text"]


def test_profile_extra_body_roundtrip(bootstrapped_client):
    c = bootstrapped_client
    prov = c.post("/api/v1/ai/providers", headers=h(c), json={"kind": "mock", "name": "eb"}).json()
    prof = c.post(
        "/api/v1/ai/profiles",
        headers=h(c),
        json={
            "provider_id": prov["id"],
            "model_id": "thinker",
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    ).json()
    assert prof["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_ai_endpoints_require_admin(bootstrapped_client):
    c = bootstrapped_client
    c.post(
        "/api/v1/users",
        headers=h(c),
        json={"username": "pview", "password": "passw0rld", "role": "player"},
    )
    from fastapi.testclient import TestClient

    with TestClient(c.app) as fresh:
        fresh.post("/api/v1/auth/login", json={"username": "pview", "password": "passw0rld"})
        assert fresh.get("/api/v1/ai/providers").status_code == 403
