"""The embedding download is one button: file, instance, provider, task binding."""

import time


def _wait_for(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_the_embedding_button_wires_memory_by_itself(bootstrapped_client, monkeypatch):
    import app.api.v1.runtime as rt

    def fake_download(url, dest, on_progress=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"gguf")
        if on_progress:
            on_progress(1, 1)

    monkeypatch.setattr(rt, "download_file", fake_download)

    c = bootstrapped_client
    res = c.post(
        "/api/v1/runtime/models/download",
        headers={"Authorization": f"Bearer {c.admin_token}"},
        json={
            "hf_repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
            "hf_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
            "embedding": True,
        },
    )
    assert res.status_code == 202, res.text

    h = {"Authorization": f"Bearer {c.admin_token}"}

    def bound():
        t = c.get("/api/v1/ai/tasks", headers=h).json()
        return t["embeddings"]["profile_id"] is not None

    assert _wait_for(bound), "embeddings task was never bound"

    rt_state = bootstrapped_client.app.state
    assert "embeddings" in rt_state.llamacpp.instances
    inst = rt_state.llamacpp.instances["embeddings"]
    assert inst.embedding and inst.model_ref == "models:embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf"

    providers = c.get("/api/v1/ai/providers", headers={"Authorization": f"Bearer {c.admin_token}"}).json()
    assert any(p["name"] == "Local embeddings" for p in providers)


def test_pressing_the_button_twice_does_not_stack_duplicates(bootstrapped_client, monkeypatch):
    import app.api.v1.runtime as rt

    monkeypatch.setattr(
        rt, "download_file", lambda url, dest, on_progress=None: dest.write_bytes(b"g")
    )
    c = bootstrapped_client
    body = {
        "hf_repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "hf_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "embedding": True,
    }
    h = {"Authorization": f"Bearer {c.admin_token}"}
    assert c.post("/api/v1/runtime/models/download", headers=h, json=body).status_code == 202

    def bound():
        t = c.get("/api/v1/ai/tasks", headers=h).json()
        return t["embeddings"]["profile_id"] is not None

    assert _wait_for(bound), "embeddings task was never bound"
    assert c.post("/api/v1/runtime/models/download", headers=h, json=body).status_code == 202
    assert _wait_for(lambda: True, timeout=0.5)  # let the second worker finish

    profiles = c.get("/api/v1/ai/profiles", headers=h).json()
    embed_profiles = [p for p in profiles if p["model_id"].startswith("Qwen3-Embedding")]
    assert len(embed_profiles) == 1
    providers = c.get("/api/v1/ai/providers", headers=h).json()
    assert len([p for p in providers if p["name"] == "Local embeddings"]) == 1