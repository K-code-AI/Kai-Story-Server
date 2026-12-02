"""Runtime: llama.cpp instance lifecycle (fake binary), downloads, tiers."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
import pytest

from app.runtime.downloads import DownloadError, download_file, hf_url
from app.runtime.llamacpp import LlamaInstance, build_args

FAKE_SERVER = '''
import sys, json, http.server
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/health"):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
        elif self.path.startswith("/props"):
            body = json.dumps({"n_ctx": 16384, "model_path": "x"}).encode()
            self.send_response(200)
            self.send_headers(headers={"content-type": "application/json"})
            self.wfile.write(body)
        else:
            self.send_response(404)
        return
    def log_message(self, *a): pass
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def fake_binary(tmp_path) -> Path:
    p = tmp_path / "fake_llama_server.py"
    p.write_text(FAKE_SERVER)
    return p


# ---------- arg building ----------


def test_build_args_moe_offload():
    inst = LlamaInstance(
        id="story",
        name="story",
        model_ref="models:m.gguf",
        port=8400,
        args={"n_gpu_layers": 99, "n_cpu_moe": 48, "cache_type_k": "q8_0", "flash_attn": True, "ctx_size": 16384},
    )
    args = build_args(inst, Path("/m/m.gguf"))
    assert "--n-cpu-moe" in args and "48" in args
    assert "--cache-type-k" in args and "q8_0" in args
    assert "--flash-attn" in args
    assert args[args.index("--model") + 1] == "/m/m.gguf"
    assert args[args.index("--ctx-size") + 1] == "16384"


def test_build_args_embedding_and_extra():
    inst = LlamaInstance(
        id="emb", name="emb", model_ref="models:e.gguf", port=8401,
        embedding=True, args={"extra_args": "--parallel 1"},
    )
    args = build_args(inst, Path("/m/e.gguf"))
    assert "--embedding" in args
    assert "--parallel" in args


# ---------- lifecycle with fake binary ----------


def test_build_args_flash_attn_value_and_reasoning_off():
    inst = LlamaInstance(
        id="story", name="story", model_ref="models:m.gguf", port=8400,
        args={"flash_attn": True, "reasoning_off": True},
    )
    args = build_args(inst, Path("/m/m.gguf"))
    i = args.index("--flash-attn")
    assert args[i + 1] == "on"  # newer builds require an explicit value
    j = args.index("--reasoning")
    assert args[j + 1] == "off"


def test_manager_start_health_stop(tmp_path, fake_binary):
    from app.runtime.llamacpp import LlamaCppManager

    mgr = LlamaCppManager(tmp_path, tmp_path / "llamacpp.json")
    mgr.binary = str(fake_binary)
    mgr.create(LlamaInstance(id="story", name="story", model_ref="models:m.gguf", port=8455))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"fake gguf")

    inst = mgr.start("story", model)
    assert inst.state == "starting"

    async def check():
        for _ in range(50):
            r = await mgr.health("story")
            if r["state"] == "ready":
                return True
            await __import__("asyncio").sleep(0.1)
        return False

    import asyncio

    assert asyncio.run(check()) is True
    assert mgr.instances["story"].pid is not None

    mgr.stop("story")
    assert mgr.instances["story"].state == "stopped"

    # Config persists; processes deliberately do not auto-resume.
    mgr2 = LlamaCppManager(tmp_path, tmp_path / "llamacpp.json")
    assert "story" in mgr2.instances
    assert mgr2.instances["story"].state == "stopped"


def test_start_missing_binary_sets_error(tmp_path):
    from app.runtime.llamacpp import LlamaCppManager

    mgr = LlamaCppManager(tmp_path, tmp_path / "l.json")
    mgr.create(LlamaInstance(id="a", name="a", model_ref="models:m.gguf", port=8456))
    inst = mgr.start("a", tmp_path / "m.gguf")
    assert inst.state == "error"
    assert "not installed" in inst.last_error


# ---------- downloads ----------


def test_hf_url():
    assert hf_url("a/b", "f.gguf") == "https://huggingface.co/a/b/resolve/main/f.gguf"


def test_download_with_progress(tmp_path):
    payload = b"x" * (3 * 1024 * 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            return httpx.Response(206, content=payload[start:], headers={"content-length": str(len(payload) - start)})
        return httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})

    dest = tmp_path / "m.gguf"
    ticks: list[tuple[int, int]] = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    download_file("http://x/m.gguf", dest, expected_bytes=len(payload), on_progress=lambda d, t: ticks.append((d, t)), client=client)
    assert dest.read_bytes() == payload
    assert ticks and ticks[-1][1] == len(payload)


def test_download_resumes(tmp_path):
    payload = b"0123456789" * 1024  # 10 KiB
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.headers.get("range"))
        rng = request.headers.get("range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            return httpx.Response(206, content=payload[start:])
        return httpx.Response(200, content=payload[:4096])  # pretend a cut-off first try

    dest = tmp_path / "m.gguf"
    # Simulate interrupted first download: write partial .part by hand.
    part = dest.with_suffix(".gguf.part")
    part.write_bytes(payload[:4096])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    download_file("http://x/m.gguf", dest, client=client)
    assert calls[0] == "bytes=4096-"
    assert dest.read_bytes() == payload
    assert not part.exists()


def test_download_size_mismatch(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"small")))
    with pytest.raises(DownloadError):
        download_file("http://x/m.gguf", tmp_path / "m.gguf", expected_bytes=999999, client=client)


# ---------- API ----------


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def test_tiers_endpoint_lists_uncensored_curated(bootstrapped_client):
    body = bootstrapped_client.get("/api/v1/runtime/tiers", headers=h(bootstrapped_client)).json()
    ids = [t["id"] for t in body["tiers"]]
    assert ids == ["swift", "balanced", "quality", "light"]
    assert all("abliterated" in t["model"]["hf_repo"] or "heretic" in t["model"]["label"].lower() for t in body["tiers"])
    balanced = next(t for t in body["tiers"] if t["id"] == "balanced")
    assert balanced["llamacpp"]["n_cpu_moe"] > 0  # MoE offload is the headline trick
    assert body["embedding"]["always_resident"] is True


def test_instance_crud_and_traversal_guard(bootstrapped_client):
    c = bootstrapped_client
    res = c.post(
        "/api/v1/runtime/llamacpp/instances",
        headers=h(c),
        json={"id": "story", "name": "Story model", "model_ref": "models:story.gguf", "port": 8400},
    )
    assert res.status_code == 201
    assert res.json()["base_url"] == "http://127.0.0.1:8400/v1"

    listing = c.get("/api/v1/runtime/llamacpp", headers=h(c)).json()
    assert len(listing["instances"]) == 1

    bad = c.post(
        "/api/v1/runtime/llamacpp/instances",
        headers=h(c),
        json={"id": "evil", "name": "x", "model_ref": "models:../../etc/passwd"},
    )
    assert bad.status_code == 400

    assert c.delete("/api/v1/runtime/llamacpp/instances/story", headers=h(c)).status_code == 200
    assert c.delete("/api/v1/runtime/llamacpp/instances/story", headers=h(c)).status_code == 404
