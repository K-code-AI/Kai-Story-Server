"""AI gateway core: capabilities, precedence, resolution, adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from app.ai.backend import BackendError, MockBackend
from app.ai.capabilities import Capabilities, SamplingParams, filter_params
from app.ai.gateway import Gateway, set_active_preset
from app.ai.types import ChatMessage
from app.core.errors import ApiError
from app.core.secrets import SecretStore
from app.db.models import AiProvider, ModelProfile, Preset, TaskAssignment


# ---------- capabilities ----------


def test_merge_precedence():
    base = SamplingParams(temperature=0.7, max_tokens=256)
    override = SamplingParams(temperature=1.1)
    merged = base.merged_over(SamplingParams())  # nothing set
    assert merged.temperature == 0.7
    merged2 = override.merged_over(base)
    assert merged2.temperature == 1.1 and merged2.max_tokens == 256


def test_filter_drops_unsupported_and_clamps():
    caps = Capabilities(supported_params=["temperature", "top_k"])
    res = filter_params(SamplingParams(temperature=9.0, top_k=40, min_p=0.1), caps)
    assert res.kept == {"temperature": 2.0, "top_k": 40}
    assert res.dropped == ["min_p"]


# ---------- secret store ----------


def test_secret_store_roundtrip(tmp_path):
    store = SecretStore(tmp_path / "server.key", tmp_path / "secrets.json")
    store.put("openai", "sk-test-123")
    assert store.get("openai") == "sk-test-123"
    # Raw file must not contain the plaintext.
    assert "sk-test-123" not in (tmp_path / "secrets.json").read_text()
    # Re-opened store still decrypts.
    store2 = SecretStore(tmp_path / "server.key", tmp_path / "secrets.json")
    assert store2.get("openai") == "sk-test-123"
    assert store2.delete("openai") is True
    assert store2.get("openai") is None


# ---------- gateway resolution ----------


def seed_mock(db, model="mock-1", caps=None, params=None):
    provider = AiProvider(kind="mock", name=f"mock-{model}", enabled=True)
    db.add(provider)
    db.flush()
    caps_dict = caps.model_dump() if isinstance(caps, Capabilities) else (
        caps or MockBackend().capabilities().model_dump()
    )
    profile = ModelProfile(
        provider_id=provider.id,
        model_id=model,
        caps=caps_dict,
        params=params or {},
        enabled=True,
    )
    db.add(profile)
    db.flush()
    return provider, profile


def make_gateway(app) -> Gateway:
    return Gateway(app.state.session_factory, app.state.secret_store)


def test_resolve_and_generate_with_mock(bootstrapped_client):
    c = bootstrapped_client
    with c.app.state.session_factory() as db:
        _, profile = seed_mock(db)
        db.add(TaskAssignment(task="narrative", profile_id=profile.id))
        db.commit()

    gw = make_gateway(c.app)
    events = []

    async def run():
        async for kind, payload in gw.generate_stream(
            "narrative", [ChatMessage(role="user", content="Open the gate.")]
        ):
            events.append((kind, payload))

    import asyncio

    asyncio.run(run())
    kinds = [k for k, _ in events]
    assert kinds[0] == "resolved" and kinds[-1] == "done"
    text = "".join(p for k, p in events if k == "delta")
    assert "Open the gate." in text and '"choices"' in text


def test_no_model_configured_error(bootstrapped_client):
    c = bootstrapped_client
    gw = make_gateway(c.app)
    with pytest.raises(ApiError) as exc:
        with c.app.state.session_factory() as db:
            gw.resolve(db, "narrative")
    assert exc.value.code == "no_model_configured"


def test_preset_overrides_profile_but_caps_filter(bootstrapped_client):
    c = bootstrapped_client
    caps = Capabilities(supported_params=["temperature", "max_tokens"])
    with c.app.state.session_factory() as db:
        _, profile = seed_mock(
            db, model="mock-caps", caps=caps, params={"temperature": 0.5, "max_tokens": 200}
        )
        db.add(TaskAssignment(task="narrative", profile_id=profile.id))
        db.add(
            Preset(
                name="Test Preset",
                params={"temperature": 1.2, "min_p": 0.05},  # min_p unsupported
            )
        )
        db.commit()
        set_active_preset(db, "narrative", "Test Preset")

    gw = make_gateway(c.app)
    with c.app.state.session_factory() as db:
        _, meta = gw.resolve(db, "narrative")
    assert meta.params["temperature"] == 1.2  # preset beats profile
    assert meta.params["max_tokens"] == 200  # profile default kept
    assert "min_p" in meta.dropped_params  # unsupported → reported, not sent
    assert "min_p" not in meta.params


# ---------- openai-compatible adapter (mocked HTTP) ----------


def sse_transport(chunks: list[str], status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = "".join(
            f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n'
            for c in chunks
        )
        return httpx.Response(
            status,
            headers={"content-type": "text/event-stream"},
            content=(body + "data: [DONE]\n\n").encode(),
        )

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_openai_compat_stream_and_param_filtering():
    from app.ai.backends.openai_compat import OpenAICompatBackend

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                "data: [DONE]\n\n"
            ).encode(),
        )

    backend = OpenAICompatBackend(
        "http://fake/v1",
        "sk-abc",
        "gpt-mock",
        caps=Capabilities(supported_params=["temperature", "max_tokens"]),
        transport=httpx.MockTransport(handler),
    )
    from app.ai.types import GenerationRequest

    result = await backend.generate(
        GenerationRequest(
            messages=[ChatMessage(role="user", content="hi")],
            params=SamplingParams(temperature=0.8, min_p=0.2, max_tokens=64),
        )
    )
    assert result.text == "Hello world"
    assert result.dropped_params == ["min_p"]
    assert captured["auth"] == "Bearer sk-abc"
    assert captured["body"]["temperature"] == 0.8
    assert captured["body"]["max_tokens"] == 64
    assert "min_p" not in captured["body"]


@pytest.mark.asyncio
async def test_openai_compat_extra_body_merged():
    from app.ai.backends.openai_compat import OpenAICompatBackend
    from app.ai.types import GenerationRequest

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            ).encode(),
        )

    backend = OpenAICompatBackend(
        "http://fake/v1",
        None,
        "qwen3",
        caps=Capabilities(supported_params=["temperature"]),
        transport=httpx.MockTransport(handler),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    await backend.generate(
        GenerationRequest(
            messages=[ChatMessage(role="user", content="hi")],
            params=SamplingParams(temperature=1.0),
        )
    )
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["body"]["temperature"] == 1.0


@pytest.mark.asyncio
async def test_openai_compat_json_contract_uses_response_format():
    from app.ai.backends.openai_compat import OpenAICompatBackend
    from app.ai.types import GenerationRequest

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"{}"}}]}\n\ndata: [DONE]\n\n'
            ).encode(),
        )

    caps = Capabilities(supported_params=[], structured_output=True)
    backend = OpenAICompatBackend(
        "http://fake/v1", None, "m", caps=caps, transport=httpx.MockTransport(handler)
    )
    req = GenerationRequest(
        messages=[ChatMessage(role="user", content="go")], json_contract=True
    )
    await backend.generate(req)
    assert captured["body"]["response_format"] == {"type": "json_object"}

    # Without the capability the field must not be sent (providers 400 on it).
    backend_no = OpenAICompatBackend(
        "http://fake/v1", None, "m",
        caps=Capabilities(supported_params=[]),
        transport=httpx.MockTransport(handler),
    )
    await backend_no.generate(req)
    assert "response_format" not in captured["body"]


@pytest.mark.asyncio
async def test_openai_compat_http_error_raises():
    from app.ai.backends.openai_compat import OpenAICompatBackend
    from app.ai.types import GenerationRequest

    backend = OpenAICompatBackend(
        "http://fake/v1",
        None,
        "gpt-mock",
        transport=httpx.MockTransport(lambda r: httpx.Response(429, text="rate limited")),
    )
    with pytest.raises(BackendError) as exc:
        await backend.generate(
            GenerationRequest(messages=[ChatMessage(role="user", content="hi")])
        )
    assert exc.value.code == "provider_http_429"


@pytest.mark.asyncio
async def test_probe_endpoint_lists_models_and_tests_generation():
    from app.ai.backends.openai_compat import probe_endpoint

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            ).encode(),
        )

    out = await probe_endpoint(
        "http://fake/v1", "key", transport=httpx.MockTransport(handler)
    )
    assert out["ok"] is True
    assert out["models"] == ["model-a", "model-b"]
    assert out["test_text"] == "ok"
