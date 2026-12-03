"""OpenAI-compatible adapter: OpenAI, OpenRouter, DeepSeek, generic
endpoints — and the substrate for the managed llama.cpp server.

Streaming via SSE. Params are passed through the chat/completions body; the
gateway pre-filters them against the profile's Capabilities so we never send
unsupported keys.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from app.ai.backend import Backend, BackendError
from app.ai.capabilities import Capabilities, SamplingParams, filter_params
from app.ai.types import ChatMessage, GenerationRequest, GenerationResult

DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=300.0)

# Params the OpenAI chat/completions schema names directly.
OPENAI_PARAM_NAMES = {
    "temperature": "temperature",
    "top_p": "top_p",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
    "max_tokens": "max_tokens",
}
# Non-standard extras many OpenAI-compatible servers accept as-is.
PASSTHROUGH_PARAMS = {"top_k", "min_p", "repetition_penalty", "typical_p"}


class OpenAICompatBackend(Backend):
    kind = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        caps: Capabilities | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        extra_body: dict | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._model = model
        self._caps = caps or Capabilities(
            supported_params=[
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "max_tokens",
            ]
        )
        self._transport = transport
        self._extra_body = dict(extra_body or {})

    def model_name(self) -> str:
        return self._model

    def capabilities(self) -> Capabilities:
        return self._caps

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, transport=self._transport)

    def _body(self, req: GenerationRequest, stream: bool) -> dict[str, Any]:
        filtered = filter_params(req.params, self._caps)
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": stream,
        }
        for key, value in filtered.kept.items():
            if key in OPENAI_PARAM_NAMES:
                body[OPENAI_PARAM_NAMES[key]] = value
            elif key in PASSTHROUGH_PARAMS:
                body[key] = value
        # Grammar-constrained output where the backend guarantees it: this is
        # what keeps story turns parseable on small local models.
        if req.json_contract and self._caps.structured_output:
            body["response_format"] = {"type": "json_object"}
        # Profile-level verbatim extras (chat_template_kwargs etc.), merged last.
        if self._extra_body:
            body.update(self._extra_body)
        return body

    async def generate_stream(self, req: GenerationRequest) -> AsyncIterator[str]:
        async with self._client() as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=self._body(req, stream=True),
                ) as res:
                    if res.status_code >= 400:
                        detail = (await res.aread()).decode(errors="replace")[:400]
                        raise BackendError(
                            f"provider_http_{res.status_code}",
                            f"Provider returned {res.status_code}: {detail}",
                        )
                    async for line in res.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choices = obj.get("choices") or [{}]
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yield content
            except httpx.HTTPError as exc:
                raise BackendError("provider_unreachable", f"Provider unreachable: {exc}") from exc

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        # Aggregate the stream so dropped-params reporting stays centralized.
        filtered = filter_params(req.params, self._caps)
        agg: list[str] = []
        async for delta in self.generate_stream(req):
            agg.append(delta)
        return GenerationResult(
            text="".join(agg),
            params_used=filtered.kept,
            dropped_params=filtered.dropped,
            model=self._model,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with self._client() as client:
            try:
                res = await client.post(
                    f"{self.base_url}/embeddings",
                    headers=self._headers(),
                    json={"model": self._model, "input": texts},
                )
            except httpx.HTTPError as exc:
                raise BackendError("provider_unreachable", f"Provider unreachable: {exc}") from exc
        if res.status_code >= 400:
            raise BackendError(
                "embeddings_unsupported",
                f"Embeddings endpoint returned {res.status_code}",
            )
        data = res.json().get("data", [])
        return [item["embedding"] for item in sorted(data, key=lambda d: d.get("index", 0))]

    async def health(self) -> dict:
        async with self._client() as client:
            try:
                res = await client.get(f"{self.base_url}/models", headers=self._headers())
                ok = res.status_code < 500
            except httpx.HTTPError:
                ok = False
        return {"kind": self.kind, "model": self._model, "ok": ok}


async def probe_endpoint(
    base_url: str,
    api_key: str | None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    """BYO-endpoint probe (BUILD_PLAN §2a): list models + one test generation.

    Returns {ok, models, test_text?, error?} — never raises.
    """
    backend_stub = OpenAICompatBackend(base_url, api_key, "", transport=transport)
    out: dict[str, Any] = {"ok": False, "models": []}
    client = backend_stub._client()
    try:
        try:
            res = await client.get(
                f"{backend_stub.base_url}/models", headers=backend_stub._headers()
            )
            if res.status_code < 400:
                payload = res.json()
                items = payload.get("data") or payload.get("models") or []
                out["models"] = [
                    (i.get("id") if isinstance(i, dict) else str(i)) for i in items
                ][:200]
                out["ok"] = True
            else:
                out["error"] = f"/models returned {res.status_code}"
        except httpx.HTTPError as exc:
            out["error"] = f"unreachable: {exc}"
            return out

        if out["models"]:
            test_model = out["models"][0]
            test_backend = OpenAICompatBackend(
                base_url,
                api_key,
                test_model,
                caps=Capabilities(supported_params=["temperature", "max_tokens"]),
                transport=transport,
            )
            try:
                result = await test_backend.generate(
                    GenerationRequest(
                        messages=[ChatMessage(role="user", content="Reply with the single word: ok")],
                        params=SamplingParams(max_tokens=16, temperature=0.0),
                    )
                )
                out["test_text"] = result.text[:120]
            except BackendError as exc:
                out["test_error"] = exc.message
    finally:
        await client.aclose()
    return out
