"""Anthropic Messages API adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from app.ai.backend import Backend, BackendError
from app.ai.capabilities import Capabilities, filter_params
from app.ai.types import GenerationRequest, GenerationResult

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=300.0)


class AnthropicBackend(Backend):
    kind = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        caps: Capabilities | None = None,
        base_url: str = "https://api.anthropic.com",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self._model = model
        self.base_url = base_url.rstrip("/")
        self._caps = caps or Capabilities(
            supported_params=["temperature", "top_p", "top_k", "max_tokens"],
            context_length=200000,
        )
        self._transport = transport

    def model_name(self) -> str:
        return self._model

    def capabilities(self) -> Capabilities:
        return self._caps

    def _body(self, req: GenerationRequest) -> dict[str, Any]:
        filtered = filter_params(req.params, self._caps)
        system_parts = [m.content for m in req.messages if m.role == "system"]
        messages = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content}
            for m in req.messages
            if m.role != "system"
        ]
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": filtered.kept.pop("max_tokens", 1024),
            "stream": True,
        }
        body.update(filtered.kept)
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        return body

    async def generate_stream(self, req: GenerationRequest) -> AsyncIterator[str]:
        async with httpx.AsyncClient(
            timeout=DEFAULT_TIMEOUT, transport=self._transport
        ) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": ANTHROPIC_VERSION,
                        "Content-Type": "application/json",
                    },
                    json=self._body(req),
                ) as res:
                    if res.status_code >= 400:
                        detail = (await res.aread()).decode(errors="replace")[:400]
                        raise BackendError(
                            f"provider_http_{res.status_code}",
                            f"Anthropic returned {res.status_code}: {detail}",
                        )
                    async for line in res.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        if obj.get("type") == "content_block_delta":
                            text = (obj.get("delta") or {}).get("text")
                            if text:
                                yield text
            except httpx.HTTPError as exc:
                raise BackendError("provider_unreachable", f"Anthropic unreachable: {exc}") from exc

    async def generate(self, req: GenerationRequest) -> GenerationResult:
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
