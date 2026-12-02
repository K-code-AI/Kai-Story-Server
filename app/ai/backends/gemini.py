"""Google Gemini adapter (generateContent / streamGenerateContent, SSE)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from app.ai.backend import Backend, BackendError
from app.ai.capabilities import Capabilities, filter_params
from app.ai.types import GenerationRequest, GenerationResult

DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=300.0)

# Platform param names -> Gemini generationConfig names.
GEMINI_PARAM_NAMES = {
    "temperature": "temperature",
    "top_p": "topP",
    "top_k": "topK",
    "max_tokens": "maxOutputTokens",
    "presence_penalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
}


class GeminiBackend(Backend):
    kind = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        caps: Capabilities | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self._model = model
        self.base_url = base_url.rstrip("/")
        self._caps = caps or Capabilities(
            supported_params=["temperature", "top_p", "top_k", "max_tokens"],
            context_length=1000000,
        )
        self._transport = transport

    def model_name(self) -> str:
        return self._model

    def capabilities(self) -> Capabilities:
        return self._caps

    def _body(self, req: GenerationRequest) -> dict[str, Any]:
        filtered = filter_params(req.params, self._caps)
        system_parts = [m.content for m in req.messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in req.messages
            if m.role != "system"
        ]
        gen_cfg: dict[str, Any] = {}
        for key, value in filtered.kept.items():
            if key in GEMINI_PARAM_NAMES:
                gen_cfg[GEMINI_PARAM_NAMES[key]] = value
        body: dict[str, Any] = {"contents": contents}
        if gen_cfg:
            body["generationConfig"] = gen_cfg
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return body

    async def generate_stream(self, req: GenerationRequest) -> AsyncIterator[str]:
        url = f"{self.base_url}/models/{self._model}:streamGenerateContent?alt=sse"
        async with httpx.AsyncClient(
            timeout=DEFAULT_TIMEOUT, transport=self._transport
        ) as client:
            try:
                async with client.stream(
                    "POST",
                    url,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=self._body(req),
                ) as res:
                    if res.status_code >= 400:
                        detail = (await res.aread()).decode(errors="replace")[:400]
                        raise BackendError(
                            f"provider_http_{res.status_code}",
                            f"Gemini returned {res.status_code}: {detail}",
                        )
                    async for line in res.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        for cand in obj.get("candidates", []):
                            for part in (cand.get("content") or {}).get("parts", []):
                                text = part.get("text")
                                if text:
                                    yield text
            except httpx.HTTPError as exc:
                raise BackendError("provider_unreachable", f"Gemini unreachable: {exc}") from exc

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

    async def embed(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/models/{self._model}:embedContent"
        async with httpx.AsyncClient(
            timeout=DEFAULT_TIMEOUT, transport=self._transport
        ) as client:
            try:
                res = await client.post(
                    url,
                    headers={"x-goog-api-key": self.api_key},
                    json={"content": {"parts": [{"text": t}]}},
                )
            except httpx.HTTPError as exc:
                raise BackendError("provider_unreachable", f"Gemini unreachable: {exc}") from exc
        if res.status_code >= 400:
            raise BackendError("embeddings_unsupported", f"Gemini embed returned {res.status_code}")
        return [res.json()["embedding"]]
