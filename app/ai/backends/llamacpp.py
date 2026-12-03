"""Managed llama.cpp server backend.

The Server launches llama-server (app/runtime/llamacpp.py); requests go to
its OpenAI-compatible surface (/v1/chat/completions), so this is a thin
subclass with local health checks and /props introspection.
"""

from __future__ import annotations

import httpx

from app.ai.backends.openai_compat import OpenAICompatBackend
from app.ai.capabilities import Capabilities


class LlamaCppBackend(OpenAICompatBackend):
    kind = "llamacpp"

    async def health(self) -> dict:
        # llama-server exposes /health (200 when ready, 503 loading).
        base = self.base_url.removesuffix("/v1").rstrip("/")
        async with httpx.AsyncClient(timeout=5.0, transport=self._transport) as client:
            try:
                res = await client.get(f"{base}/health")
                if res.status_code == 200:
                    status = "ready"
                elif res.status_code == 503:
                    status = "loading"
                else:
                    status = "error"
            except httpx.HTTPError:
                status = "down"
        return {"kind": self.kind, "model": self._model, "ok": status == "ready", "status": status}

    async def props(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=5.0, transport=self._transport) as client:
                res = await client.get(f"{self.base_url}/props")
                if res.status_code == 200:
                    return res.json()
        except httpx.HTTPError:
            pass
        return {}

    async def detected_capabilities(self) -> Capabilities:
        """Best-effort caps from the running instance (context size etc.)."""
        props = await self.props()
        caps = self.capabilities().model_copy()
        n_ctx = props.get("n_ctx") or props.get("total_n_ctx")
        if isinstance(n_ctx, (int, float)) and n_ctx > 0:
            caps.context_length = int(n_ctx)
        supports_embedding = bool(props.get("embedding", False))
        caps.embeddings = caps.embeddings or supports_embedding
        # Grammar-constrained JSON is a llama.cpp core feature.
        caps.structured_output = True
        return caps
