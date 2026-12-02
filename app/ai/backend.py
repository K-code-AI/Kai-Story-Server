"""Backend protocol + deterministic mock used by tests and CI."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.ai.capabilities import Capabilities, filter_params
from app.ai.types import GenerationRequest, GenerationResult


class BackendError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class UnsupportedEmbeddings(BackendError):
    def __init__(self, model: str = "") -> None:
        super().__init__("embeddings_unsupported", f"Backend does not serve embeddings ({model})")


class Backend(ABC):
    """One callable AI backend (a model on a provider or a local runtime)."""

    kind: str = "abstract"

    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    async def generate_stream(self, req: GenerationRequest) -> AsyncIterator[str]:
        """Yield text deltas. Must respect req.params (already filtered)."""
        raise NotImplementedError
        yield ""  # pragma: no cover — keeps the signature an async generator

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        caps = self.capabilities()
        filtered = filter_params(req.params, caps)
        agg: list[str] = []
        async for delta in self.generate_stream(req):
            agg.append(delta)
        return GenerationResult(
            text="".join(agg),
            params_used=filtered.kept,
            dropped_params=filtered.dropped,
            model=self.model_name(),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise UnsupportedEmbeddings(self.model_name())

    async def health(self) -> dict:
        return {"kind": self.kind, "model": self.model_name(), "ok": True}


class MockBackend(Backend):
    """Deterministic, offline backend.

    Echoes the last user message as narrative. If the prompt asks for JSON
    (the story-turn contract), returns a valid structured turn so the Story
    Engine and CI can run without any provider.
    """

    kind = "mock"

    def __init__(
        self,
        model: str = "mock-1",
        *,
        caps: Capabilities | None = None,
        fail: bool = False,
        delay: float = 0.0,
    ) -> None:
        self._model = model
        self._caps = caps
        self._fail = fail
        self._delay = delay

    def model_name(self) -> str:
        return self._model

    def capabilities(self) -> Capabilities:
        if self._caps is not None:
            return self._caps
        return Capabilities(
            supported_params=[
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repetition_penalty",
                "frequency_penalty",
                "presence_penalty",
                "typical_p",
                "max_tokens",
            ],
            streaming=True,
            structured_output=True,
            embeddings=True,
            context_length=32768,
        )

    async def generate_stream(self, req: GenerationRequest) -> AsyncIterator[str]:
        if self._fail:
            raise BackendError("mock_failure", "Mock backend configured to fail")
        last_user = next(
            (m.content for m in reversed(req.messages) if m.role == "user"), ""
        )
        seed = hashlib.sha256(last_user.encode()).hexdigest()[:8]
        text = (
            '{"narrative": "The story continues from: '
            + last_user.replace('"', "'")[:200]
            + f' [seed {seed}]", "choices": ["Look around carefully.", '
            '"Speak to the nearest person.", "Move on quietly."]}'
        )
        # Stream in small chunks like a real model.
        step = 24
        for i in range(0, len(text), step):
            yield text[i : i + step]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            digest = hashlib.sha256(t.encode()).digest()
            vec = [b / 255.0 for b in digest[:16]]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out
