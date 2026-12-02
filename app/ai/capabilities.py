"""Sampling parameters and capability descriptors.

The platform never assumes a model supports a parameter: every backend/model
publishes a Capabilities set, the precedence chain merges values, and
`filter_params` drops unsupported keys with an explicit report — silent
sending of unsupported params is an acceptance violation (spec §10).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# All sampling params known to the platform. Backends declare subsets.
SAMPLING_PARAMS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "typical_p",
    "max_tokens",
)

PARAM_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0, 400),
    "min_p": (0.0, 1.0),
    "repetition_penalty": (0.5, 2.5),
    "frequency_penalty": (-2.0, 2.0),
    "presence_penalty": (-2.0, 2.0),
    "typical_p": (0.0, 1.0),
    "max_tokens": (1, 32768),
}


class SamplingParams(BaseModel):
    """All optional; None means 'not set at this precedence layer'."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    typical_p: float | None = None
    max_tokens: int | None = None

    def unset(self) -> "SamplingParams":
        return SamplingParams()

    def merged_over(self, base: "SamplingParams") -> "SamplingParams":
        """self wins where set."""
        data = base.model_dump()
        data.update({k: v for k, v in self.model_dump().items() if v is not None})
        return SamplingParams(**data)

    def compact(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class Capabilities(BaseModel):
    """What a backend/model can actually do; drives UI + request building."""

    supported_params: list[str] = Field(
        default_factory=lambda: ["temperature", "top_p", "max_tokens"]
    )
    streaming: bool = True
    tools: bool = False
    structured_output: bool = False
    embeddings: bool = False
    context_length: int = 8192

    def supports(self, param: str) -> bool:
        return param in self.supported_params


class FilterResult(BaseModel):
    kept: dict[str, Any]
    dropped: list[str]


def clamp(param: str, value: float | int) -> float | int:
    lo, hi = PARAM_RANGES.get(param, (float("-inf"), float("inf")))
    v = max(lo, min(hi, value))
    return int(v) if param in ("top_k", "max_tokens") else v


def filter_params(params: SamplingParams, caps: Capabilities) -> FilterResult:
    """Keep only supported params, clamped to sane ranges. Never silent."""
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in params.compact().items():
        if not caps.supports(key):
            dropped.append(key)
            continue
        kept[key] = clamp(key, value)
    return FilterResult(kept=kept, dropped=dropped)
