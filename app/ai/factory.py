"""Backend factory: maps provider kind + DB rows to Backend instances.

Adapters self-register here so adding a provider never touches the gateway.
"""

from __future__ import annotations

from typing import Callable

import httpx
from sqlalchemy.orm import Session

from app.ai.backend import Backend, MockBackend
from app.ai.backends.anthropic import AnthropicBackend
from app.ai.backends.gemini import GeminiBackend
from app.ai.backends.llamacpp import LlamaCppBackend
from app.ai.backends.openai_compat import OpenAICompatBackend
from app.ai.capabilities import Capabilities
from app.core.secrets import SecretStore
from app.db.models import AiProvider, ModelProfile

Builder = Callable[[AiProvider, ModelProfile, SecretStore], Backend]

_REGISTRY: dict[str, Builder] = {}

# Test seam: transports per provider id (httpx.MockTransport).
TEST_TRANSPORTS: dict[int, httpx.AsyncBaseTransport] = {}


def register(kind: str, builder: Builder) -> None:
    _REGISTRY[kind] = builder


def build(provider: AiProvider, profile: ModelProfile, secrets: SecretStore) -> Backend:
    builder = _REGISTRY.get(provider.kind)
    if builder is None:
        raise ValueError(f"No backend registered for provider kind '{provider.kind}'")
    backend = builder(provider, profile, secrets)
    transport = TEST_TRANSPORTS.get(provider.id)
    if transport is not None and hasattr(backend, "_transport"):
        backend._transport = transport
    return backend


def registered_kinds() -> list[str]:
    return sorted(_REGISTRY)


# --- built-ins -------------------------------------------------------------


def _caps_of(profile: ModelProfile) -> Capabilities | None:
    if profile.caps:
        return Capabilities.model_validate(profile.caps)
    return None


def _build_openai_compat(p: AiProvider, prof: ModelProfile, secrets: SecretStore) -> Backend:
    if not p.base_url:
        raise ValueError(f"openai_compat provider '{p.name}' needs base_url")
    return OpenAICompatBackend(
        p.base_url, secrets.get(p.secret_name) if p.secret_name else None,
        prof.model_id, _caps_of(prof), extra_body=prof.extra_body or None,
    )


def _build_anthropic(p: AiProvider, prof: ModelProfile, secrets: SecretStore) -> Backend:
    key = secrets.get(p.secret_name) if p.secret_name else None
    if not key:
        raise ValueError(f"anthropic provider '{p.name}' needs an API key")
    return AnthropicBackend(key, prof.model_id, _caps_of(prof), base_url=p.base_url or "https://api.anthropic.com")


def _build_gemini(p: AiProvider, prof: ModelProfile, secrets: SecretStore) -> Backend:
    key = secrets.get(p.secret_name) if p.secret_name else None
    if not key:
        raise ValueError(f"gemini provider '{p.name}' needs an API key")
    return GeminiBackend(key, prof.model_id, _caps_of(prof), base_url=p.base_url or "https://generativelanguage.googleapis.com/v1beta")


def _build_llamacpp(p: AiProvider, prof: ModelProfile, secrets: SecretStore) -> Backend:
    if not p.base_url:
        raise ValueError(f"llamacpp provider '{p.name}' needs base_url (running instance)")
    return LlamaCppBackend(
        p.base_url, None, prof.model_id, _caps_of(prof), extra_body=prof.extra_body or None
    )


def _build_mock(p: AiProvider, prof: ModelProfile, secrets: SecretStore) -> Backend:
    return MockBackend(prof.model_id, caps=_caps_of(prof))


register("openai_compat", _build_openai_compat)
register("anthropic", _build_anthropic)
register("gemini", _build_gemini)
register("llamacpp", _build_llamacpp)
register("mock", _build_mock)
