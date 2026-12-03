"""The AI Gateway: one entry point for every AI call in the platform.

Resolution for a task:
  1. TaskAssignment → ModelProfile → AiProvider → Backend
  2. parameter precedence: profile defaults → active preset for the task
     → user preferences → (story overrides land in M2)
  3. final validation against the backend's Capabilities — unsupported
     params are dropped *with a report*, never silently sent.

Everything downstream (Story Engine, memory, worldgen) calls this and never
a provider directly.
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.ai import factory
from app.ai.backend import Backend
from app.ai.capabilities import Capabilities, SamplingParams, filter_params
from app.ai.types import AI_TASKS, GenerationRequest, ResolvedBackend
from app.core.errors import ApiError
from app.core.secrets import SecretStore
from app.db.models import AiProvider, ModelProfile, Preset, Setting, TaskAssignment

log = logging.getLogger("kai.ai")

ACTIVE_PRESET_KEY = "active_preset:{task}"
USER_PREFS_KEY = "user_prefs:{user_id}"


class GatewayError(ApiError):
    def __init__(self, code: str, message: str, http_status: int = 400) -> None:
        super().__init__(code, message, http_status)


def active_preset_name(db: Session, task: str) -> str | None:
    row = db.get(Setting, ACTIVE_PRESET_KEY.format(task=task))
    return row.value if row and isinstance(row.value, str) else None


def set_active_preset(db: Session, task: str, name: str | None) -> None:
    key = ACTIVE_PRESET_KEY.format(task=task)
    row = db.get(Setting, key)
    value = name or ""
    if row is None:
        db.add(Setting(key=key, value=value))
    else:
        row.value = value
    db.commit()


def user_prefs(db: Session, user_id: int | None) -> dict[str, Any]:
    if user_id is None:
        return {}
    row = db.get(Setting, USER_PREFS_KEY.format(user_id=user_id))
    return row.value if row and isinstance(row.value, dict) else {}


class Gateway:
    def __init__(self, session_factory: sessionmaker, secrets: SecretStore) -> None:
        self._session_factory = session_factory
        self._secrets = secrets
        self._backend_cache: dict[int, tuple[Backend, ModelProfile]] = {}

    # -- resolution ----------------------------------------------------

    def invalidate(self, profile_id: int | None = None) -> None:
        if profile_id is None:
            self._backend_cache.clear()
        else:
            self._backend_cache.pop(profile_id, None)

    def _backend_for_profile(self, db: Session, profile: ModelProfile) -> Backend:
        cached = self._backend_cache.get(profile.id)
        if cached is not None:
            return cached[0]
        provider = db.get(AiProvider, profile.provider_id)
        if provider is None or not provider.enabled:
            raise GatewayError("provider_disabled", f"Provider for model '{profile.model_id}' is disabled")
        try:
            backend = factory.build(provider, profile, self._secrets)
        except ValueError as exc:
            raise GatewayError("backend_config", str(exc)) from exc
        self._backend_cache[profile.id] = (backend, profile)
        return backend

    def resolve_profile(self, db: Session, task: str) -> ModelProfile:
        if task not in AI_TASKS:
            raise GatewayError("unknown_task", f"Unknown AI task '{task}'")
        assign = db.get(TaskAssignment, task)
        if assign is not None:
            profile = db.get(ModelProfile, assign.profile_id)
            if profile is not None and profile.enabled:
                return profile
        # Fallback: any enabled profile (embeddings need the capability).
        stmt = select(ModelProfile).where(ModelProfile.enabled.is_(True))
        for profile in db.execute(stmt).scalars():
            caps = profile.caps or {}
            if task == "embeddings" and not caps.get("embeddings"):
                continue
            return profile
        raise GatewayError(
            "no_model_configured",
            f"No model is assigned (or available) for task '{task}'. Configure one in Admin → AI.",
            503,
        )

    def resolve(self, db: Session, task: str, user_id: int | None = None) -> tuple[Backend, ResolvedBackend]:
        profile = self.resolve_profile(db, task)
        backend = self._backend_for_profile(db, profile)
        caps = backend.capabilities()

        # Precedence: profile defaults → task preset → user prefs.
        # merged_over: self wins where set, base fills the rest.
        params = SamplingParams(**(profile.params or {}))
        preset_name = active_preset_name(db, task)
        if preset_name:
            preset = db.execute(
                select(Preset).where(Preset.name == preset_name)
            ).scalar_one_or_none()
            if preset is not None:
                params = SamplingParams(**(preset.params or {})).merged_over(params)
        prefs = user_prefs(db, user_id).get(task)
        if isinstance(prefs, dict):
            params = SamplingParams(**prefs).merged_over(params)

        filtered = filter_params(params, caps)
        return backend, ResolvedBackend(
            provider_kind=backend.kind,
            profile_id=profile.id,
            model=profile.model_id,
            capabilities=caps,
            params=filtered.kept,
            dropped_params=filtered.dropped,
        )

    # -- calls -----------------------------------------------------------

    async def generate_stream(
        self,
        task: str,
        messages: list,
        story_id: int | None = None,
        user_id: int | None = None,
        json_contract: bool = False,
    ) -> AsyncIterator[tuple[str, ResolvedBackend]]:
        """Yields ('resolved', meta) then ('delta', text)… then ('done', meta).

        The meta arrives first so clients can show which model answers.
        """
        with self._session_factory() as db:
            backend, meta = self.resolve(db, task, user_id)
        req = GenerationRequest(
            messages=messages,
            params=SamplingParams(**meta.params),
            story_id=story_id,
            user_id=user_id,
            json_contract=json_contract,
        )
        yield ("resolved", meta)
        async for delta in backend.generate_stream(req):
            yield ("delta", delta)
        yield ("done", meta)

    async def generate(
        self,
        task: str,
        messages: list,
        story_id: int | None = None,
        user_id: int | None = None,
        json_contract: bool = False,
    ):
        with self._session_factory() as db:
            backend, meta = self.resolve(db, task, user_id)
        req = GenerationRequest(
            messages=messages,
            params=SamplingParams(**meta.params),
            story_id=story_id,
            user_id=user_id,
            json_contract=json_contract,
        )
        result = await backend.generate(req)
        result.dropped_params = meta.dropped_params
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        with self._session_factory() as db:
            profile = self.resolve_profile(db, "embeddings")
            backend = self._backend_for_profile(db, profile)
        return await backend.embed(texts)
