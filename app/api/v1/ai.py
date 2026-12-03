"""AI configuration API: providers, profiles, task routing, presets, probes.

Secrets go in, never out: provider responses carry `has_secret` and the
secret NAME only — never a value.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.ai import factory
from app.ai.backend import MockBackend
from app.ai.backends.openai_compat import probe_endpoint
from app.ai.capabilities import Capabilities, SAMPLING_PARAMS
from app.ai.gateway import active_preset_name, set_active_preset
from app.ai.types import AI_TASKS
from app.auth.deps import AdminUser, Db
from app.core.errors import ApiError, not_found
from app.db.models import AiProvider, ModelProfile, Preset, TaskAssignment, utcnow

router = APIRouter(prefix="/ai", tags=["ai"])

PROVIDER_KINDS = {"openai_compat", "anthropic", "gemini", "llamacpp", "mock"}


class ProviderIn(BaseModel):
    kind: str
    name: str = Field(min_length=1, max_length=64)
    base_url: str | None = None
    api_key: str | None = None  # write-only; stored in the secret store


class ProfileIn(BaseModel):
    provider_id: int
    model_id: str = Field(min_length=1, max_length=191)
    family: str | None = None
    caps: Capabilities | None = None
    params: dict = Field(default_factory=dict)
    extra_body: dict = Field(default_factory=dict)


class TaskAssignIn(BaseModel):
    task: str
    profile_id: int


class PresetIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    task: str | None = None
    params: dict = Field(default_factory=dict)


class ProbeIn(BaseModel):
    base_url: str
    api_key: str | None = None


class ChatTestIn(BaseModel):
    profile_id: int
    prompt: str = Field(default="Say OK.", max_length=2000)


def _provider_out(p: AiProvider) -> dict:
    return {
        "id": p.id,
        "kind": p.kind,
        "name": p.name,
        "base_url": p.base_url,
        "enabled": p.enabled,
        "has_secret": bool(p.secret_name),
    }


def _profile_out(pr: ModelProfile) -> dict:
    return {
        "id": pr.id,
        "provider_id": pr.provider_id,
        "model_id": pr.model_id,
        "family": pr.family,
        "caps": pr.caps,
        "params": pr.params,
        "extra_body": pr.extra_body or {},
        "enabled": pr.enabled,
        "last_probe": pr.last_probe,
    }


@router.get("/kinds")
def kinds(admin: AdminUser) -> dict:
    """Everything the UI needs to render honest controls."""
    return {
        "provider_kinds": sorted(PROVIDER_KINDS),
        "tasks": list(AI_TASKS),
        "sampling_params": list(SAMPLING_PARAMS),
    }


# -- providers ---------------------------------------------------------


@router.get("/providers")
def list_providers(admin: AdminUser, db: Db) -> list[dict]:
    rows = db.execute(select(AiProvider).order_by(AiProvider.id)).scalars()
    return [_provider_out(p) for p in rows]


@router.post("/providers", status_code=201)
def create_provider(body: ProviderIn, admin: AdminUser, db: Db, request: Request) -> dict:
    if body.kind not in PROVIDER_KINDS:
        raise ApiError("bad_kind", f"kind must be one of {sorted(PROVIDER_KINDS)}")
    if db.execute(select(AiProvider.id).where(AiProvider.name == body.name)).first():
        raise ApiError("name_taken", f"Provider name '{body.name}' already exists")
    secret_name = None
    if body.api_key:
        secret_name = f"provider:{body.name}"
        request.app.state.secret_store.put(secret_name, body.api_key)
    provider = AiProvider(
        kind=body.kind, name=body.name, base_url=body.base_url, secret_name=secret_name
    )
    db.add(provider)
    db.commit()
    return _provider_out(provider)


@router.delete("/providers/{provider_id}")
def delete_provider(provider_id: int, admin: AdminUser, db: Db, request: Request) -> dict:
    provider = db.get(AiProvider, provider_id)
    if provider is None:
        raise not_found("provider_not_found", "No such provider")
    if provider.secret_name:
        request.app.state.secret_store.delete(provider.secret_name)
    db.delete(provider)
    request.app.state.gateway.invalidate()
    db.commit()
    return {"ok": True}


# -- profiles ----------------------------------------------------------


@router.get("/profiles")
def list_profiles(admin: AdminUser, db: Db) -> list[dict]:
    rows = db.execute(select(ModelProfile).order_by(ModelProfile.id)).scalars()
    return [_profile_out(p) for p in rows]


@router.post("/profiles", status_code=201)
def create_profile(body: ProfileIn, admin: AdminUser, db: Db) -> dict:
    provider = db.get(AiProvider, body.provider_id)
    if provider is None:
        raise not_found("provider_not_found", "No such provider")
    profile = ModelProfile(
        provider_id=provider.id,
        model_id=body.model_id,
        family=body.family,
        caps=body.caps.model_dump() if body.caps else _default_caps(provider.kind),
        params=body.params,
        extra_body=body.extra_body,
    )
    db.add(profile)
    db.commit()
    return _profile_out(profile)


@router.delete("/profiles/{profile_id}")
def delete_profile(profile_id: int, admin: AdminUser, db: Db, request: Request) -> dict:
    profile = db.get(ModelProfile, profile_id)
    if profile is None:
        raise not_found("profile_not_found", "No such profile")
    for assign in db.execute(
        select(TaskAssignment).where(TaskAssignment.profile_id == profile_id)
    ).scalars():
        db.delete(assign)
    db.delete(profile)
    request.app.state.gateway.invalidate(profile_id)
    db.commit()
    return {"ok": True}


def _default_caps(kind: str) -> dict:
    if kind == "mock":
        return MockBackend().capabilities().model_dump()
    caps = Capabilities()
    if kind == "llamacpp":
        # llama.cpp enforces response_format json_object via grammar.
        caps.structured_output = True
    return caps.model_dump()


# -- task routing ------------------------------------------------------


@router.get("/tasks")
def list_tasks(admin: AdminUser, db: Db) -> dict:
    out: dict[str, dict] = {}
    for task in AI_TASKS:
        assign = db.get(TaskAssignment, task)
        profile = db.get(ModelProfile, assign.profile_id) if assign else None
        provider = db.get(AiProvider, profile.provider_id) if profile else None
        out[task] = {
            "profile_id": profile.id if profile else None,
            "model": profile.model_id if profile else None,
            "provider": provider.name if provider else None,
            "active_preset": active_preset_name(db, task),
        }
    return out


@router.put("/tasks/{task}")
def assign_task(task: str, body: TaskAssignIn, admin: AdminUser, db: Db, request: Request) -> dict:
    if task not in AI_TASKS:
        raise ApiError("unknown_task", f"task must be one of {list(AI_TASKS)}")
    profile = db.get(ModelProfile, body.profile_id)
    if profile is None:
        raise not_found("profile_not_found", "No such profile")
    if task == "embeddings":
        caps = profile.caps or {}
        if not caps.get("embeddings"):
            raise ApiError(
                "no_embedding_support",
                f"Model '{profile.model_id}' does not advertise embeddings support",
            )
    assign = db.get(TaskAssignment, task)
    if assign is None:
        db.add(TaskAssignment(task=task, profile_id=profile.id))
    else:
        assign.profile_id = profile.id
    db.commit()
    return {"task": task, "profile_id": profile.id}


# -- presets -----------------------------------------------------------


@router.get("/presets")
def list_presets(admin: AdminUser, db: Db) -> list[dict]:
    rows = db.execute(select(Preset).order_by(Preset.id)).scalars()
    return [
        {"id": p.id, "name": p.name, "task": p.task, "params": p.params, "is_system": p.is_system}
        for p in rows
    ]


@router.post("/presets", status_code=201)
def upsert_preset(body: PresetIn, admin: AdminUser, db: Db) -> dict:
    unknown = set(body.params) - set(SAMPLING_PARAMS)
    if unknown:
        raise ApiError("unknown_params", f"Unknown sampling params: {sorted(unknown)}")
    preset = db.execute(select(Preset).where(Preset.name == body.name)).scalar_one_or_none()
    if preset is None:
        preset = Preset(name=body.name, task=body.task, params=body.params)
        db.add(preset)
    else:
        preset.params = body.params
        preset.task = body.task
    db.commit()
    return {"id": preset.id, "name": preset.name, "params": preset.params}


@router.put("/tasks/{task}/preset/{name}")
def choose_preset(task: str, name: str, admin: AdminUser, db: Db) -> dict:
    if task not in AI_TASKS:
        raise ApiError("unknown_task", f"task must be one of {list(AI_TASKS)}")
    if name and db.execute(select(Preset.id).where(Preset.name == name)).first() is None:
        raise not_found("preset_not_found", f"No preset named '{name}'")
    set_active_preset(db, task, name or None)
    return {"task": task, "active_preset": name or None}


# -- probes & tests ----------------------------------------------------


@router.post("/probe")
def probe(body: ProbeIn, admin: AdminUser) -> dict:
    """BYO-endpoint probe: /models + one test generation. Never raises."""
    return asyncio.run(
        probe_endpoint(body.base_url, body.api_key)
    )


@router.post("/test")
def test_profile(body: ChatTestIn, admin: AdminUser, db: Db, request: Request) -> dict:
    profile = db.get(ModelProfile, body.profile_id)
    if profile is None:
        raise not_found("profile_not_found", "No such profile")
    provider = db.get(AiProvider, profile.provider_id)
    try:
        backend = factory.build(provider, profile, request.app.state.secret_store)
    except ValueError as exc:
        raise ApiError("backend_config", str(exc)) from exc
    from app.ai.types import ChatMessage, GenerationRequest

    async def run() -> dict:
        try:
            result = await backend.generate(
                GenerationRequest(
                    messages=[ChatMessage(role="user", content=body.prompt)]
                )
            )
            return {"ok": True, "text": result.text[:500], "model": result.model}
        except Exception as exc:  # surfaced to the admin UI as structured info
            return {"ok": False, "error": str(exc)[:400]}

    return asyncio.run(run())


@router.post("/profiles/{profile_id}/probe")
def probe_profile(profile_id: int, admin: AdminUser, db: Db, request: Request) -> dict:
    """Re-probe a profile (llamacpp: /props caps; others: chat test)."""
    profile = db.get(ModelProfile, profile_id)
    if profile is None:
        raise not_found("profile_not_found", "No such profile")
    provider = db.get(AiProvider, profile.provider_id)
    backend = factory.build(provider, profile, request.app.state.secret_store)

    async def run() -> dict:
        info: dict = {"health": await backend.health()}
        if hasattr(backend, "detected_capabilities"):
            caps = await backend.detected_capabilities()
            info["caps"] = caps.model_dump()
        return info

    info = asyncio.run(run())
    profile.last_probe = info
    profile.probed_at = utcnow()
    if "caps" in info:
        profile.caps = info["caps"]
    db.commit()
    request.app.state.gateway.invalidate(profile_id)
    return info
