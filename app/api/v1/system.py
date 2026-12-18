"""System endpoints: info, preflight, storage roots, setup wizard (steps 1–3)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

import app
from app.auth.deps import AdminOrSetup, AdminUser, Db, has_users
from app.auth.security import USERNAME_RE, create_session, hash_password
from app.core.errors import ApiError, conflict
from app.db.models import User
from app.setupmod.preflight import run_preflight
from app.setupmod.state import (
    has_admin,
    is_complete,
    set_complete,
    wizard_status,
)
from app.api.v1.schemas import (
    SetupAdminRequest,
    StorageRootsIn,
    UserOut,
)

router = APIRouter(tags=["system"])


def _roots(request: Request):
    return request.app.state.storage_roots


def _roots_all_chosen(request: Request) -> bool:
    return all(spec.chosen for spec in _roots(request).roots.values())


@router.get("/system/info")
def system_info(db: Db, request: Request) -> dict:
    settings = request.app.state.settings
    # The admin door lives on the Server's own origin, which a dev-mode client
    # behind a proxy cannot guess — so the Server says it outright.
    host = settings.host if settings.host not in ("0.0.0.0", "") else "localhost"
    return {
        "name": "Kai-Story Server",
        "version": app.__version__,
        "setup_complete": is_complete(db),
        "has_users": has_users(db),
        "admin_url": f"http://{host}:{settings.port}/admin",
    }


@router.get("/system/gpu")
def gpu_state(request: Request, admin: AdminUser) -> dict:
    """Who holds the card right now: the gate, the models, the VRAM (§3.7).

    Admin-only because it names the models on this machine and what the server
    is willing to throw off the GPU for a picture. It never raises: an engine
    that is switched off is the most useful thing this page can report.
    """
    return request.app.state.gpu.snapshot()


class GpuPolicyIn(BaseModel):
    policy: str = Field(min_length=1, max_length=24)
    basalt_url: str | None = Field(default=None, max_length=256)


@router.put("/system/gpu")
def gpu_policy(body: GpuPolicyIn, db: Db, admin: AdminUser, request: Request) -> dict:
    """Choose the arbitration policy: `coexist`, `image-first`, `serialize`."""
    gpu = request.app.state.gpu
    try:
        gpu.set_policy(body.policy)
    except ValueError as exc:
        raise ApiError("unknown_policy", str(exc), 400) from exc
    if body.basalt_url is not None:
        gpu.set_basalt_url(body.basalt_url)
    gpu.save(db)
    return gpu.snapshot()


@router.post("/system/preflight")
def preflight(request: Request, db: Db, admin: AdminOrSetup) -> dict:
    """Run the hardware probe. Public before bootstrap, admin after."""
    report = run_preflight(_roots(request).root_path("data"))
    return report


@router.get("/system/storage")
def get_storage(request: Request, db: Db, admin: AdminOrSetup) -> dict:
    report = _roots(request).report()
    report["roots_all_chosen"] = _roots_all_chosen(request)
    return report


@router.put("/system/storage")
def set_storage(
    body: StorageRootsIn, request: Request, db: Db, admin: AdminOrSetup
) -> dict:
    """Choose/move storage roots (wizard step 2; Admin→Storage later).

    M0 validates writability and persists. The guided relocation wizard
    (copy + checksum + atomic switch) lands in M3 with the model library.
    """
    roots = _roots(request)
    updates = {
        name: value
        for name, value in (
            ("data", body.data),
            ("models", body.models),
            ("comfyui", body.comfyui),
        )
        if value is not None
    }
    if not updates:
        raise ApiError("no_roots", "Provide at least one root path to set")
    for name, path in updates.items():
        roots.validate_root_path(name, __import__("pathlib").Path(path))
    for name, path in updates.items():
        roots.roots[name].path = Path(path).expanduser()
        roots.roots[name].chosen = True
    roots.save()
    roots.ensure_dirs()
    return roots.report()


# -- moving a root ----------------------------------------------------------


class MoveIn(BaseModel):
    root: str = Field(pattern="^(data|models|comfyui)$")
    target: str = Field(min_length=1, max_length=400)


def _moves(request: Request):
    return request.app.state.move_jobs


@router.get("/system/move/plan")
def move_plan(
    request: Request,
    db: Db,
    admin: AdminOrSetup,
    root: str = Query(pattern="^(data|models|comfyui)$"),
    target: str = Query(min_length=1, max_length=400),
) -> dict:
    """What moving `root` to `target` would cost, and why not to (yet)."""
    return _moves(request).plan(db, root, target)


@router.post("/system/move", status_code=202)
def move_start(body: MoveIn, request: Request, db: Db, admin: AdminOrSetup) -> dict:
    """Copy the root now; the pointer moves only once every file has been proven."""
    return {"job": _moves(request).start(db, body.root, body.target).as_dict()}


@router.get("/system/moves")
def move_list(request: Request, admin: AdminOrSetup) -> dict:
    return {"jobs": _moves(request).list()}


@router.post("/system/moves/{job_id:path}/cleanup")
def move_cleanup(job_id: str, request: Request, db: Db, admin: AdminOrSetup) -> dict:
    """Delete the old copy. The only way the old disk space comes back."""
    return {"job": _moves(request).cleanup(job_id)}


@router.delete("/system/moves/{job_id:path}")
def move_cancel(job_id: str, request: Request, db: Db, admin: AdminOrSetup) -> dict:
    return {"job": _moves(request).cancel(job_id).as_dict()}


@router.get("/setup/status")
def setup_status(request: Request, db: Db, admin: AdminOrSetup) -> dict:
    return wizard_status(
        db,
        storage_roots_ok=_roots_all_chosen(request),
        images=_images_step(request),
    )


def _images_step(request: Request) -> dict | None:
    """Step 5 as the engine actually is: answered, skipped, or still open."""
    installer = getattr(request.app.state, "comfy_install", None)
    if installer is None:
        return None
    status = installer.status()
    return {
        "done": bool(status.get("connected")) or bool(status.get("skipped")),
        "outcome": status.get("outcome"),
        "skipped": bool(status.get("skipped")),
        "connected": bool(status.get("connected")),
        "repairable": bool(status.get("repairable")),
    }


@router.post("/setup/admin", status_code=201)
def create_first_admin(
    body: SetupAdminRequest,
    request: Request,
    db: Db,
    response: Response,
) -> dict:
    """Wizard step 3: bootstrap the first admin. Only possible with zero users."""
    if has_users(db):
        raise conflict("already_bootstrapped", "Users exist; use /auth/login")
    if not USERNAME_RE.match(body.username):
        raise ApiError(
            "invalid_username",
            "Username must be 3-63 chars: letters, digits, dots, dashes, underscores",
        )
    user = User(
        username=body.username, password_hash=hash_password(body.password), role="admin"
    )
    db.add(user)
    db.flush()
    _, session_token = create_session(db, user, request.app.state.settings)
    db.commit()
    _set_session_cookie(response, session_token, request)
    return {"user": UserOut.model_validate(user, from_attributes=True).model_dump()}


@router.post("/setup/complete")
def complete_setup(request: Request, db: Db, admin: AdminOrSetup) -> dict:
    if not _roots_all_chosen(request):
        raise ApiError("storage_not_chosen", "Choose all storage roots first")
    if not has_admin(db):
        raise ApiError("no_admin", "Create the admin account first")
    set_complete(db, True)
    return {"setup_complete": True}


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    settings = request.app.state.settings
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        max_age=settings.session_ttl_days * 86400,
        path="/",
    )
