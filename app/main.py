"""Kai-Story Server application factory.

Run (dev):  ./run.sh            — or —  python -m app.main
Docs:       http://<host>:<port>/docs   (OpenAPI contract for Client + Admin)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
import httpx

import app as app_pkg
from app.api.v1 import api_router
from app.api.ws import router as ws_router
from app.core.config import Settings, get_settings
from app.core.errors import install_error_handlers
from app.core.secrets import SecretStore
from app.core.ws import EventBus
from app.db.engine import make_engine, make_session_factory
from app.db.models import Setting
from app.library.fetch import FetchJobs
from app.library.relocate import MoveJobs
from app.storage.roots import StorageRoots

log = logging.getLogger("kai")

OPENAPI_TAGS = [
    {"name": "system", "description": "Info, preflight, storage roots, setup wizard"},
    {"name": "auth", "description": "Login, sessions, bearer tokens"},
    {"name": "users", "description": "User administration"},
    {"name": "stories", "description": "Story browsing/playing (M2)"},
    {
        "name": "discover",
        "description": "The shelf: shared story cards, and starting your own telling of one",
    },
    {"name": "events", "description": "Durable event log (WS replay fallback)"},
    {"name": "ws", "description": "Realtime stream"},
]


def run_migrations(engine) -> None:
    """Apply Alembic migrations programmatically at startup."""
    from alembic import command
    from alembic.config import Config

    ini = Path(__file__).resolve().parent.parent / "alembic.ini"
    cfg = Config(str(ini))
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parent / "db" / "migrations"))
    cfg.attributes["configure_engine"] = engine
    command.upgrade(cfg, "head")


def _reachable_url(settings: Settings) -> str:
    """Where a browser on this machine should point.

    A server bound to 0.0.0.0 listens everywhere and nowhere you can type, so
    the address handed back is the loopback one.
    """
    host = settings.host
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{settings.port}"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        bus.attach_loop()
        log.info(
            "Kai-Story %s up — home=%s db=%s",
            app_pkg.__version__,
            settings.home,
            settings.db_path,
        )
        # A fresh install has no credentials, and a bare "up on :8300" reads
        # like an invitation to go look for some. Say it once, at boot.
        from app.setupmod.state import first_run_notice

        with application.state.session_factory() as db:
            notice = first_run_notice(db, _reachable_url(settings))
        if notice:
            log.info(notice)
        yield
        application.state.llamacpp.shutdown_all()
        application.state.comfy.shutdown()
        application.state.hf_client.close()

    application = FastAPI(
        title="Kai-Story Server",
        version=app_pkg.__version__,
        description="Self-hosted AI storytelling platform — the Server product.",
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )

    # State
    engine = make_engine(settings.db_path)
    application.state.settings = settings
    application.state.engine = engine
    application.state.session_factory = make_session_factory(engine)
    application.state.secret_store = SecretStore(
        settings.secret_key_path, settings.home / "secrets.json"
    )
    from app.ai.gateway import Gateway

    application.state.gateway = Gateway(application.state.session_factory, application.state.secret_store)
    application.state.storage_roots = StorageRoots.load(
        settings.storage_config_path, settings.home
    )
    application.state.storage_roots.ensure_dirs()
    bus = EventBus()
    application.state.event_bus = bus
    # One outbound client for Hugging Face, so the connection is reused across
    # a page's search + file listing, and so a test can swap it wholesale
    # instead of monkeypatching the network at whatever depth we happen to call.
    application.state.hf_client = httpx.Client(follow_redirects=True, timeout=30.0)
    application.state.fetch_jobs = FetchJobs(application.state)
    application.state.move_jobs = MoveJobs(application.state)

    if settings.run_migrations:
        run_migrations(engine)

    # Seed the curated presets from the plan once (editable afterwards).
    from app.db.models import Preset as _Preset

    _PRESET_SEEDS = {
        "Creative Writing": {"temperature": 1.1, "top_p": 0.95, "min_p": 0.05, "typical_p": 0.95},
        "Roleplay": {"temperature": 1.0, "top_p": 0.9, "frequency_penalty": 0.3, "min_p": 0.03},
        "Character Dialogue": {"temperature": 1.15, "top_p": 0.85, "frequency_penalty": 0.4},
        "Consistent Narrative": {"temperature": 0.75, "top_p": 0.9, "min_p": 0.05},
        "Experimental": {"temperature": 1.4, "top_p": 1.0, "top_k": 150, "typical_p": 0.8},
    }
    with application.state.session_factory() as db:
        existing = {p.name for p in db.query(_Preset).all()}
        for name, params in _PRESET_SEEDS.items():
            if name not in existing:
                db.add(_Preset(name=name, params=params, is_system=True))
        db.commit()

    # Managed llama.cpp runtime (configs persist; processes do not auto-start).
    from app.runtime.llamacpp import LlamaCppManager

    llamacpp = LlamaCppManager(settings.home, settings.home / "llamacpp.json")
    env_bin = os.environ.get("KAI_LLAMA_BIN")
    if env_bin:
        llamacpp.binary = env_bin
    else:
        with application.state.session_factory() as db:
            row = db.get(Setting, "llamacpp_binary_path")
            if row and isinstance(row.value, str):
                llamacpp.binary = row.value
    application.state.llamacpp = llamacpp

    # Image engine. Only an address is remembered; whether it answers is asked
    # fresh, because a ComfyUI that is off right now is a normal evening and not
    # a reason for Kai to refuse to start.
    from app.images.jobs import ImageJobs
    from app.runtime.comfyui import ComfyEngine

    comfy = ComfyEngine(settings.home / "comfyui.json")
    env_url = os.environ.get("KAI_COMFY_URL")
    if env_url:
        try:
            comfy.set_url(env_url)
        except Exception:  # noqa: BLE001 — a bad env var must not stop the boot
            log.warning("ignoring KAI_COMFY_URL=%s", env_url)
    application.state.comfy = comfy
    application.state.image_jobs = ImageJobs(application.state, comfy)

    # The one place that decides who may hold the GPU (§2a). Built after both
    # appetites exist — the story and the pictures — and it remembers the last
    # policy an admin chose. It owns no thread of its own: it is a gate that the
    # story and the render each pass through, so a Server with no engine and no
    # llama.cpp still boots and still tells the truth about what it found.
    from app.runtime.gpu import GpuScheduler

    gpu = GpuScheduler(application.state)
    with application.state.session_factory() as db:
        gpu.load(db)
        gpu.load_basalt(db)
    application.state.gpu = gpu

    # The managed install behind wizard step 5 (§2c). Nothing here downloads on
    # its own: the pin, the venv and the low-VRAM flags are decided in
    # app/runtime/comfyinstall.py, and a person presses the button.
    from app.runtime.comfyinstall import ComfyInstaller

    application.state.comfy_install = ComfyInstaller(
        application.state,
        application.state.storage_roots,
        comfy,
        settings.home / "comfyui-install.json",
    )

    # If Kai installed ComfyUI itself, remember how to start it: the install's
    # own venv python and main.py. A reboot must not turn the first picture
    # into "ComfyUI is not running" — the engine wakes itself on demand.
    if comfy._autostart is None:  # noqa: SLF001 — boot wiring, not a caller
        managed = application.state.comfy_install.install_dir()
        if (managed / "main.py").exists():
            comfy.set_autostart(
                [str(application.state.comfy_install.venv_python()), str(managed / "main.py")],
                str(managed),
            )

    install_error_handlers(application)

    from fastapi.middleware.cors import CORSMiddleware

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=settings.cors_allow_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router)
    application.include_router(ws_router)

    @application.get("/healthz", tags=["system"])
    def healthz() -> dict:
        return {"status": "ok", "version": app_pkg.__version__}

    # Admin SPA: served from a built bundle when present (built from admin/).
    admin_dist = Path(__file__).resolve().parent.parent / "admin" / "dist"
    if admin_dist.exists():

        @application.get("/admin/{path_of_page:path}", include_in_schema=False)
        def admin_spa(path_of_page: str):
            candidate = (admin_dist / path_of_page).resolve()
            if (
                path_of_page
                and candidate.is_file()
                and candidate.is_relative_to(admin_dist.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(admin_dist / "index.html")

        @application.get("/admin", include_in_schema=False)
        def admin_root():
            return FileResponse(admin_dist / "index.html")

    else:

        @application.get("/admin", include_in_schema=False)
        def admin_missing():
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "admin_not_built",
                        "message": "Admin SPA not built yet (admin/ build pending)",
                        "details": None,
                    }
                },
            )

    # Player PWA: served at / when a built Client bundle is present
    # (scripts/sync-client.sh copies ../Kai-Story-Client/build here).
    # This is what the setup wizard's QR code will point to. Registered last
    # so /api, /ws, /docs, /admin and /healthz always win.
    client_dist = Path(
        os.environ.get(
            "KAI_CLIENT_DIST", str(Path(__file__).resolve().parent.parent / "web" / "client")
        )
    )
    if client_dist.exists():

        @application.get("/{path_of_page:path}", include_in_schema=False)
        def client_spa(path_of_page: str):
            candidate = (client_dist / path_of_page).resolve()
            if (
                path_of_page
                and candidate.is_file()
                and candidate.is_relative_to(client_dist.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(client_dist / "index.html")

    return application


app = create_app()


def main() -> None:
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    main()
