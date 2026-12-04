# Kai-Story — Server

Self-hosted AI storytelling platform — the **Server** product. Owns AI access,
story systems, memory, data and administration. See `../BUILD_PLAN.md`.

## Dev quickstart

```bash
./run.sh                 # creates .venv, installs deps, starts on :8300
```

- API docs (OpenAPI contract): `http://localhost:8300/docs`
- Health: `GET /healthz`
- Setup wizard API (steps 1–5 live): `POST /api/v1/system/preflight`,
  `PUT /api/v1/system/storage`, `POST /api/v1/setup/admin`, `POST /api/v1/setup/complete`, and
  step 5's three doors under `/api/v1/setup/comfyui` — `GET` status, `POST install|cancel|skip|
  connect|checkpoint|start|stop|repair`
- Picture assets (admin only): `GET /api/v1/images/assets` — per kind, what the engine's own
  loader nodes offer next to what the catalogue holds — plus `POST /api/v1/images/assets/link`
  (hardlink known bytes into `comfyui:models/<folder>`, reporting `hardlink` or `copy`) and
  `POST /api/v1/images/assets/fetch`. Both write under `comfyui:` because it is the only root
  the engine reads; there is no delete here — deletion belongs to `/api/v1/library`, where the
  other copies and the licence are visible.
- Realtime: `WS /ws?token=…&last_seq=…` (durable events, resume-by-seq)

Env (all `KAI_`-prefixed): `KAI_HOME` (default `~/.kai-story`), `KAI_HOST`, `KAI_PORT`.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

## Conventions

- **Path rule**: the database stores `<root>:<relative/path>` references only
  (`data:`, `models:`, `comfyui:`). Absolute paths in the DB are a bug — they
  break storage relocation. Resolve via `app.storage.roots.StorageRoots`.
- **Errors**: every API error is `{"error": {"code", "message", "details"}}`.
- **Auth**: session cookie for the admin SPA; `kas_…` bearer tokens for API/PWA
  clients; only token hashes are stored.
- Migrations run automatically at startup (Alembic); add one per schema change.
