#!/usr/bin/env bash
# Kai-Story Server — one-command dev start.
# Creates .venv on first run, installs deps, builds the admin page when it
# is missing or stale, then starts the server. Everything it cannot do
# without is named here, before anything else runs.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${KAI_PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Kai-Story needs Python 3.12 or newer, but '$PYTHON' was not found." >&2
  echo "Install it, or point KAI_PYTHON at one, and run this script again." >&2
  exit 1
fi

if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  ver="$("$PYTHON" --version 2>&1)"
  echo "Kai-Story needs Python 3.12 or newer; '$PYTHON' is $ver." >&2
  echo "Install a newer Python, or point KAI_PYTHON at one, and run again." >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  echo "Creating virtualenv (.venv)…"
  "$PYTHON" -m venv .venv
  .venv/bin/pip install --upgrade pip >/dev/null
fi

# Install/refresh deps when requirements are newer than the stamp file.
if [[ ! -f .venv/.deps-stamp || requirements.txt -nt .venv/.deps-stamp ]]; then
  echo "Installing dependencies…"
  .venv/bin/pip install -r requirements.txt
  touch .venv/.deps-stamp
fi

# The admin page is a built bundle served from admin/dist. Build it when it
# is missing or older than its sources, so a fresh clone needs no extra step.
if ! command -v npm >/dev/null 2>&1; then
  echo "The admin page is built with npm, and npm was not found." >&2
  echo "Install Node.js and npm — on some systems (Arch, for one) they are" >&2
  echo "separate packages — then run this script again." >&2
  exit 1
fi
if [[ ! -f admin/dist/index.html ]] || \
   [[ -n "$(find admin/src admin/index.html -newer admin/dist/index.html 2>/dev/null | head -1)" ]]; then
  echo "Building the admin page…"
  cd admin
  [[ -d node_modules ]] || npm install --no-audit --no-fund
  npm run build
  cd ..
fi

exec .venv/bin/python -m app.main
