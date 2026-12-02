#!/usr/bin/env bash
# Kai-Story Server — one-command dev start.
# Creates .venv on first run, installs deps, starts the server.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${KAI_PYTHON:-python3}"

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

exec .venv/bin/python -m app.main
