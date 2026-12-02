#!/usr/bin/env bash
# Copy a built Client bundle into web/client so the Server can serve the PWA
# (same-origin API + the URL behind the setup wizard QR code).
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:-../Kai-Story-Client/build}"
if [[ ! -f "$SRC/index.html" ]]; then
  echo "No built client at $SRC — run 'npm run build' in Kai-Story-Client first." >&2
  exit 1
fi
rm -rf web/client
mkdir -p web
cp -r "$SRC" web/client
echo "Client bundle installed at web/client ($(find web/client -type f | wc -l) files)"
