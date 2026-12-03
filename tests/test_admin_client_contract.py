"""The admin SPA and the API must not drift apart silently.

`admin/src/api.js` is hand-written and there is no generated client, so the
only thing standing between a renamed route and a broken admin page is this:
every path the browser is told to call has to exist in the OpenAPI document
the server is actually serving. It caught nothing when written and everything
when a route was renamed on purpose to check.
"""

import re
from pathlib import Path

import pytest

API_JS = Path(__file__).resolve().parents[1] / "admin" / "src" / "api.js"

pytestmark = pytest.mark.skipif(not API_JS.exists(), reason="admin SPA not checked out")

# `${qs(params)}` is an optional query string, not a path segment.
_QUERY = re.compile(r"\$\{qs\([^)]*\)\}")
# Any other interpolation stands for one path segment on both sides.
_SEGMENT = re.compile(r"\$\{[^}]*\}|\{[^}]*\}")


def _shape(path: str) -> str:
    path = path.split("?", 1)[0]
    path = _QUERY.sub("", path)
    return _SEGMENT.sub("*", path).rstrip("/")


def _client_paths() -> set[str]:
    src = API_JS.read_text(encoding="utf-8")
    literals = re.findall(r"[`'](/api/[^`'\n]*)", src)
    assert literals, "no API calls found in admin/src/api.js — did the file move?"
    return {_shape(p) for p in literals}


def _server_paths(client) -> set[str]:
    spec = client.get("/openapi.json").json()
    return {_shape(p) for p in spec["paths"]}


def test_every_path_the_admin_page_calls_exists(client):
    missing = sorted(_client_paths() - _server_paths(client))
    assert not missing, f"admin/src/api.js calls routes the server does not have: {missing}"
