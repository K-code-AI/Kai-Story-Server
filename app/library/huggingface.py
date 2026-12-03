"""Hugging Face reads the admin page needs before it commits gigabytes.

Nothing here writes to disk or to the database: it answers "what is in that
repo, how big is each file, what sha256 does Hugging Face claim", so the
download can be pre-flighted against free space and verified afterwards
instead of discovered afterwards. The HTTP client is always passed in — tests
hand over a `MockTransport` and the app hands over one real client — because
an admin's machine should not need internet access to list what it already
owns.

There is deliberately no token handling yet: gated repos are reported as
gated with the page that has the terms, rather than accepting a token we have
nowhere safe to keep it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from app.library import formats

BASE = "https://huggingface.co"
UA = {"User-Agent": "kai-story-server"}


class HfError(Exception):
    """Upstream said no, or said nothing. `code` is what the page shows."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _get_json(client: httpx.Client, path: str, params: dict[str, Any] | None = None) -> Any:
    url = f"{BASE}{path}"
    try:
        res = client.get(url, params=params or {}, headers=UA)
    except httpx.HTTPError as exc:  # DNS, refused, timeout — all the same to the admin
        raise HfError("hf_unavailable", f"Cannot reach Hugging Face: {exc}") from exc
    if res.status_code in (401, 403):
        raise HfError(
            "hf_gated",
            f"{path.lstrip('/api/')} needs terms accepted on huggingface.co first",
        )
    if res.status_code == 404:
        raise HfError("hf_not_found", "Hugging Face has no such model")
    if res.status_code >= 400:
        raise HfError("hf_error", f"Hugging Face answered HTTP {res.status_code}")
    try:
        return res.json()
    except ValueError as exc:
        raise HfError("hf_bad_response", "Hugging Face sent something that is not JSON") from exc


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def search(client: httpx.Client, query: str, *, limit: int = 25, gguf_only: bool = False) -> list[dict]:
    """Model list for a search box, newest-interesting first.

    Sorted by download count rather than HF's default: someone looking for a
    story model wants the one people actually run, and a fuzzy text search
    with no popularity order is noise.
    """
    params: dict[str, Any] = {"search": query, "limit": max(1, min(limit, 100))}
    if gguf_only:
        params["filter"] = "gguf"
    payload = _get_json(client, "/api/models", params)
    if not isinstance(payload, list):
        raise HfError("hf_bad_response", "Hugging Face sent a search result that is not a list")
    out = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        repo = row.get("id") or row.get("modelId")
        if not isinstance(repo, str) or "/" not in repo:
            continue
        tags = [t for t in (row.get("tags") or []) if isinstance(t, str)]
        out.append(
            {
                "repo": repo,
                "author": repo.split("/", 1)[0],
                "name": repo.split("/", 1)[1],
                "downloads": _as_int(row.get("downloads")) or 0,
                "likes": _as_int(row.get("likes")) or 0,
                "task": row.get("pipeline_tag"),
                "gated": bool(row.get("gated")),
                "tags": tags[:8],
                "updated": row.get("lastModified") or row.get("updatedAt"),
                "url": f"{BASE}/{repo}",
            }
        )
    out.sort(key=lambda m: (-m["downloads"], m["repo"]))
    return out


def file_list(client: httpx.Client, repo: str, revision: str = "main") -> dict[str, Any]:
    """Every file in a repo with its size and, for LFS objects, its sha256.

    The sha is worth having before downloading: it is what lets us say "these
    bytes are the ones Hugging Face says they are" instead of "the size
    looked right", and the catalogue keys on that same sha256 either way.
    """
    payload = _get_json(client, f"/api/models/{repo}/tree/{revision}", {"recursive": "true"})
    if not isinstance(payload, list):
        raise HfError("hf_bad_response", f"{repo} sent a file list that is not a list")
    files = []
    for row in payload:
        if not isinstance(row, dict) or row.get("type") not in (None, "file"):
            continue
        name = row.get("path") or row.get("rfilename")
        if not isinstance(name, str) or not name:
            continue
        lfs = row.get("lfs") if isinstance(row.get("lfs"), dict) else {}
        sha = lfs.get("oid")
        files.append(
            {
                "file": name,
                "bytes": _as_int(row.get("size")) or _as_int(lfs.get("size")),
                "sha256": sha if isinstance(sha, str) and len(sha) == 64 else None,
                "model_file": Path(name).suffix.lower() in formats.MODEL_SUFFIXES,
                "download_url": f"{BASE}/{repo}/resolve/{revision}/{name}",
            }
        )
    files.sort(key=lambda f: (-(f["bytes"] or 0), f["file"]))
    return {"repo": repo, "revision": revision, "files": files}
