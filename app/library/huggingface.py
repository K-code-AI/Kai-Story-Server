"""Hugging Face reads the admin page needs before it commits gigabytes.

Nothing here writes to disk or to the database: it answers "what is in that
repo, how big is each file, what sha256 does Hugging Face claim", so the
download can be pre-flighted against free space and verified afterwards
instead of discovered afterwards. The HTTP client is always passed in — tests
hand over a `MockTransport` and the app hands over one real client — because
an admin's machine should not need internet access to list what it already
owns.

A token is optional and comes from the SecretStore, never from a request that
is going out: it is read at call time, sent to huggingface.co over HTTPS, and
is not returned, logged or stored by anything in this module. Without one a
gated repo is reported as gated with the page that has the terms; with one the
admin is still told which repos need terms accepted by *that* account.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx

from app.library import formats

BASE = "https://huggingface.co"
UA = {"User-Agent": "kai-story-server"}

# The name this secret is kept under in app/core/secrets.py. One name, so there
# is exactly one place to look when an admin asks where their token went.
HF_TOKEN_SECRET = "huggingface.token"


class HfError(Exception):
    """Upstream said no, or said nothing. `code` is what the page shows."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _headers(token: str | None) -> dict[str, str]:
    headers = dict(UA)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _send(
    client: httpx.Client, path: str, params: dict[str, Any], token: str | None
) -> httpx.Response:
    url = f"{BASE}{path}"
    try:
        return client.get(url, params=params, headers=_headers(token))
    except httpx.HTTPError as exc:  # DNS, refused, timeout — all the same to the admin
        raise HfError("hf_unavailable", f"Cannot reach Hugging Face: {exc}") from exc


def _get_json(
    client: httpx.Client, path: str, params: dict[str, Any] | None = None, token: str | None = None
) -> Any:
    res = _send(client, path, params or {}, token)
    if res.status_code in (401, 403):
        raise HfError(
            "hf_gated",
            f"{path.lstrip('/api/')} needs terms accepted on huggingface.co first"
            + ("" if token else " (or add a Hugging Face token on this server)"),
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


def search(
    client: httpx.Client,
    query: str,
    *,
    limit: int = 25,
    gguf_only: bool = False,
    token: str | None = None,
) -> list[dict]:
    """Model list for a search box, newest-interesting first.

    Sorted by download count rather than HF's default: someone looking for a
    story model wants the one people actually run, and a fuzzy text search
    with no popularity order is noise.
    """
    params: dict[str, Any] = {"search": query, "limit": max(1, min(limit, 100))}
    if gguf_only:
        params["filter"] = "gguf"
    payload = _get_json(client, "/api/models", params, token)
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


def file_list(
    client: httpx.Client, repo: str, revision: str = "main", token: str | None = None
) -> dict[str, Any]:
    """Every file in a repo with its size and, for LFS objects, its sha256.

    The sha is worth having before downloading: it is what lets us say "these
    bytes are the ones Hugging Face says they are" instead of "the size
    looked right", and the catalogue keys on that same sha256 either way.
    """
    payload = _get_json(
        client, f"/api/models/{repo}/tree/{revision}", {"recursive": "true"}, token
    )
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


def _get_text(client: httpx.Client, path: str, token: str | None = None) -> str | None:
    """Raw file text. A missing file is `None`; a refused one is still a refusal."""
    res = _send(client, path, {}, token)
    if res.status_code == 404:
        return None
    if res.status_code in (401, 403):
        raise HfError(
            "hf_gated",
            f"{repo_of(path)} is gated: its files are only readable by an account that "
            "has accepted the terms" + ("" if token else " — add a token on this server"),
        )
    if res.status_code >= 400:
        raise HfError("hf_error", f"Hugging Face answered HTTP {res.status_code}")
    return res.text


def repo_of(path: str) -> str:
    """`/SomeOrg/Some-Model/raw/main/README.md` -> `SomeOrg/Some-Model`."""
    parts = [p for p in path.split("/") if p]
    return "/".join(parts[:2]) if len(parts) >= 2 else path


_FRONT_MATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
_MARKDOWN = re.compile(r"\[([^\]]*)\]\([^)]*\)|!|[#*_>`|~]")


def _summary(text: str, limit: int = 600) -> str | None:
    """The first paragraph a human wrote, with the markdown scaffolding removed.

    Deliberately not the whole README: the admin is deciding whether to spend
    gigabytes and an afternoon, and a wall of badge images answers neither.
    """
    body = _FRONT_MATTER.sub("", text)
    for block in re.split(r"\n\s*\n", body):
        if block.lstrip().startswith(("![", "[!", "<", "|", "-+-")):
            continue
        line = " ".join(_MARKDOWN.sub(r"\1", part).strip() for part in block.splitlines())
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 40 or set(line) <= set("-=|# "):
            continue
        if len(line) > limit:
            cut = line[:limit].rsplit(" ", 1)[0]
            return cut + "…"
        return line
    return None


def _licence_names(info: dict[str, Any]) -> list[str]:
    """Licences as the uploader wrote them, from the card or from HF's tags.

    Names, not legal advice: the card is the thing to read, and `url` is next
    to this field in the response for exactly that reason.
    """
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    raw = card.get("license") or card.get("license_name") or []
    names = [raw] if isinstance(raw, str) else [x for x in raw if isinstance(x, str)]
    if not names:
        names = [
            tag.split(":", 1)[1]
            for tag in (info.get("tags") or [])
            if isinstance(tag, str) and tag.startswith("license:")
        ]
    out: list[str] = []
    for name in names:
        clean = name.strip()
        if clean and clean not in out:
            out.append(clean)
    return out


def model_card(
    client: httpx.Client, repo: str, revision: str = "main", token: str | None = None
) -> dict[str, Any]:
    """What the uploader says about a repo, before anyone commits gigabytes to it.

    The licence is the part that outlives the download: weights a story keeps
    producing from are still redistributable artefacts, and "I did not look" is
    not a licence. Everything here is what Hugging Face reported, not our
    reading of it — `unknown` stays `unknown` rather than becoming permissive.
    """
    info = _get_json(client, f"/api/models/{repo}", {}, token)
    if not isinstance(info, dict):
        raise HfError("hf_bad_response", f"{repo} sent a model page that is not an object")
    readme = _get_text(client, f"/{repo}/raw/{revision}/README.md", token)
    licences = _licence_names(info)
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    return {
        "repo": repo,
        "revision": revision,
        "url": f"{BASE}/{repo}",
        "gated": bool(info.get("gated")),
        "card_found": bool(card) or bool(readme),
        "licences": licences,
        "licence_note": (
            None
            if licences
            else "nothing in the card names a licence — read the page before downloading"
        ),
        "custom_terms": bool(card.get("license_link")),
        "task": info.get("pipeline_tag"),
        "downloads": _as_int(info.get("downloads")) or 0,
        "likes": _as_int(info.get("likes")) or 0,
        "tags": [t for t in (info.get("tags") or []) if isinstance(t, str)][:10],
        "summary": _summary(readme) if readme else None,
        "readme_chars": len(readme or ""),
    }
