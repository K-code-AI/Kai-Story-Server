"""Serving the pictures this server already holds.

A character imported from a card keeps its art, a story can carry a cover and
a scene has slots for generated backgrounds — all of them a `data:...` ref in a
row plus bytes under the `data` root. Until now the ref was the end of the
road: the Client could say "there is a portrait" and had nowhere to ask for it,
so every cast list drew a letter tile.

Two rules keep this from being a file read with a login in front of it. The
first is the prefix list below: what lives under it is art the server means to
show, and everything else under `data:` — saves, exports, whatever a later
feature writes next door — is refused even for an admin. The second is that the
media type comes from the bytes and not from the end of the ref, so a ref
pointing at a stray `.json` gets a refusal instead of a download. SVG is left
out on purpose: an SVG served from the same origin as the API is a script tag
that already knows who you are.

Auth is the same bearer token every other endpoint uses, which is why the
Client pulls a picture into a blob URL instead of putting the ref straight into
an `<img src>`. A URL that works with no header is a URL that also works in
somebody else's browser history, and these are people's faces.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Header, Query
from starlette.requests import Request
from starlette.responses import Response

from app.auth.deps import CurrentUser
from app.core.errors import ApiError
from app.storage.roots import StorageError

router = APIRouter(tags=["media"])

# Refs this route will open, relative to the `data` root. `cards/` is where an
# imported card's portrait lands today; `media/` is where generated covers,
# portraits and scene art will land. A new kind of art means a new prefix here,
# which is the whole privacy model in one tuple.
SERVED_PREFIXES = ("cards/", "media/")

# Big enough for a generated scene illustration, small enough that one request
# cannot be turned into a memory problem on a machine also holding a model.
MAX_MEDIA_BYTES = 32 * 1024 * 1024

# Magic bytes and the type they mean. `RIFF` is not enough on its own — the
# fourcc eight bytes later is what makes it a WebP instead of an AVI — so that
# one is checked separately below rather than pretending a four-byte prefix is
# twelve bytes long.
_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"RIFF", "image/webp"),
    (b"GIF89a", "image/gif"),
    (b"GIF87a", "image/gif"),
    (b"\xff\xd8\xff", "image/jpeg"),
)


@router.get("/media")
def read_media(
    request: Request,
    user: CurrentUser,  # noqa: ARG001 — the dependency is the point, the value is not
    ref: str = Query(..., min_length=5, max_length=500),
    if_none_match: str | None = Header(default=None),
) -> Response:
    """Return the bytes behind a `data:` ref, if they are a picture we may show."""
    path = _served_path(request, ref)
    try:
        info = path.stat()
    except OSError:
        raise ApiError(
            "media_missing",
            f"There is no stored file behind '{ref}'",
            404,
        ) from None
    if not Path.is_file(path):
        raise ApiError("media_missing", f"'{ref}' is not a file", 404)

    etag = _etag(info.st_mtime_ns, info.st_size)
    headers = _headers(ref, etag)
    if if_none_match and _etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)

    if info.st_size > MAX_MEDIA_BYTES:
        raise ApiError(
            "media_too_large",
            f"The file behind '{ref}' is {info.st_size} bytes, over the "
            f"{MAX_MEDIA_BYTES}-byte limit this route serves.",
            413,
        )
    data = path.read_bytes()
    media_type = _sniff(data)
    if media_type is None:
        raise ApiError(
            "not_an_image",
            f"'{ref}' is not a picture Kai can show. Only PNG, JPEG, GIF and "
            "WebP are served from storage.",
            415,
        )
    return Response(content=data, media_type=media_type, headers=headers)


# ------------------------------------------------------------------ helpers


def _served_path(request: Request, ref: str) -> Path:
    """Turn a ref into a path, refusing anything outside the served prefixes.

    `resolve()` already rejects `..` and absolute paths, so the prefix check is
    not an escape guard — it is the statement of which directories are art.
    """
    root, sep, rel = ref.partition(":")
    if not sep or root != "data":
        raise ApiError(
            "media_ref_unsupported",
            "Only 'data:' references can be served as media. Model files are "
            "not served over this route.",
            404,
        )
    normalised = rel.replace("\\", "/").lstrip("/")
    if not normalised.startswith(SERVED_PREFIXES):
        raise ApiError(
            "media_not_public",
            f"'{ref}' is not one of the folders Kai serves as art "
            f"({', '.join(SERVED_PREFIXES)}).",
            403,
        )
    try:
        return request.app.state.storage_roots.resolve(f"data:{normalised}")
    except StorageError as exc:
        raise ApiError("invalid_media_ref", exc.message, 400) from None


def _sniff(data: bytes) -> str | None:
    for signature, media_type in _SIGNATURES:
        if not data.startswith(signature):
            continue
        if media_type == "image/webp" and data[8:12] != b"WEBP":
            continue  # any RIFF container: audio, video, ANIM
        return media_type
    return None


def _etag(mtime_ns: int, size: int) -> str:
    # Not a hash of the bytes: two people refetching one portrait is cheap,
    # hashing a multi-megabyte illustration on every request is not, and the
    # only change we care about is "the file behind this ref was rewritten".
    return f'"{mtime_ns:x}-{size:x}"'


def _etag_matches(header: str, etag: str) -> bool:
    wanted = etag.removeprefix("W/")
    return any(cand.strip().removeprefix("W/") == wanted for cand in header.split(","))


def _headers(ref: str, etag: str) -> dict[str, str]:
    name = Path(ref.replace("\\", "/")).name or "image"
    return {
        "ETag": etag,
        # private: these are one household's character art, no shared cache or
        # CDN should be holding them.
        "Cache-Control": "private, max-age=3600",
        "Content-Disposition": f'inline; filename="{name}"',
        "X-Content-Type-Options": "nosniff",
    }
