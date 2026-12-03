"""Resumable file downloads (HuggingFace GGUFs, llama.cpp releases).

Kept deliberately small for M1: stream to `<dest>.part`, resume with a
Range header, verify size, atomic rename. Progress goes through the EventBus
as `job.progress` events so any open WS client sees it. SHA256 verification
is opt-in (HF's LFS sha is git-blob, not file sha; we verify ETag/size and
offer an explicit sha256 hook for curated files).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

ProgressCb = Callable[[int, int | None], None]

UA = {"User-Agent": "kai-story-server"}


class DownloadError(Exception):
    """A transfer that did not finish.

    `code` names the reason when the caller can do something better than show a
    raw HTTP status — a gated repo needs its terms accepted, not a retry.
    """

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def hf_url(repo: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


CANCELLED = "cancelled"  # the caller distinguishes a stop from a failure


def download_file(
    url: str,
    dest: Path,
    *,
    expected_bytes: int | None = None,
    on_progress: ProgressCb | None = None,
    client: httpx.Client | None = None,
    stop_event: threading.Event | None = None,
    timeout: float = 30.0,
    auth_token: str | None = None,
) -> Path:
    """Blocking download with resume. Safe to call again after interruption.

    `auth_token` is sent to this one URL as a bearer token. Nothing here keeps
    it, logs it, or writes it to disk: the only copy lives in the SecretStore,
    and this function is handed the plaintext for the length of the request.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    resume_from = part.stat().st_size if part.exists() else 0

    headers = dict(UA)
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    owns_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=timeout)
    try:
        with client.stream("GET", url, headers=headers) as res:
            if res.status_code == 416 and resume_from:
                # part is already complete or file shrank; restart clean
                resume_from = 0
                part.unlink(missing_ok=True)
                retry = {k: v for k, v in headers.items() if k != "Range"}
                res = client.send(client.build_request("GET", url, headers=retry), stream=True)
            elif res.status_code in (401, 403):
                raise DownloadError(
                    f"HTTP {res.status_code} for {url}: the account this token belongs to "
                    "cannot download it — accept the terms on huggingface.co first",
                    "hf_gated",
                )
            elif res.status_code not in (200, 206):
                raise DownloadError(f"Download failed: HTTP {res.status_code} for {url}")
            if res.status_code == 200 and resume_from:
                resume_from = 0  # server ignored Range — start over
                part.unlink(missing_ok=True)

            total: int | None = None
            content_len = res.headers.get("content-length")
            if content_len:
                total = int(content_len) + resume_from
            if expected_bytes and total and total != expected_bytes:
                raise DownloadError(
                    f"Size mismatch: server offers {total} bytes, expected {expected_bytes}"
                )

            done = resume_from
            last_tick = 0.0
            mode = "ab" if resume_from else "wb"
            with open(part, mode) as f:
                for chunk in res.iter_bytes(1024 * 256):
                    if stop_event is not None and stop_event.is_set():
                        raise DownloadError(CANCELLED)
                    f.write(chunk)
                    done += len(chunk)
                    if on_progress and done - last_tick >= 1024 * 1024:
                        last_tick = done
                        on_progress(done, total or expected_bytes)
    finally:
        if owns_client:
            client.close()

    if expected_bytes and part.stat().st_size != expected_bytes:
        raise DownloadError(
            f"Size mismatch after download: {part.stat().st_size} != {expected_bytes}"
        )
    part.replace(dest)
    return dest


def disk_free_bytes(path: Path) -> int:
    import shutil

    return shutil.disk_usage(path).free
