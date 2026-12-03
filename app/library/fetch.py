"""Fetch a file from Hugging Face into a root, and end up with a catalogue entry.

The download itself is `app.runtime.downloads.download_file` — resume and
size checks were solved there for the llama.cpp binaries and are not solved
twice here. What this adds is the part a plain downloader cannot do: it asks
Hugging Face for the file's size *before* spending the disk, verifies the
sha256 Hugging Face claims *after*, and registers the result by content, so a
re-download of a model that is already on another drive becomes a hardlink and
a report, not 12 GB of second opinion.

Jobs live in memory only. A server restart mid-download loses the job, not the
bytes: the `.part` file is still there and the next attempt resumes it, which
is the honest trade for not inventing a job table before anything needs one.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.core.errors import ApiError
from app.db.models import ModelAsset, ModelFile
from app.library import catalogue, huggingface
from app.runtime.downloads import (
    CANCELLED,
    DownloadError,
    disk_free_bytes,
    download_file,
    hf_url,
)

KEEP_JOBS = 50


class Cancelled(Exception):
    """Raised inside the worker when the admin asked for it to stop."""


@dataclass
class Job:
    id: str
    repo: str
    file: str
    revision: str
    root: str
    rel: str
    total_bytes: int | None = None
    done_bytes: int = 0
    status: str = "running"  # running | complete | linked | already | failed | cancelled
    error: str | None = None
    asset_id: int | None = None
    method: str | None = None  # download | hardlink
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "repo": self.repo,
            "file": self.file,
            "revision": self.revision,
            "root": self.root,
            "path": self.rel,
            "done_bytes": self.done_bytes,
            "total_bytes": self.total_bytes,
            "pct": round(self.done_bytes * 100 / self.total_bytes, 1) if self.total_bytes else None,
            "status": self.status,
            "error": self.error,
            "asset_id": self.asset_id,
            "method": self.method,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class FetchJobs:
    """In-process download jobs, keyed by repo+file so a double click is one job."""

    def __init__(self, state: Any) -> None:
        self._state = state
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)
        return [j.as_dict() for j in jobs[:KEEP_JOBS]]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job is None:
            raise ApiError("not_found", "No such job", 404)
        if job.status == "running":
            job.cancel.set()
        return job

    def start(
        self,
        *,
        repo: str,
        file: str,
        revision: str = "main",
        root: str = "models",
        path: str | None = None,
    ) -> Job:
        """Pre-flight synchronously, then hand the bytes to a thread.

        The listing, the free-space check and the "we already have this" check
        all happen on the request, because each one can answer without moving
        gigabytes and an admin would rather hear it now than watch a progress
        bar crawl towards a failure.
        """
        rel = path or Path(file).name
        dest = self._state.storage_roots.resolve(f"{root}:{rel}")
        job_id = f"{repo}@{revision}:{file}"
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None and existing.status == "running":
                return existing

        listing = huggingface.file_list(self._state.hf_client, repo, revision)
        match = next((f for f in listing["files"] if f["file"] == file), None)
        if match is None:
            raise ApiError(
                "hf_file_not_found",
                f"{file} is not in {repo}@{revision}",
                404,
                {"files": [f["file"] for f in listing["files"][:20]]},
            )

        job = Job(
            id=job_id,
            repo=repo,
            file=file,
            revision=revision,
            root=root,
            rel=rel,
            total_bytes=match["bytes"],
        )
        if self._nothing_to_do(job, dest, match):
            job.finished_at = time.time()
            with self._lock:
                self._remember(job)
            self._publish(job)
            return job
        self._check_space(job, dest)

        job.method = "download"
        with self._lock:
            # Re-check under the lock: two requests can pass the first check
            # together, and only one of them should own the thread.
            winner = self._jobs.get(job_id)
            if winner is not None and winner.status == "running":
                return winner
            self._remember(job)
        threading.Thread(target=self._run, args=(job, dest, match), daemon=True).start()
        return job

    # -- worker -------------------------------------------------------------

    def _run(self, job: Job, dest: Path, match: dict[str, Any]) -> None:
        self._publish(job)
        try:
            self._fetch(job, dest, match)
        except Cancelled:
            job.status = "cancelled"
            job.error = "stopped; the partial file stays put and the next attempt resumes it"
        except ApiError as exc:
            job.status = "failed"
            job.error = exc.message
        except huggingface.HfError as exc:
            job.status = "failed"
            job.error = exc.message
        except DownloadError as exc:
            if str(exc) == CANCELLED:
                job.status = "cancelled"
                job.error = "stopped; the partial file stays put and the next attempt resumes it"
            else:
                job.status = "failed"
                job.error = str(exc)
        except Exception as exc:  # a thread that dies quietly is worse than one that fails loudly
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.finished_at = time.time()
            try:
                self._publish(job)
            except Exception:  # never let a dead event loop mask the real result
                pass

    def _fetch(self, job: Job, dest: Path, match: dict[str, Any]) -> None:
        last_publish = [0.0]

        def progress(done: int, total: int | None) -> None:
            if job.cancel.is_set():
                raise Cancelled()
            job.done_bytes = done
            job.total_bytes = total or job.total_bytes
            # One event a second, not one per megabyte: a 12 GB model would
            # otherwise fill the replay log with ten thousand copies of "still
            # going" and make every later reader scroll past them.
            if time.time() - last_publish[0] >= 1.0:
                last_publish[0] = time.time()
                self._publish(job)

        download_file(
            hf_url(job.repo, job.file, job.revision),
            dest,
            expected_bytes=job.total_bytes,
            on_progress=progress,
            stop_event=job.cancel,
            client=self._state.hf_client,
        )
        digest = catalogue.checksum_of(dest)
        claimed = match.get("sha256")
        if claimed and digest != claimed:
            # The bytes are not the bytes we were promised; keeping them would
            # put a wrong model where the admin expects the one they picked.
            dest.unlink(missing_ok=True)
            raise ApiError(
                "checksum_mismatch",
                f"{job.file} hashed to {digest[:12]}…, Hugging Face said {claimed[:12]}…",
                502,
            )
        with self._state.session_factory() as db:
            asset, action = catalogue.register_path(
                db,
                self._state.storage_roots,
                dest,
                origin="download",
                source_repo=job.repo,
                source_revision=job.revision,
                source_file=job.file,
            )
        job.asset_id = asset.id
        if action in ("linked", "known"):
            job.status, job.method = "linked", "hardlink"
        else:
            job.status, job.method = "complete", "download"

    # -- pre-flight ---------------------------------------------------------

    def _nothing_to_do(self, job: Job, dest: Path, match: dict[str, Any]) -> bool:
        """Answer the request from what is already catalogued, if we can.

        The case worth building this for is the content match: the bytes are
        often already on this machine under another name, and nobody typing a
        repo into a search box is going to remember that. A link answers the
        request and 12 GB of second opinion does not. A file we have never
        catalogued is refused rather than overwritten — something unknown is
        somebody else's until an admin says otherwise.
        """
        ref = f"{job.root}:{job.rel}"
        claimed = match.get("sha256")
        roots = self._state.storage_roots
        with self._state.session_factory() as db:
            here = db.scalar(select(ModelFile).where(ModelFile.ref == ref))
            if here is not None:
                if claimed is None or here.asset.checksum == claimed:
                    job.status, job.method = "already", "catalogued"
                    job.asset_id = here.asset_id
                    job.done_bytes = job.total_bytes or 0
                    return True
                # Same path, different bytes upstream: fall through and let the
                # download retarget the entry instead of leaving a description
                # of a file that stopped existing.
            elif dest.exists():
                raise ApiError(
                    "path_taken",
                    f"{ref} exists and is not catalogued; scan {job.root} or pick another name",
                    409,
                )
            if claimed:
                asset = db.scalar(select(ModelAsset).where(ModelAsset.checksum == claimed))
                if asset is not None and catalogue.home_file(roots, asset) is not None:
                    _, method = catalogue.place(
                        db, roots, asset, job.root, job.rel, source_repo=job.repo, origin="download"
                    )
                    job.status, job.method, job.asset_id = "linked", method, asset.id
                    job.done_bytes = job.total_bytes or 0
                    return True
        return False

    def _check_space(self, job: Job, dest: Path) -> None:
        if not job.total_bytes:
            return
        probe = dest.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = disk_free_bytes(probe)
        if free < job.total_bytes:
            raise ApiError(
                "insufficient_disk",
                f"{job.file} needs {job.total_bytes / 1024**3:.1f} GB and {probe} has "
                f"{free / 1024**3:.1f} GB free",
                409,
            )

    def _publish(self, job: Job) -> None:
        from app.core.ws import publish_event

        with self._state.session_factory() as db:
            publish_event(db, self._state.event_bus, "job.progress", {"job": job.id, **job.as_dict()})

    def _remember(self, job: Job) -> None:
        self._jobs[job.id] = job
        stale = len(self._jobs) - KEEP_JOBS
        if stale > 0:
            for old in sorted(
                (j for j in self._jobs.values() if j.status != "running"),
                key=lambda j: j.started_at,
            )[:stale]:
                self._jobs.pop(old.id, None)
