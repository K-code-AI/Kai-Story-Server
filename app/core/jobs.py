"""Long operations the admin started, and how they report back.

A download and a disk move have nothing in common except what the person
watching them needs: a byte counter, a button that stops it, a status that says
what happened, and an event on the bus so a page closed during the work catches
up when it opens again. That part lives here once, which is also why the two
kinds of work look identical in the admin instead of teaching the same lesson
twice.

Jobs live in memory. A restart loses the list, not the work: a download keeps
its `.part` and resumes, a finished-but-unswitched move stays where the copy
is and says so. Nothing here pretends to be a job queue, because nothing needs
one yet — there is no scheduling, no retry, and no worker that outlives the
process.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Protocol

from app.core.errors import ApiError
from app.core.ws import publish_event

KEEP_JOBS = 50


class Cancelled(Exception):
    """Raised inside the worker when the admin asked for it to stop.

    A worker that notices the stop flag itself gets to say *why* it stopped in
    its own words; the registry only turns the exception into a status.
    """


class JobLike(Protocol):
    """What a registry needs from a job. Each kind adds its own fields."""

    id: str
    kind: str
    status: str
    error: str | None
    error_code: str | None
    started_at: float
    finished_at: float | None
    cancel: threading.Event

    def as_dict(self) -> dict[str, Any]: ...


class JobRegistry:
    """In-process jobs, keyed so that asking twice for one job is one job."""

    def __init__(self, state: Any, keep: int = KEEP_JOBS) -> None:
        self._state = state
        self._keep = keep
        self._lock = threading.Lock()
        self._jobs: dict[str, JobLike] = {}

    # -- reading ------------------------------------------------------------

    def list(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)
            if kind is not None:
                jobs = [j for j in jobs if j.kind == kind]
        return [j.as_dict() for j in jobs[: self._keep]]

    def get(self, job_id: str) -> JobLike | None:
        with self._lock:
            return self._jobs.get(job_id)

    def running(self, kind: str | None = None) -> list[JobLike]:
        with self._lock:
            return [
                j
                for j in self._jobs.values()
                if j.status == "running" and (kind is None or j.kind == kind)
            ]

    # -- driving ------------------------------------------------------------

    def cancel(self, job_id: str) -> JobLike:
        job = self.get(job_id)
        if job is None:
            raise ApiError("not_found", f"No job '{job_id}' in this process", 404)
        job.cancel.set()
        return job

    def remember(self, job: JobLike) -> None:
        """Add a job and drop the oldest finished ones past the cap.

        Running jobs are never evicted: dropping one would leave its thread
        publishing events about a job nobody can list, and would silently free
        the admin to start a second copy of it.
        """
        with self._lock:
            self._jobs[job.id] = job
            self._evict()

    def _evict(self) -> None:
        stale = len(self._jobs) - self._keep
        if stale > 0:
            for old in sorted(
                (j for j in self._jobs.values() if j.status != "running"),
                key=lambda j: j.started_at,
            )[:stale]:
                self._jobs.pop(old.id, None)

    def publish(self, job: JobLike) -> None:
        """Put the job on the event bus. A dead bus must not hide the result."""
        try:
            with self._state.session_factory() as db:
                publish_event(
                    db, self._state.event_bus, "job.progress", {"job": job.id, **job.as_dict()}
                )
        except Exception:  # noqa: BLE001 — the job's own outcome matters more
            pass

    def start(self, job: JobLike, work: Callable[[JobLike], None]) -> JobLike:
        """Run `work` in a thread and turn whatever it raises into a status."""
        self.remember(job)
        return self._spawn(job, work)

    def start_once(self, job: JobLike, work: Callable[[JobLike], None]) -> JobLike:
        """`start`, unless that very job is already running.

        Two requests for one file must not move its bytes twice, and the lookup
        and the insert have to happen in one locked step: two threads that each
        look and see nothing would both go ahead.
        """
        with self._lock:
            existing = self._jobs.get(job.id)
            if existing is not None and existing.status == "running":
                return existing
            self._jobs[job.id] = job
            self._evict()
        return self._spawn(job, work)

    def _spawn(self, job: JobLike, work: Callable[[JobLike], None]) -> JobLike:
        def runner() -> None:
            self.publish(job)
            try:
                work(job)
            except Cancelled:
                job.status = "cancelled"
                if not job.error:  # the worker may have explained itself already
                    job.error = "stopped"
            except ApiError as exc:
                job.status = "failed"
                job.error = exc.message
                # The code travels with the sentence: "hf_gated" is a link to a
                # token field, "download_failed" is a retry, and the page cannot
                # tell them apart from prose alone.
                job.error_code = exc.code
            except Exception as exc:  # a thread that dies quietly is worse than one that fails loudly
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.finished_at = time.time()
                self.publish(job)

        threading.Thread(target=runner, args=(), daemon=True, name=f"job-{job.kind}").start()
        return job
