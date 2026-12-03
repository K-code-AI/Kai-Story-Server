"""Move a storage root to another disk, and only point at it once it is proven.

The database never stores an absolute path (see `app/storage/roots.py`): records
say `models:some/model.gguf`, and the root is whatever the config file says today.
That is what makes a move possible at all — the catalogue needs no rewrite. What
it does *not* make safe is the order of operations. A move that switches the
pointer while bytes are still in flight leaves a library where part of it used to
be, and the only way out is luck. So the order here is fixed and never relaxed for
speed: copy everything, hash both ends of every file, and only then write the one
line of config.

The old copy is left where it is until the admin explicitly asks for it to go.
Disk is the one thing this wizard cannot manufacture, and "the files were deleted
when the copy failed" is the sentence this whole module exists to prevent.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import select

from app.core.errors import ApiError
from app.core.jobs import Cancelled, JobRegistry
from app.db.models import ModelFile
from app.library.catalogue import checksum_of
from app.runtime.downloads import disk_free_bytes

CHUNK = 1024 * 1024
PART_SUFFIX = ".part"
BUSY_STATES = ("starting", "ready")


@dataclass
class MoveJob:
    id: str
    root: str
    source: str
    target: str
    kind: str = "move"
    phase: str = "copy"  # copy | switch | done
    total_bytes: int | None = None
    done_bytes: int = 0
    bytes_copied: int = 0  # read off the old disk; less than done_bytes after a resume
    files_total: int = 0
    files_done: int = 0
    status: str = "running"  # running | complete | failed | cancelled | cleaned
    error: str | None = None
    error_code: str | None = None
    freed_bytes: int | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def old_path(self) -> Path:
        return Path(self.source)

    @property
    def new_path(self) -> Path:
        return Path(self.target)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": f"{self.root} → {self.target}",
            "root": self.root,
            "source": self.source,
            "target": self.target,
            "phase": self.phase,
            "done_bytes": self.done_bytes,
            "bytes_copied": self.bytes_copied,
            "total_bytes": self.total_bytes,
            "pct": round(self.done_bytes * 100 / self.total_bytes, 1) if self.total_bytes else None,
            "files_done": self.files_done,
            "files_total": self.files_total,
            "status": self.status,
            "error": self.error,
            "error_code": self.error_code,
            "freed_bytes": self.freed_bytes,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class MoveJobs:
    """Relocate a root somewhere else, verified, then flip the pointer."""

    def __init__(self, state: Any) -> None:
        self._state = state
        self._registry = JobRegistry(state)

    # -- reading ------------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        return self._registry.list(kind="move")

    def get(self, job_id: str) -> MoveJob | None:
        return self._registry.get(job_id)  # type: ignore[return-value]

    def cancel(self, job_id: str) -> MoveJob:
        return self._registry.cancel(job_id)  # type: ignore[return-value]

    # -- planning -----------------------------------------------------------

    def plan(self, db, root: str, target: str) -> dict[str, Any]:
        """What a move would cost, and every reason not to do it yet.

        Read-only: it walks the tree and does the arithmetic but creates
        nothing, so the wizard can show all of this before anyone commits.
        """
        roots = self._state.storage_roots
        source = roots.root_path(root)
        dest = Path(target).expanduser()
        empty = {
            "root": root,
            "source": str(source),
            "target": str(dest),
            "files": 0,
            "bytes": 0,
            "bytes_to_copy": 0,
            "free_bytes": 0,
            "untracked_files": 0,
            "reasons": [],
            "ok": False,
        }

        if not dest.is_absolute():
            return {**empty, "reasons": [_reason("not_absolute", f"The new location must be an absolute path: {dest}")]}

        reasons: list[dict[str, str]] = []
        if _same_dir(source, dest):
            reasons.append(_reason("same_path", f"{root} is already at {source}"))
        elif _is_within(dest, source):
            reasons.append(
                _reason(
                    "target_inside_root",
                    f"{dest} is inside the current {root} location, so the copy would have to copy itself",
                )
            )
        elif _is_within(source, dest):
            reasons.append(
                _reason(
                    "root_inside_target",
                    f"{source} is inside {dest}, so the new copy would end up inside itself",
                )
            )

        files = _walk(source)
        links = [f for f in files if f.is_symlink()]
        if links:
            reasons.append(
                _reason(
                    "symlinks_present",
                    f"{root} contains links to elsewhere: "
                    + ", ".join(str(p.relative_to(source)) for p in links[:5])
                    + ". A move would leave those files behind, so remove the links first.",
                )
            )

        regular = [f for f in files if not f.is_symlink()]
        total = sum(f.stat().st_size for f in regular)
        listed = set(db.scalars(select(ModelFile.ref).where(ModelFile.root == root)).all())
        untracked = sum(
            1 for f in regular if f"{root}:{f.relative_to(source).as_posix()}" not in listed
        )

        planned = {f.relative_to(source) for f in regular}
        stray = [
            p
            for p in _walk(dest)
            if not p.is_symlink() and p.relative_to(dest) not in planned
        ]
        if stray:
            reasons.append(
                _reason(
                    "unexpected_files",
                    f"{dest} already holds files that are not part of {root}: "
                    + ", ".join(p.name for p in stray[:5])
                    + ". Pick an empty folder, or clear these up first.",
                )
            )

        probe = dest if dest.exists() else _existing_parent(dest)
        free_at_target = disk_free_bytes(probe)
        to_copy = sum(f.stat().st_size for f in regular if not _already_there(f, source, dest))
        if free_at_target < to_copy:
            reasons.append(
                _reason(
                    "insufficient_disk",
                    f"{dest} has {free_at_target / 1024**3:.1f} GB free and this move needs "
                    f"{to_copy / 1024**3:.1f} GB",
                )
            )

        busy = self._busy(root)
        if busy:
            reasons.append(
                _reason(
                    "model_in_use",
                    "Still reading from this location: " + ", ".join(busy) + ". Stop them first.",
                )
            )

        return {
            "root": root,
            "source": str(source),
            "target": str(dest),
            "files": len(regular),
            "bytes": total,
            "bytes_to_copy": to_copy,
            "free_bytes": free_at_target,
            "untracked_files": untracked,
            "reasons": reasons,
            "ok": not reasons,
        }

    def _busy(self, root: str) -> list[str]:
        """Names of llama.cpp instances that could be holding files from `root`."""
        manager = getattr(self._state, "llamacpp", None)
        if manager is None:
            return []
        prefix = f"{root}:"
        return [
            inst.name
            for inst in manager.instances.values()
            if inst.state in BUSY_STATES and inst.model_ref.startswith(prefix)
        ]

    # -- driving ------------------------------------------------------------

    def start(self, db, root: str, target: str) -> MoveJob:
        """Preflight on the request, then copy in the background."""
        report = self.plan(db, root, target)
        if not report["ok"]:
            first = report["reasons"][0]
            raise ApiError(first["code"], first["message"], 409)

        job_id = f"move:{root}:{report['target']}"
        existing = self._registry.get(job_id)
        if existing is not None and existing.status == "running":
            return existing  # a second click on the same move is the same move

        for other in self._registry.running("move"):
            if other.root == root:
                raise ApiError(
                    "move_running",
                    f"A move of {root} is already running towards {other.target}",
                    409,
                )

        # Creates the directory and proves something can actually be written
        # there; better to hear that now than after an hour of copying.
        self._state.storage_roots.validate_root_path(root, Path(report["target"]))

        job = MoveJob(
            id=job_id,
            root=root,
            source=report["source"],
            target=report["target"],
            total_bytes=report["bytes"],
            files_total=report["files"],
        )
        return self._registry.start_once(job, self._copy)  # type: ignore[return-value]

    # -- worker -------------------------------------------------------------

    def _copy(self, job: MoveJob) -> None:
        source, dest = job.old_path, job.new_path
        last_publish = [0.0]

        def tick(n: int) -> None:
            if job.cancel.is_set():
                job.error = f"stopped; the copy at {job.target} is incomplete and nothing was switched"
                raise Cancelled()
            job.done_bytes += n
            if time.time() - last_publish[0] >= 1.0:
                last_publish[0] = time.time()
                self._registry.publish(job)

        for directory in _walk_dirs(source):
            (dest / directory.relative_to(source)).mkdir(parents=True, exist_ok=True)

        # Two catalogue entries can be hardlinks to one copy of the bytes.
        # Copying each on its own would quietly double the size of the library
        # on the new disk, so the link travels with it.
        inodes: dict[tuple[int, int], Path] = {}
        for src in _walk(source):
            if src.is_symlink():
                continue  # the plan refused these; a new one mid-move is left behind, not followed
            rel = src.relative_to(source)
            here = dest / rel
            here.parent.mkdir(parents=True, exist_ok=True)
            key = (src.stat().st_dev, src.stat().st_ino)
            if key in inodes:
                if here.exists():
                    here.unlink()
                os.link(inodes[key], here)
                tick(src.stat().st_size)
            elif _already_there(src, source, dest):
                tick(src.stat().st_size)
            else:
                job.bytes_copied += _copy_file(src, here, tick)
            inodes[key] = here
            job.files_done += 1

        job.phase = "switch"
        self._switch(job)

    def _switch(self, job: MoveJob) -> None:
        busy = self._busy(job.root)
        if busy:
            # The copy is done and proven, and starting the switch is still a
            # bad idea: a running process is reading the old files. Leave
            # everything exactly where it is and say so plainly.
            raise ApiError(
                "model_in_use",
                f"Stopped just before the switch: {', '.join(busy)} is still reading from "
                f"{job.source}. The copy at {job.target} is complete; stop them and start again.",
                409,
            )
        roots = self._state.storage_roots
        if str(roots.root_path(job.root)) != job.source:
            raise ApiError(
                "already_moved",
                f"{job.root} no longer points at {job.source}, so another move overtook this one",
                409,
            )
        roots.roots[job.root].path = job.new_path
        roots.roots[job.root].chosen = True
        roots.save()
        job.phase = "done"
        job.status = "complete"

    # -- cleanup ------------------------------------------------------------

    def cleanup(self, job_id: str) -> dict[str, Any]:
        """Delete the old copy, once the new location is the one in use."""
        job = self.get(job_id)
        if job is None:
            raise ApiError("not_found", f"No move job '{job_id}'", 404)
        if job.status == "cleaned":
            return job.as_dict()
        if job.status != "complete":
            raise ApiError(
                "not_switched",
                "The old copy goes only after the move finished and the new location is in use",
                409,
            )
        busy = self._busy(job.root)
        if busy:
            # A server started before the switch still has the old path open;
            # deleting it out from under a running process is how a model turns
            # into a wall of errors mid-sentence.
            raise ApiError(
                "model_in_use",
                f"{', '.join(busy)} is still running and may be reading {job.source}. "
                "Stop it, start it again from the new location, then clean up.",
                409,
            )
        roots = self._state.storage_roots
        current = roots.root_path(job.root)
        old = job.old_path
        if not old.exists():
            job.status = "cleaned"
            job.freed_bytes = 0
            return job.as_dict()
        if _same_dir(current, old) or _is_within(current, old):
            # Deleting here would eat the copy we just moved to.
            raise ApiError(
                "refused_path",
                f"Refusing to delete {old}: {job.root} now lives at {current}",
                409,
            )
        freed = sum(f.stat().st_size for f in _walk(old) if not f.is_symlink())
        shutil.rmtree(old)
        job.status = "cleaned"
        job.freed_bytes = freed
        self._registry.publish(job)
        return job.as_dict()


# -- helpers ----------------------------------------------------------------


def _reason(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _walk(base: Path) -> list[Path]:
    """Every file under `base`, links included, in a stable order.

    Leftover `.part` files are skipped: they belong to an interrupted copy and
    would otherwise be counted as content to move. Symlinks are kept in the list
    precisely so the plan can refuse them — a link out of the root is the one
    thing a move must not silently drag along.
    """
    if not base.exists():
        return []
    return sorted(
        p
        for p in base.rglob("*")
        if (p.is_file() or p.is_symlink()) and not p.name.endswith(PART_SUFFIX)
    )


def _walk_dirs(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*") if p.is_dir())


def _existing_parent(path: Path) -> Path:
    for parent in path.parents:
        if parent.exists():
            return parent
    return path


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a) == str(b)


def _is_within(inner: Path, outer: Path) -> bool:
    """True when `inner` lives inside `outer`; neither has to exist."""
    try:
        Path(inner).resolve().relative_to(Path(outer).resolve())
        return True
    except (ValueError, OSError):
        return False


def _already_there(src: Path, source: Path, dest: Path) -> bool:
    """A file already copied before a crash: same place, same size, same hash."""
    here = dest / src.relative_to(source)
    if not here.is_file() or here.stat().st_size != src.stat().st_size:
        return False
    return checksum_of(here) == checksum_of(src)


def _copy_file(src: Path, here: Path, tick: Callable[[int], None]) -> int:
    """Copy `src` to `here` and prove it by reading the copy back.

    The proof is a second read from the new disk, hashed and compared with the
    source: reading the source once says we understood it, reading the copy says
    the new place kept it. Neither on its own is a promise, and a model that
    silently arrived wrong is worse than one that never arrived.

    Returns how many bytes were actually read from the old disk, which is less
    than the file's size when a finished-looking `.part` was already waiting.
    """
    part = here.parent / (here.name + PART_SUFFIX)
    resume = part.stat().st_size if part.exists() else 0
    if resume > src.stat().st_size:
        part.unlink()
        resume = 0

    wrote = 0
    with src.open("rb") as fin, part.open("ab" if resume else "wb") as fout:
        if resume:
            tick(resume)  # already on the new disk, so it counts as progress
            fin.seek(resume)
        while True:
            tick(0)  # raises Cancelled when the admin pressed stop
            chunk = fin.read(CHUNK)
            if not chunk:
                break
            fout.write(chunk)
            wrote += len(chunk)
            tick(len(chunk))

    if checksum_of(part) != checksum_of(src):
        part.unlink(missing_ok=True)
        raise ApiError(
            "copy_mismatch",
            f"{src.name} did not survive the copy to {here}: the two copies hash differently",
            502,
        )
    os.replace(part, here)
    return wrote


def job_cancelled(tick: Callable[[int], None]) -> bool:
    """Ask the tick whether to stop; it raises rather than returning when so."""
    tick(0)
    return False
