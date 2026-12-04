"""Installing ComfyUI for someone who has never installed ComfyUI.

BUILD_PLAN §2c sets the bar: one command, then a GUI, then a picture. The step
that "installs ComfyUI for me" is the only part of that which touches a machine
outside Kai's own process, so the choices here are the ones that keep a person's
computer predictable afterwards.

**The release is pinned.** An install that tracks `master` would give the same
button a different product every week, and a repair would fetch a tree that is
not the one that half-installed. The pin is a constant in this module, the tree
it unpacks is named after it, and the state file records it — so an upgrade is a
deliberate edit here, not a Tuesday surprise.

**It gets its own venv.** ComfyUI pins torch, and torch pins the CUDA build of
the day. Nothing Kai runs should ever gain or lose a tensor library because
someone pressed a button, and the reverse is equally true: ComfyUI's pins must
not be argued with by whatever else lives in this Python.

**`--lowvram` and a reserve are the defaults, not an option.** §2a makes
coexistence the normal state — the story model, the embedder and ComfyUI share
one card — and the card does not negotiate politely when the image model grabs
it all. The reserve is the difference between a render that is slow and a
conversation that dies.

**Every step is resumable, and each one says where it stopped.** A 2.5 GB install
over a home connection dies halfway far more often than it finishes. The step
marker is written before the step runs, so a relaunch knows whether it is
fetching bytes, building a venv or launching a server, and a repair picks up
there instead of starting over or claiming to be finished.

The network and the subprocess live behind one `Runner` object. Not for
elegance: the decisions in this module — which command, in which order, what
counts as already done, what a failure sounds like — are the parts that can be
tested against a fake that answers instantly, and nobody should have to download
PyTorch to find out whether a half-finished venv is repaired correctly.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from app.core.errors import ApiError, conflict
from app.core.jobs import Cancelled, JobRegistry
from app.runtime.comfyui import ComfyEngine, ComfyError

#: The one ComfyUI release Kai installs. Bumping it is a deliberate act: the
#: archive URL, the unpacked folder name and the repair path all follow it.
PINNED_VERSION = "0.47.0"
#: GitHub tags carry a leading "v" that the folder inside the archive does not.
ARCHIVE_URL = "https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/v{version}.zip"

#: Blackwell (sm_120) needs a recent CUDA wheel; the default PyPI torch is the
#: oldest common denominator and will not see the card at all.
CUDA_WHEEL_INDEX = "https://download.pytorch.org/whl/cu128"

#: What a zero-knowledge setup puts in `models/checkpoints` so the very first
#: "draw this scene" has something to draw with. fp16, because the reference
#: host has 12 GB shared with the story model.
DEFAULT_CHECKPOINT = {
    "repo": "Comfy-Org/stable-diffusion-1.5",
    "file": "v1-5-pruned-emaonly-fp16.safetensors",
    "label": "Stable Diffusion 1.5 (fp16)",
    "approx_mb": 2100,
    "root": "comfyui",
    "path": "models/checkpoints",
}

DEFAULT_PORT = 8188
LOWVRAM_FLAGS = ["--lowvram", "--reserve-vram", "1.5"]
#: ComfyUI imports slowly on a cold card; the wizard waits this long for an
#: answer before it says the server did not come up.
STARTUP_WAIT = 240.0
LOG_TAIL = 15

STEPS: tuple[str, ...] = ("download", "unpack", "venv", "torch", "requirements", "start")
STEP_LABELS = {
    "download": "Downloading ComfyUI",
    "unpack": "Putting it in place",
    "venv": "Creating its own Python environment",
    "torch": "Installing PyTorch",
    "requirements": "Installing the rest",
    "start": "Starting it and registering with Kai",
}


class InstallError(ApiError):
    """An install step that could not be completed, in words a page can show."""


class Runner(Protocol):
    """The four things this module cannot do by itself, in one seam."""

    def download(
        self,
        url: str,
        dest: Path,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> None: ...

    def unpack(self, archive: Path, dest: Path) -> Path: ...

    def run(
        self,
        cmd: list[str],
        cwd: Path | None = None,
        on_line: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> str: ...

    def launch(self, cmd: list[str], cwd: Path, log_path: Path) -> int: ...


class SubprocessRunner:
    """The real `Runner`. Kept thin and dumb on purpose — the thinking is above."""

    def download(
        self,
        url: str,
        dest: Path,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                with client.stream("GET", url) as res:
                    if res.status_code >= 400:
                        raise InstallError(
                            "install_download_failed",
                            f"{url} answered {res.status_code}. Is there internet on this machine?",
                        )
                    total = int(res.headers.get("content-length") or 0) or None
                    done = 0
                    with open(part, "wb") as fh:
                        for chunk in res.iter_bytes(chunk_size=64 * 1024):
                            fh.write(chunk)
                            done += len(chunk)
                            if on_progress:
                                on_progress(done, total)
            os.replace(part, dest)
        except httpx.HTTPError as exc:
            raise InstallError(
                "install_download_failed",
                f"Could not fetch {url}: {exc}",
            ) from exc

    def unpack(self, archive: Path, dest: Path) -> Path:
        """Extract and hand back the single top-level folder inside.

        The membership check is not paranoia about GitHub: this same code path
        is what a "paste a URL" feature would use, and an archive that writes
        outside its own folder is the one bug in an installer that cannot be
        undone by pressing again.
        """
        dest.mkdir(parents=True, exist_ok=True)
        target = dest.resolve()
        try:
            with zipfile.ZipFile(archive) as zf:
                for member in zf.infolist():
                    where = (target / member.filename).resolve()
                    if target not in where.parents and where != target:
                        raise InstallError(
                            "archive_unsafe",
                            f"{archive.name} tries to write outside its folder ({member.filename}).",
                        )
                zf.extractall(target)
        except zipfile.BadZipFile as exc:
            raise InstallError(
                "archive_corrupt",
                f"{archive.name} is not a readable zip — delete it and install again.",
            ) from exc
        kids = [p for p in dest.iterdir() if p.is_dir()]
        if len(kids) != 1:
            raise InstallError(
                "archive_unexpected",
                f"Expected one folder inside {archive.name}, found {len(kids)}.",
            )
        return kids[0]

    def run(
        self,
        cmd: list[str],
        cwd: Path | None = None,
        on_line: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> str:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd) if cwd else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise InstallError("install_command_failed", f"Could not run {cmd[0]}: {exc}") from exc
        lines: list[str] = []
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            lines.append(line)
            if on_line:
                on_line(line)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise InstallError(
                "install_timed_out",
                f"{' '.join(cmd[:3])} ran past {int(timeout)}s and was stopped.",
            ) from None
        if code != 0:
            tail = " | ".join(lines[-4:]) or "no output"
            raise InstallError(
                "install_command_failed",
                f"{' '.join(cmd[:3])} exited {code}: {tail[:400]}",
            )
        return "\n".join(lines)

    def launch(self, cmd: list[str], cwd: Path, log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(log_path, "ab")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=logf,
                stderr=logf,
                start_new_session=True,
            )
        except OSError as exc:
            raise InstallError(
                "comfyui_start_failed", f"ComfyUI would not launch: {exc}"
            ) from exc
        finally:
            logf.close()
        return proc.pid


@dataclass
class ComfyInstallJob:
    """The install as a person watches it: which step, how far, what broke."""

    id: str = "comfyui"
    kind: str = "comfyui-install"
    version: str = PINNED_VERSION
    status: str = "running"  # running | complete | failed | cancelled
    step: str = STEPS[0]
    percent: float = 0.0
    error: str | None = None
    error_code: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    log: list[str] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def as_dict(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        return {
            "id": self.id,
            "kind": self.kind,
            "version": self.version,
            "status": self.status,
            "step": self.step,
            "step_label": STEP_LABELS.get(self.step, self.step),
            "percent": round(self.percent, 1),
            "error": self.error,
            "error_code": self.error_code,
            "started_at": self.started_at,
            "elapsed": round(end - self.started_at, 1),
            "log": list(self.log[-LOG_TAIL:]),
        }


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


class ComfyInstaller:
    """One managed ComfyUI, its recorded state, and the job that builds it."""

    def __init__(
        self,
        state: Any,
        roots: Any,
        engine: ComfyEngine,
        persist_path: Path,
        *,
        runner: Runner | None = None,
        version: str = PINNED_VERSION,
        port: int = DEFAULT_PORT,
        python_executable: str | None = None,
        startup_wait: float = STARTUP_WAIT,
    ) -> None:
        self._state = state
        self._roots = roots
        self._engine = engine
        self._path = persist_path
        self._runner = runner or SubprocessRunner()
        self.version = version
        self.port = port
        self._python = python_executable or sys.executable
        self._startup_wait = startup_wait
        self._registry = JobRegistry(state)
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    # -- what a page is shown ------------------------------------------------

    def home(self) -> Path:
        return Path(self._roots.root_path("comfyui"))

    def record(self) -> dict[str, Any]:
        with self._wlock:
            return self._read_unlocked()

    def _read_unlocked(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, **changes: Any) -> dict[str, Any]:
        """Rewrite the marker atomically, under the lock.

        The page polls this file while the install thread writes it. A half
        written marker reads as no marker at all, and "no marker" is the one
        answer that turns a resumable install into a restarted one — precisely
        when a person is watching a progress bar and the disk is busy.
        """
        with self._wlock:
            merged = {**self._read_unlocked(), **changes, "updated_at": time.time()}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(self._path.name + ".tmp")
            tmp.write_text(json.dumps(merged, indent=2) + "\n")
            os.replace(tmp, self._path)
        return merged

    def install_dir(self) -> Path:
        version = self.record().get("version") or self.version
        return self.home() / f"ComfyUI-{version}"

    def venv_python(self) -> Path:
        win = os.name == "nt"
        return self.install_dir() / ".venv" / ("Scripts/python.exe" if win else "bin/python")

    def plan(self) -> list[str]:
        """The commands this install would run, in order, as text.

        Shown next to the button. An installer that hides what it does teaches
        a person to be afraid of it, and the same list is what a repair is
        compared against when something goes wrong.
        """
        target = self.install_dir()
        venv = target / ".venv"
        pip = [str(venv / ("Scripts/pip" if os.name == "nt" else "bin/pip"))]
        return [
            f"download {ARCHIVE_URL.format(version=self.version)}",
            f"unpack into {target}",
            f"{self._python} -m venv {venv}",
            " ".join(
                pip + ["install", "torch", "torchvision", "torchaudio", "--index-url", CUDA_WHEEL_INDEX]
            ),
            " ".join(pip + ["install", "-r", "requirements.txt"]),
            f"{venv / 'bin/python'} main.py {' '.join(LOWVRAM_FLAGS)} "
            f"--listen 127.0.0.1 --port {self.port}",
        ]

    def status(self) -> dict[str, Any]:
        rec = self.record()
        running = self._job()
        url = f"http://127.0.0.1:{self.port}"
        engine: dict[str, Any] = {"connected": False, "error": None}
        try:
            engine = self._engine.client().status()
        except ComfyError as exc:
            engine = {"connected": False, "error": exc.message}
        except Exception as exc:  # an engine that cannot even be described
            engine = {"connected": False, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "managed": bool(rec),
            "version": rec.get("version"),
            "dir": str(self.install_dir()),
            "outcome": rec.get("outcome"),  # running | complete | failed | skipped | None
            "step": rec.get("step"),
            "step_label": STEP_LABELS.get(str(rec.get("step")), rec.get("step")),
            "error": rec.get("error"),
            "skipped": rec.get("outcome") == "skipped",
            "connected": bool(engine.get("connected")),
            "engine": engine,
            "url": self._engine.base_url,
            "managed_url": url,
            "process_running": pid_alive(rec.get("pid")),
            "job": running.as_dict() if running is not None else None,
            "plan": self.plan(),
            "default_checkpoint": DEFAULT_CHECKPOINT,
            "repairable": self._repairable(rec),
        }

    def _repairable(self, rec: dict[str, Any]) -> bool:
        """Half-done, or finished and not running: both are Kai's problem to fix."""
        outcome = rec.get("outcome")
        if outcome in ("running", "failed"):
            return True
        return outcome == "complete" and not pid_alive(rec.get("pid"))

    # -- driving -------------------------------------------------------------

    def install(self, *, accel: str = "cuda") -> dict[str, Any]:
        """Start (or resume) the managed install. Always the same job id."""
        rec = self.record()
        if rec.get("outcome") == "running" and self._job() is not None:
            return self._job().as_dict()  # type: ignore[union-attr]
        resume = self._resume_from(rec)
        job = ComfyInstallJob(version=self.version)
        job.step = resume
        self._write(
            version=self.version,
            outcome="running",
            step=resume,
            error=None,
            skipped_at=None,
            accel=accel,
            port=self.port,
        )

        def work(running: ComfyInstallJob) -> None:
            self._run(running, resume, accel)

        return self._registry.start_once(job, work).as_dict()

    def _resume_from(self, rec: dict[str, Any]) -> str:
        if rec.get("outcome") != "running":
            return STEPS[0]
        step = rec.get("step")
        return step if step in STEPS else STEPS[0]

    def skip(self) -> dict[str, Any]:
        """"Text only for now" is a real answer, and it is not a dead end."""
        self._write(outcome="skipped", step=None, error=None, skipped_at=time.time())
        return self.status()

    def mark_connected(self) -> dict[str, Any]:
        """Record that this Kai draws with an engine somebody else installed.

        Wizard step 5 is then answered, and "install it for me" stays on the
        page: a connected engine and a managed engine are two answers to the
        same question, and changing one's mind is not a repair.
        """
        self._write(outcome="connected", step=None, error=None, connected_at=time.time())
        return self.status()

    def cancel(self) -> dict[str, Any]:
        return self._registry.cancel("comfyui").as_dict()

    def start(self) -> dict[str, Any]:
        """Launch an installed ComfyUI with the flags it was installed with."""
        target = self.install_dir()
        if not (target / "main.py").exists():
            raise conflict(
                "comfyui_not_installed",
                "There is no managed ComfyUI here yet — install it first.",
            )
        pid = self._runner.launch(
            [str(self.venv_python()), "main.py", *LOWVRAM_FLAGS,
             "--listen", "127.0.0.1", "--port", str(self.port)],
            cwd=target,
            log_path=Path(self._roots.root_path("data")) / "logs" / "comfyui.log",
        )
        self._write(pid=pid)
        self._engine.set_url(f"http://127.0.0.1:{self.port}")
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Signal the process group this installer started, and only that one.

        The pid in the marker is a number we wrote days ago. Pids get reused —
        a reboot hands them out again — so before sending a signal to a *group*
        we check the command line behind it still names this ComfyUI. Refusing
        and saying so costs one click; SIGTERM to whatever wears the number now
        takes down something that was never ours to stop.
        """
        rec = self.record()
        pid = rec.get("pid")
        if pid_alive(pid):
            if os.path.isdir("/proc") and str(self.install_dir()) not in self._cmdline(pid):
                return {
                    **self.status(),
                    "stopped": False,
                    "note": (
                        f"pid {pid} is not this ComfyUI any more — nothing was signalled. "
                        "Stop it yourself if a ComfyUI is running, then start it from here."
                    ),
                }
            try:
                os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
            except OSError:
                pass
        self._write(pid=None)
        return {**self.status(), "stopped": True}

    @staticmethod
    def _cmdline(pid: int) -> str:
        try:
            return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        except (OSError, ValueError):
            return ""

    def repair(self) -> dict[str, Any]:
        """Called on relaunch. Fixes what has an obvious right answer.

        A finished install whose server is not running gets started; a
        half-finished one gets resumed from its marker. A *failed* one does not
        get retried behind a person's back — a disk that was full at 3 a.m. is
        still full, and the reason is on the page.
        """
        rec = self.record()
        outcome = rec.get("outcome")
        if outcome == "complete" and not pid_alive(rec.get("pid")):
            if self._job() is None:
                return {**self.start(), "repaired": "started"}
        if outcome in ("running",) and self._job() is None:
            # Nothing is running it, so the marker is a crash, not progress.
            return {**self.install(accel=str(rec.get("accel") or "cuda")), "repaired": "resumed"}
        return {**self.status(), "repaired": None}

    # -- the steps -----------------------------------------------------------

    def _run(self, job: ComfyInstallJob, resume: str, accel: str) -> None:
        for step in STEPS[STEPS.index(resume):]:
            if job.cancel.is_set():
                job.error = "stopped"
                raise Cancelled
            job.step = step
            job.percent = 0.0
            self._advance(job)
            getattr(self, f"_step_{step}")(job, accel)
        self._write(outcome="complete", step=None, error=None, pid=self._pid_or_none())
        job.percent = 100.0

    def _advance(self, job: ComfyInstallJob) -> None:
        """Say where we are before doing it, so a crash leaves a truthful marker."""
        self._write(step=job.step)
        self._registry.publish(job)

    def _log(self, job: ComfyInstallJob, line: str) -> None:
        job.log.append(line.strip()[:300])
        del job.log[:-LOG_TAIL]

    def _job(self) -> ComfyInstallJob | None:
        running = self._registry.running("comfyui-install")
        return running[0] if running else None

    def _pid_or_none(self) -> int | None:
        return self.record().get("pid")

    def _staging(self) -> Path:
        return self.home() / "_install"

    def _step_download(self, job: ComfyInstallJob, accel: str) -> None:
        archive = self._staging() / f"ComfyUI-{job.version}.zip"
        if archive.exists() and archive.stat().st_size > 1_000_000:
            self._log(job, f"keeping the archive already at {archive}")
            return  # a half file is smaller than this and gets fetched again
        url = ARCHIVE_URL.format(version=job.version)
        self._log(job, f"fetching {url}")

        def progress(done: int, total: int | None) -> None:
            job.percent = round(done * 100 / total, 1) if total else 0.0

        self._runner.download(url, archive, on_progress=progress)

    def _step_unpack(self, job: ComfyInstallJob, accel: str) -> None:
        target = self.install_dir()
        if (target / "main.py").exists():
            self._log(job, f"{target} is already here")
            return
        archive = self._staging() / f"ComfyUI-{job.version}.zip"
        if not archive.exists():
            # The archive and the tree are separate facts. Someone cleaning a
            # full disk deletes one and not the other, and the honest answer is
            # to fetch the bytes again — not to declare nothing installed.
            self._log(job, "the archive is gone — fetching it again")
            self._step_download(job, accel)
        if target.exists():
            # A folder with no main.py is a move that was interrupted. Left in
            # place, the next move would drop the tree *inside* it and the
            # install would never find main.py again.
            self._log(job, f"{target} is half here — unpacking again over it")
            shutil.rmtree(target)
        staging = self._staging() / "unpacked"
        if staging.exists():
            shutil.rmtree(staging)
        top = self._runner.unpack(archive, staging)
        shutil.move(str(top), str(target))
        self._log(job, f"unpacked into {target}")

    def _step_venv(self, job: ComfyInstallJob, accel: str) -> None:
        python = self.venv_python()
        if python.exists():
            self._log(job, "the environment is already here")
            return
        self._runner.run(
            [self._python, "-m", "venv", str(self.install_dir() / ".venv")],
            on_line=lambda line: self._log(job, line),
            timeout=600,
        )

    def _has_module(self, module: str) -> bool:
        """Ask the venv itself. A marker file can lie; an import cannot."""
        try:
            self._runner.run(
                [str(self.venv_python()), "-c", f"import {module}"],
                timeout=180,
            )
        except InstallError:
            return False
        return True

    def _step_torch(self, job: ComfyInstallJob, accel: str) -> None:
        if self._has_module("torch"):
            self._log(job, "torch is already installed in this environment")
            return
        pip = self._pip()
        cmd = [*pip, "install", "torch", "torchvision", "torchaudio"]
        if accel == "cuda":
            cmd += ["--index-url", CUDA_WHEEL_INDEX]
            self._log(job, "installing the CUDA build of torch")
        else:
            self._log(job, "no CUDA card reported — installing the CPU build")
        self._runner.run(cmd, on_line=lambda line: self._log(job, line), timeout=5400)

    def _step_requirements(self, job: ComfyInstallJob, accel: str) -> None:
        req = self.install_dir() / "requirements.txt"
        if not req.exists():
            raise InstallError(
                "install_tree_incomplete",
                f"{req} is missing — the unpack did not finish. Install again.",
            )
        if self._has_module("transformers"):
            self._log(job, "requirements are already installed")
            return
        self._runner.run(
            [*self._pip(), "install", "-r", str(req)],
            cwd=self.install_dir(),
            on_line=lambda line: self._log(job, line),
            timeout=5400,
        )

    def _step_start(self, job: ComfyInstallJob, accel: str) -> None:
        # start() registers the address as it launches; registering twice would
        # only mean two chances to disagree about where the engine is.
        if pid_alive(self.record().get("pid")):
            self._engine.set_url(f"http://127.0.0.1:{self.port}")
        else:
            self.start()
        deadline = time.time() + self._startup_wait
        waited = False
        while time.time() < deadline:
            if job.cancel.is_set():
                raise Cancelled
            try:
                if self._engine.client().status().get("connected"):
                    self._log(job, "ComfyUI answered")
                    return
            except ComfyError:
                pass
            if not waited:
                self._log(job, "waiting for ComfyUI to answer")
                waited = True
            time.sleep(2.0)
        raise InstallError(
            "comfyui_start_failed",
            f"ComfyUI did not answer on port {self.port} within "
            f"{int(self._startup_wait)}s. Its log is in "
            f"{Path(self._roots.root_path('data')) / 'logs' / 'comfyui.log'}.",
        )

    def _pip(self) -> list[str]:
        win = os.name == "nt"
        pip = self.install_dir() / ".venv" / ("Scripts/pip.exe" if win else "bin/pip")
        if pip.exists():
            return [str(pip)]
        return [str(self.venv_python()), "-m", "pip"]
