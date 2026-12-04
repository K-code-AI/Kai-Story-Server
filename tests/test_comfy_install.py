"""Wizard step 5: installing ComfyUI for someone who has never done it.

The install moves gigabytes and starts a server, so everything here runs
against a `FakeRunner` that answers instantly and a `FakeEngine` that answers
when it is told to. What is under test is the installer's *decisions*: the order
of the steps, what counts as already done, what a half-finished install means on
relaunch, and which words a failure turns into. Nobody should have to download
PyTorch to find out whether the resume path works.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import zipfile
from pathlib import Path

import pytest

from app.runtime.comfyinstall import (
    CUDA_WHEEL_INDEX,
    DEFAULT_CHECKPOINT,
    PINNED_VERSION,
    STEPS,
    ComfyInstaller,
    InstallError,
    SubprocessRunner,
)

DEAD_PID = 999_999


@pytest.fixture()
def player_client(bootstrapped_client):
    """Somebody on the same server who did not install it."""
    from fastapi.testclient import TestClient

    admin = bootstrapped_client
    res = admin.post(
        "/api/v1/users",
        headers={"Authorization": f"Bearer {admin.admin_token}"},
        json={"username": "viewer", "password": "passw0rld2", "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "viewer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        yield player



class FakeEngine:
    """The bit of ComfyEngine the installer touches: an address and an answer."""

    def __init__(self, answers=False):
        self.base_url = "http://127.0.0.1:8188"
        self.answers = answers
        self.set_to = []

    def set_url(self, url):
        self.base_url = url
        self.set_to.append(url)
        return url

    def shutdown(self):
        pass

    def client(self):
        answers = self.answers

        class _Client:
            def status(self_inner):
                return {"connected": answers, "version": "0.47.0" if answers else None}

        return _Client()


class FakeRunner:
    """Downloads, unpacks, runs and launches — instantly, and on recorded terms."""

    def __init__(self, *, fail_on=None, have=(), on_launch=None):
        self.commands: list[list[str]] = []
        self.downloads: list[str] = []
        self.launches: list[list[str]] = []
        self.fail_on = fail_on
        self.have = set(have)  # modules the venv can already import
        self.on_launch = on_launch

    def download(self, url, dest, on_progress=None):
        self.downloads.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        top = f"ComfyUI-{PINNED_VERSION}"
        with zipfile.ZipFile(dest, "w") as archive:
            archive.writestr(f"{top}/main.py", "# ComfyUI\n")
            archive.writestr(f"{top}/requirements.txt", "torch\ntransformers\n")
        if on_progress:
            on_progress(2_000_000, 2_000_000)

    def unpack(self, archive, dest):
        return SubprocessRunner().unpack(archive, dest)  # the real membership check

    def run(self, cmd, cwd=None, on_line=None, timeout=None):
        joined = " ".join(cmd)
        self.commands.append(list(cmd))
        if self.fail_on and self.fail_on in joined:
            raise InstallError("install_command_failed", f"{joined} exited 1: no room on device")
        if "-m venv" in joined:
            python = Path(cmd[-1]) / "bin/python"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("#!/bin/sh\n")
        if "-c" in cmd:
            module = cmd[-1].split()[-1]
            if module not in self.have:
                raise InstallError("install_command_failed", f"ModuleNotFoundError: {module}")
            return ""
        if "install torch" in joined:
            self.have.add("torch")
        if "install -r" in joined:
            self.have.add("transformers")
        return ""

    def launch(self, cmd, cwd, log_path):
        self.launches.append(list(cmd))
        if self.on_launch:
            self.on_launch()
        return 4242


class FakeRoots:
    def __init__(self, base: Path):
        self.paths = {
            "data": base / "data",
            "models": base / "models",
            "comfyui": base / "comfyui",
        }
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)

    def root_path(self, root):
        return self.paths[root]


def make(tmp_path, runner=None, engine=None, **kw):
    roots = FakeRoots(tmp_path)
    engine = engine or FakeEngine(answers=True)
    runner = runner or FakeRunner()
    installer = ComfyInstaller(
        state=object(),
        roots=roots,
        engine=engine,  # type: ignore[arg-type]
        persist_path=tmp_path / "comfyui-install.json",
        runner=runner,  # type: ignore[arg-type]
        startup_wait=0.1,
        **kw,
    )
    return installer, runner, engine, roots


def installed_tree(installer) -> Path:
    """A ComfyUI that is already built, for tests about launching it."""
    target = installer.install_dir()
    (target / ".venv" / "bin").mkdir(parents=True)
    (target / "main.py").write_text("# ComfyUI\n")
    (target / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")
    return target


def outcome(installer):
    return json.loads((installer._path).read_text())  # noqa: SLF001 — the marker is the contract


def settle(installer, expect=("complete", "failed"), limit=5.0):
    """Wait for the install thread to reach one of these outcomes.

    The work happens on a thread, as it does in production, so the test waits
    for it instead of calling the steps by hand.
    """
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        record = outcome(installer)
        if record.get("outcome") in expect:
            return record
        time.sleep(0.02)
    return outcome(installer)


def settle_job(installer, limit=5.0):
    """Same, for a test that wants the job's own words about a failure."""
    job = installer._registry.get("comfyui")  # noqa: SLF001
    assert job is not None
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline and job.status == "running":
        time.sleep(0.02)
    return job


# -- the walk ---------------------------------------------------------------


def test_a_fresh_install_walks_the_steps_in_order(tmp_path):
    installer, runner, engine, roots = make(tmp_path)
    installer.install(accel="cuda")
    settle(installer)

    record = outcome(installer)
    assert record["outcome"] == "complete", record
    assert record["version"] == PINNED_VERSION
    target = roots.root_path("comfyui") / f"ComfyUI-{PINNED_VERSION}"
    assert (target / "main.py").exists()
    assert (target / ".venv" / "bin" / "python").exists()
    assert runner.downloads == [
        f"https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/v{PINNED_VERSION}.zip"
    ]
    # its own environment, not Kai's
    assert any("-m venv" in " ".join(c) for c in runner.commands)
    assert any(str(target / ".venv") in " ".join(c) for c in runner.commands)
    # and the engine is pointed at what was just installed
    assert engine.set_to == [f"http://127.0.0.1:{installer.port}"]


def test_the_launch_line_leaves_the_card_usable_for_the_story(tmp_path):
    """§2a: coexistence is the normal state, so low-VRAM and a reserve are defaults."""
    installer, runner, _, _ = make(tmp_path, port=8191)
    installed_tree(installer)
    installer.start()
    cmd = runner.launches[-1]
    assert "--lowvram" in cmd
    assert "--reserve-vram" in cmd
    assert cmd[cmd.index("--reserve-vram") + 1] == "1.5"
    assert cmd[cmd.index("--listen") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8191"


def test_a_machine_without_a_gpu_is_not_sent_to_the_cuda_index(tmp_path):
    installer, runner, _, _ = make(tmp_path)
    installer.install(accel="cpu")
    settle(installer)
    torch_cmd = next(c for c in runner.commands if "install torch" in " ".join(c))
    assert CUDA_WHEEL_INDEX not in torch_cmd
    assert outcome(installer)["outcome"] == "complete"


def test_the_cuda_build_is_asked_for_when_a_card_answers(tmp_path):
    installer, runner, _, _ = make(tmp_path)
    installer.install(accel="cuda")
    settle(installer)
    torch_cmd = next(c for c in runner.commands if "install torch" in " ".join(c))
    assert CUDA_WHEEL_INDEX in torch_cmd


def test_requirements_are_not_installed_twice(tmp_path):
    """The venv itself says what is in it; a marker file could lie."""
    installer, runner, _, _ = make(tmp_path, runner=FakeRunner(have={"torch", "transformers"}))
    installer.install(accel="cuda")
    settle(installer)
    assert not any("install torch" in " ".join(c) for c in runner.commands)
    assert not any("install -r" in " ".join(c) for c in runner.commands)
    assert outcome(installer)["outcome"] == "complete"


# -- the half-finished install ----------------------------------------------


def test_a_half_finished_install_picks_up_where_it_stopped(tmp_path):
    installer, runner, _, roots = make(tmp_path)
    target = roots.root_path("comfyui") / f"ComfyUI-{PINNED_VERSION}"
    target.mkdir(parents=True)
    (target / "main.py").write_text("# already unpacked\n")
    (target / "requirements.txt").write_text("torch\ntransformers\n")
    installer._write(version=PINNED_VERSION, outcome="running", step="venv")  # noqa: SLF001

    installer.install(accel="cuda")
    settle(installer)

    assert runner.downloads == []  # the bytes it already has are not moved again
    assert outcome(installer)["outcome"] == "complete"
    assert (target / ".venv" / "bin" / "python").exists()


def test_pressing_install_twice_is_one_install(tmp_path):
    installer, runner, _, _ = make(tmp_path)
    first = installer.install(accel="cuda")
    second = installer.install(accel="cuda")
    assert first["status"] == "running"
    assert second["status"] in ("running", "complete")
    settle(installer)
    assert len(runner.downloads) <= 1


def test_a_failing_step_says_which_step_and_leaves_a_truthful_marker(tmp_path):
    installer, _, _, _ = make(tmp_path, runner=FakeRunner(fail_on="install -r"))
    installer.install(accel="cuda")
    job = settle_job(installer)
    assert job.status == "failed"
    assert job.error_code == "install_command_failed"
    assert job.step == "requirements"
    record = outcome(installer)
    assert record["outcome"] == "running"  # the marker stays where the work stopped
    assert record["step"] == "requirements"
    assert installer.status()["repairable"] is True


def test_repair_starts_a_finished_install_whose_server_is_gone(tmp_path):
    installer, runner, _, _ = make(tmp_path)
    target = installer.install_dir()
    target.mkdir(parents=True)
    (target / "main.py").write_text("# comfy\n")
    (target / ".venv" / "bin").mkdir(parents=True)
    (target / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")
    installer._write(version=PINNED_VERSION, outcome="complete", pid=DEAD_PID)  # noqa: SLF001

    status = installer.repair()
    assert status["repaired"] == "started"
    assert runner.launches
    assert installer.record()["outcome"] == "complete"


def test_repair_does_not_retry_a_failed_install_behind_someones_back(tmp_path):
    """A disk that was full at 3 a.m. is still full; the reason belongs on a page."""
    installer, runner, _, _ = make(tmp_path)
    installer._write(  # noqa: SLF001
        version=PINNED_VERSION, outcome="failed", step="torch", error="no room on device"
    )
    status = installer.repair()
    assert status["repaired"] is None
    assert runner.launches == []
    assert runner.downloads == []


def test_a_folder_left_by_an_interrupted_move_does_not_swallow_the_tree(tmp_path):
    """Resume past a half-move: main.py ends up in the folder, not under it."""
    installer, runner, _, roots = make(tmp_path)
    target = roots.root_path("comfyui") / f"ComfyUI-{PINNED_VERSION}"
    target.mkdir(parents=True)  # empty, as a killed move would leave it
    installer._write(version=PINNED_VERSION, outcome="running", step="unpack")  # noqa: SLF001

    installer.install(accel="cuda")
    settle(installer)

    assert (target / "main.py").exists()
    assert not (target / f"ComfyUI-{PINNED_VERSION}").exists()
    assert outcome(installer)["outcome"] == "complete"
    assert len(runner.downloads) == 1  # the archive is gone, so the bytes come back


def test_stopping_does_not_signal_whatever_wears_the_old_pid(tmp_path):
    """A reboot reuses numbers; the marker's pid is not a promise about who lives there."""
    installer, _, _, _ = make(tmp_path)
    installed_tree(installer)
    installer._write(version=PINNED_VERSION, outcome="complete", pid=os.getpid())  # noqa: SLF001

    status = installer.stop()
    assert status["stopped"] is False
    assert status["process_running"] is True  # nothing was taken down
    assert "nothing was signalled" in status["note"]
    assert installer.record()["pid"] == os.getpid()


def test_stopping_reaches_the_process_this_installer_started(tmp_path):
    """The mirror of the refusal: when it *is* ours, the signal really lands."""
    if not os.path.isdir("/proc"):
        pytest.skip("this test reads /proc to name the process it stopped")
    installer, _, _, _ = make(tmp_path)
    target = installed_tree(installer)
    # its command line names the install folder, as a real launch does
    proc = subprocess.Popen(
        ["/bin/sh", "-c", f"exec sleep 60 # {target}"], start_new_session=True
    )
    try:
        installer._write(version=PINNED_VERSION, outcome="complete", pid=proc.pid)  # noqa: SLF001
        status = installer.stop()
        assert status["stopped"] is True
        assert status["process_running"] is False
        assert installer.record()["pid"] is None
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            pass
        proc.wait(timeout=5)


# -- the other two doors -----------------------------------------------------


def test_skipping_leaves_the_door_open(tmp_path):
    installer, _, _, _ = make(tmp_path)
    status = installer.skip()
    assert status["skipped"] is True
    assert status["outcome"] == "skipped"
    # and the install is still one press away
    installer.install(accel="cuda")
    settle(installer)
    assert outcome(installer)["outcome"] == "complete"


def test_connecting_an_engine_someone_else_runs_answers_the_step(tmp_path):
    installer, _, engine, _ = make(tmp_path, engine=FakeEngine(answers=False))
    status = installer.mark_connected()
    assert status["outcome"] == "connected"
    assert engine.set_to == []  # the caller sets the address; this only records it
    assert installer.record()["outcome"] == "connected"


# -- the archive -------------------------------------------------------------


def test_an_archive_that_writes_outside_its_folder_is_refused(tmp_path):
    archive = tmp_path / "surprise.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.txt", "not today")
    runner = SubprocessRunner()
    with pytest.raises(InstallError) as exc:
        runner.unpack(archive, tmp_path / "out")
    assert exc.value.code == "archive_unsafe"
    assert not (tmp_path / "escaped.txt").exists()


def test_a_corrupt_archive_says_delete_it_and_install_again(tmp_path):
    archive = tmp_path / "broken.zip"
    archive.write_bytes(b"not a zip at all")
    with pytest.raises(InstallError) as exc:
        SubprocessRunner().unpack(archive, tmp_path / "out")
    assert exc.value.code == "archive_corrupt"


def test_the_plan_names_the_commands_it_would_run(tmp_path):
    installer, _, _, _ = make(tmp_path)
    plan = "\n".join(installer.plan())
    assert PINNED_VERSION in plan
    assert "--lowvram" in plan
    assert "venv" in plan
    assert CUDA_WHEEL_INDEX in plan


# -- the API -----------------------------------------------------------------


def test_the_wizard_step_is_open_until_something_answers(bootstrapped_client):
    client = bootstrapped_client
    installer, _, engine, _ = make(Path(client.app.state.settings.home), engine=FakeEngine(False))
    client.app.state.comfy_install = installer

    steps = client.get("/api/v1/setup/status").json()["steps"]
    assert steps["images"]["looked"] is True
    assert steps["images"]["done"] is False

    client.post("/api/v1/setup/comfyui/skip")
    steps = client.get("/api/v1/setup/status").json()["steps"]
    assert steps["images"]["done"] is True
    assert steps["images"]["skipped"] is True

    engine.answers = True
    steps = client.get("/api/v1/setup/status").json()["steps"]
    assert steps["images"]["done"] is True
    assert steps["images"]["connected"] is True


def test_the_status_page_shows_the_plan_and_the_default_checkpoint(bootstrapped_client):
    client = bootstrapped_client
    installer, _, _, _ = make(Path(client.app.state.settings.home))
    client.app.state.comfy_install = installer

    status = client.get("/api/v1/setup/comfyui").json()
    assert status["version"] is None  # nothing installed yet
    assert status["connected"] is True  # the fake engine answers
    assert status["plan"]
    assert status["default_checkpoint"]["root"] == "comfyui"
    assert status["default_checkpoint"]["path"] == "models/checkpoints"


def test_the_default_checkpoint_lands_where_the_engine_looks(bootstrapped_client):
    client = bootstrapped_client
    seen = {}

    class StubFetch:
        def start(self, **kw):
            seen.update(kw)

            class J:
                def as_dict(self):
                    return {"id": "job-1", "status": "running"}

            return J()

    client.app.state.fetch_jobs = StubFetch()
    res = client.post("/api/v1/setup/comfyui/checkpoint")
    assert res.status_code == 200, res.text
    assert seen["root"] == DEFAULT_CHECKPOINT["root"]
    assert seen["path"] == DEFAULT_CHECKPOINT["path"]
    assert seen["file"].endswith(".safetensors")


def test_installing_answers_with_a_job_not_a_wait(bootstrapped_client):
    client = bootstrapped_client
    installer, _, _, _ = make(Path(client.app.state.settings.home))
    client.app.state.comfy_install = installer
    res = client.post("/api/v1/setup/comfyui/install")
    assert res.status_code == 202, res.text
    job = res.json()["job"]
    assert job["kind"] == "comfyui-install"
    assert job["step"] == STEPS[0]


def test_connecting_keeps_the_address_and_says_what_answered(bootstrapped_client):
    client = bootstrapped_client
    installer, _, engine, _ = make(Path(client.app.state.settings.home), engine=FakeEngine(False))
    client.app.state.comfy_install = installer
    client.app.state.comfy = engine
    res = client.post("/api/v1/setup/comfyui/connect", json={"base_url": "http://192.168.1.9:8188"})
    assert res.status_code == 200, res.text
    assert engine.base_url == "http://192.168.1.9:8188"
    body = res.json()
    assert body["connected"] is False
    assert body["outcome"] == "connected"


def test_a_player_cannot_install_a_picture_engine(player_client):
    res = player_client.post("/api/v1/setup/comfyui/install")
    assert res.status_code in (401, 403)
    res = player_client.get("/api/v1/setup/comfyui")
    assert res.status_code in (401, 403)
