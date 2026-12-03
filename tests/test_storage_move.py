"""Moving a storage root: the copy is proven before the pointer is allowed to move.

The claims worth defending here are narrow and physical: nothing is switched
until every file hashes the same at both ends, the old copy survives until
someone asks for it to go, and a half-finished copy can be finished instead of
started over. Each test below is the smallest thing that breaks when one of
those guarantees is removed.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from helpers import gguf_bytes

import app.library.relocate as relocate

DONE = ("complete", "failed", "cancelled")


# -- helpers ----------------------------------------------------------------


def roots_of(client):
    return client.app.state.storage_roots


def seed(client, names):
    """Put files in the models root. Names ending in .gguf get real GGUF bytes,
    so a scan can catalogue them; anything else stays an ordinary file."""
    base = roots_of(client).root_path("models")
    for name in names:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".gguf"):
            path.write_bytes(gguf_bytes([("general.architecture", 8, "llama")]) + b"\x00" * 40)
        else:
            path.write_bytes(b"payload:" + name.encode() + b"\n" * 17)
    return base


def plan(client, target, root="models"):
    res = client.get("/api/v1/system/move/plan", params={"root": root, "target": str(target)})
    assert res.status_code == 200, res.text
    return res.json()


def start(client, target, root="models"):
    return client.post("/api/v1/system/move", json={"root": root, "target": str(target)})


def moves(client):
    res = client.get("/api/v1/system/moves")
    assert res.status_code == 200, res.text
    return res.json()["jobs"]


def wait(client, job_id, *, want=DONE, timeout=15.0):
    deadline = time.time() + timeout
    jobs = []
    while time.time() < deadline:
        jobs = moves(client)
        job = next((j for j in jobs if j["id"] == job_id), None)
        if job and job["status"] in want:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {want}: {jobs}")


def move_ok(client, target, root="models"):
    res = start(client, target, root)
    assert res.status_code == 202, res.text
    return wait(client, res.json()["job"]["id"], want=("complete",))


def codes(report):
    return [r["code"] for r in report["reasons"]]


def rig_checksum(monkeypatch, target, name_prefix):
    """Make every hash taken of a file under `target` starting with `name_prefix`
    wrong. Stands in for the disk or the cable that quietly changes bytes: the
    move has to notice, and notice before it believes the new location.
    """
    real = relocate.checksum_of

    def rigged(path):
        digest = real(path)
        p = Path(path)
        if p.is_relative_to(target) and p.name.startswith(name_prefix):
            return "0" * 64
        return digest

    monkeypatch.setattr(relocate, "checksum_of", rigged)


def hold_copy(monkeypatch):
    """Pause every file copy until the returned event is set, so a test can act
    while a move is genuinely still running."""
    release = threading.Event()
    real_copy = relocate._copy_file

    def slow_copy(src, here, tick):
        release.wait(10)
        return real_copy(src, here, tick)

    monkeypatch.setattr(relocate, "_copy_file", slow_copy)
    return release


# -- planning ---------------------------------------------------------------


def test_plan_counts_the_tree_and_what_is_not_catalogued(bootstrapped_client, tmp_path):
    seed(bootstrapped_client, ["story.gguf", "nested/other.gguf", "notes.txt"])
    scan = bootstrapped_client.post("/api/v1/library/scan", json={"root": "models"})
    assert scan.status_code == 200, scan.text

    report = plan(bootstrapped_client, tmp_path / "new-disk")
    assert report["files"] == 3
    assert report["bytes"] > 0
    assert report["untracked_files"] == 1  # notes.txt: on disk, not in the catalogue
    assert report["ok"] is True
    assert report["reasons"] == []


def test_plan_refuses_the_path_it_already_has(bootstrapped_client):
    current = roots_of(bootstrapped_client).root_path("models")
    assert codes(plan(bootstrapped_client, current)) == ["same_path"]


def test_plan_refuses_a_target_inside_the_current_root(bootstrapped_client):
    current = roots_of(bootstrapped_client).root_path("models")
    nested = current / "backup" / "models"
    assert codes(plan(bootstrapped_client, nested)) == ["target_inside_root"]

    res = start(bootstrapped_client, nested)
    assert res.status_code == 409 and res.json()["error"]["code"] == "target_inside_root"


def test_plan_refuses_a_target_holding_someone_elses_files(bootstrapped_client, tmp_path):
    seed(bootstrapped_client, ["story.gguf"])
    target = tmp_path / "shared"
    target.mkdir()
    (target / "holiday_photos.jpg").write_bytes(b"no")

    report = plan(bootstrapped_client, target)
    assert codes(report) == ["unexpected_files"]
    assert "holiday_photos.jpg" in report["reasons"][0]["message"]


def test_plan_refuses_a_target_that_is_not_absolute(bootstrapped_client):
    assert codes(plan(bootstrapped_client, "relative/models")) == ["not_absolute"]


def test_plan_refuses_when_the_new_disk_is_too_small(bootstrapped_client, tmp_path, monkeypatch):
    seed(bootstrapped_client, ["story.gguf"])
    monkeypatch.setattr(relocate, "disk_free_bytes", lambda p: 10)
    report = plan(bootstrapped_client, tmp_path / "cramped")
    assert codes(report) == ["insufficient_disk"]
    assert "GB free" in report["reasons"][0]["message"]


def test_plan_refuses_a_root_full_of_symlinks(bootstrapped_client, tmp_path):
    base = seed(bootstrapped_client, ["story.gguf"])
    outside = tmp_path / "somewhere-else.gguf"
    outside.write_bytes(b"not mine")
    (base / "convenient.gguf").symlink_to(outside)

    report = plan(bootstrapped_client, tmp_path / "new-disk")
    assert codes(report) == ["symlinks_present"]
    assert "convenient.gguf" in report["reasons"][0]["message"]


def test_plan_says_stop_when_a_model_is_reading_from_there(bootstrapped_client, tmp_path):
    from app.runtime.llamacpp import LlamaInstance

    seed(bootstrapped_client, ["story.gguf"])
    bootstrapped_client.app.state.llamacpp.instances["i1"] = LlamaInstance(
        id="i1", name="Story server", model_ref="models:story.gguf", port=8080, state="ready"
    )
    report = plan(bootstrapped_client, tmp_path / "new-disk")
    assert "model_in_use" in codes(report)
    assert "Story server" in report["reasons"][-1]["message"]


# -- the move ---------------------------------------------------------------


def test_a_move_copies_everything_then_points_at_the_new_place(bootstrapped_client, tmp_path):
    base = seed(bootstrapped_client, ["story.gguf", "nested/deep/other.gguf"])
    target = tmp_path / "bigger-disk" / "models"

    job = move_ok(bootstrapped_client, target)
    assert job["status"] == "complete"
    assert job["phase"] == "done"
    assert job["files_done"] == job["files_total"] == 2
    assert job["pct"] == 100

    assert roots_of(bootstrapped_client).root_path("models") == target
    stored = bootstrapped_client.get("/api/v1/system/storage").json()["roots"]["models"]
    assert stored["path"] == str(target) and stored["chosen"] is True

    assert (target / "story.gguf").read_bytes() == (base / "story.gguf").read_bytes()
    assert (target / "nested/deep/other.gguf").read_bytes() == (
        base / "nested/deep/other.gguf"
    ).read_bytes()


def test_the_catalogue_needs_no_rewriting_after_a_move(bootstrapped_client, tmp_path):
    seed(bootstrapped_client, ["story.gguf", "nested/other.gguf"])
    scan = bootstrapped_client.post("/api/v1/library/scan", json={"root": "models"})
    assert scan.status_code == 200, scan.text

    before = bootstrapped_client.get("/api/v1/library/assets").json()["assets"]
    refs_before = sorted(f["ref"] for a in before for f in a["locations"])
    assert refs_before

    move_ok(bootstrapped_client, tmp_path / "new-disk")

    after = bootstrapped_client.get("/api/v1/library/assets").json()["assets"]
    refs_after = sorted(f["ref"] for a in after for f in a["locations"])
    assert refs_after == refs_before
    assert all(f["present"] for a in after for f in a["locations"])


def test_the_old_copy_stays_until_cleanup_is_asked_for(bootstrapped_client, tmp_path):
    base = seed(bootstrapped_client, ["story.gguf"])
    total = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    job = move_ok(bootstrapped_client, tmp_path / "new-disk")

    assert base.exists() and (base / "story.gguf").exists()

    res = bootstrapped_client.post(f"/api/v1/system/moves/{job['id']}/cleanup")
    assert res.status_code == 200, res.text
    cleaned = res.json()["job"]
    assert cleaned["status"] == "cleaned"
    assert cleaned["freed_bytes"] == total
    assert not base.exists()


def test_cleanup_refuses_while_a_model_is_still_running(bootstrapped_client, tmp_path):
    from app.runtime.llamacpp import LlamaInstance

    base = seed(bootstrapped_client, ["story.gguf"])
    job = move_ok(bootstrapped_client, tmp_path / "new-disk")
    bootstrapped_client.app.state.llamacpp.instances["i1"] = LlamaInstance(
        id="i1", name="Story server", model_ref="models:story.gguf", port=8080, state="ready"
    )

    res = bootstrapped_client.post(f"/api/v1/system/moves/{job['id']}/cleanup")
    assert res.status_code == 409 and res.json()["error"]["code"] == "model_in_use"
    assert base.exists()

    bootstrapped_client.app.state.llamacpp.instances["i1"].state = "stopped"
    assert bootstrapped_client.post(f"/api/v1/system/moves/{job['id']}/cleanup").status_code == 200


def test_cleanup_refuses_a_move_that_never_switched(bootstrapped_client, tmp_path, monkeypatch):
    seed(bootstrapped_client, ["story.gguf"])
    target = tmp_path / "flaky-disk"
    rig_checksum(monkeypatch, target, "story")

    job = wait(bootstrapped_client, start(bootstrapped_client, target).json()["job"]["id"])
    assert job["status"] == "failed"

    res = bootstrapped_client.post(f"/api/v1/system/moves/{job['id']}/cleanup")
    assert res.status_code == 409 and res.json()["error"]["code"] == "not_switched"


def test_a_file_that_arrived_wrong_fails_the_move_and_leaves_the_pointer(
    bootstrapped_client, tmp_path, monkeypatch
):
    base = seed(bootstrapped_client, ["a.gguf", "b.gguf"])
    target = tmp_path / "flaky-disk"
    rig_checksum(monkeypatch, target, "b")

    job = wait(bootstrapped_client, start(bootstrapped_client, target).json()["job"]["id"])
    assert job["status"] == "failed"
    assert "did not survive the copy" in job["error"]
    assert roots_of(bootstrapped_client).root_path("models") == base  # never switched
    assert (base / "b.gguf").exists()  # the original is untouched
    assert not list(target.rglob("b.gguf*"))  # the bad copy is not left behind


def test_a_partial_copy_is_finished_not_started_over(bootstrapped_client, tmp_path):
    base = seed(bootstrapped_client, ["big.gguf"])
    body = base / "big.gguf"
    body.write_bytes(bytes(range(256)) * 800)  # ~200 KB, several chunks
    total = body.stat().st_size
    target = tmp_path / "new-disk"
    target.mkdir(parents=True)

    already = 1000
    (target / "big.gguf.part").write_bytes(body.read_bytes()[:already])

    job = move_ok(bootstrapped_client, target)
    # The proof it resumed instead of starting over: only the missing bytes were
    # read off the old disk, the bar still accounts for the whole file, and what
    # arrived matches the original byte for byte.
    assert job["bytes_copied"] == total - already
    assert job["done_bytes"] == total
    assert (target / "big.gguf").read_bytes() == body.read_bytes()


def test_hardlinked_entries_arrive_as_one_copy_of_the_bytes(bootstrapped_client, tmp_path):
    base = seed(bootstrapped_client, ["one/model.gguf"])
    second = base / "two" / "model.gguf"
    second.parent.mkdir(parents=True, exist_ok=True)
    os.link(base / "one/model.gguf", second)

    target = tmp_path / "new-disk"
    job = move_ok(bootstrapped_client, target)
    assert job["files_done"] == 2

    moved_a = target / "one/model.gguf"
    moved_b = target / "two/model.gguf"
    assert moved_a.read_bytes() == moved_b.read_bytes()
    assert os.stat(moved_a).st_ino == os.stat(moved_b).st_ino


def test_a_move_is_not_started_twice(bootstrapped_client, tmp_path, monkeypatch):
    seed(bootstrapped_client, ["story.gguf"])
    target = tmp_path / "new-disk"
    release = hold_copy(monkeypatch)

    first = start(bootstrapped_client, target)
    second = start(bootstrapped_client, target)
    release.set()

    assert first.status_code == second.status_code == 202
    assert first.json()["job"]["id"] == second.json()["job"]["id"]
    wait(bootstrapped_client, first.json()["job"]["id"], want=("complete",))
    assert len(moves(bootstrapped_client)) == 1


def test_a_second_destination_is_refused_while_one_is_running(
    bootstrapped_client, tmp_path, monkeypatch
):
    seed(bootstrapped_client, ["story.gguf"])
    disk_a = tmp_path / "disk-a"
    release = hold_copy(monkeypatch)

    start(bootstrapped_client, disk_a)
    res = start(bootstrapped_client, tmp_path / "disk-b")
    release.set()

    assert res.status_code == 409 and res.json()["error"]["code"] == "move_running"
    wait(bootstrapped_client, f"move:models:{disk_a}", want=("complete",))


def test_a_retry_after_a_failed_move_only_copies_what_is_missing(
    bootstrapped_client, tmp_path, monkeypatch
):
    base = seed(bootstrapped_client, ["a.gguf", "b.gguf"])
    (base / "b.gguf").write_bytes(b"x" * 5000)
    target = tmp_path / "flaky-disk"

    broken = {"yes": True}
    real = relocate.checksum_of

    def rigged(path):
        digest = real(path)
        p = Path(path)
        if broken["yes"] and p.is_relative_to(target) and p.name.startswith("b"):
            return "0" * 64
        return digest

    monkeypatch.setattr(relocate, "checksum_of", rigged)

    first = wait(bootstrapped_client, start(bootstrapped_client, target).json()["job"]["id"])
    assert first["status"] == "failed"

    broken["yes"] = False  # the cable is fine now; the retry should not start from zero
    job = move_ok(bootstrapped_client, target)
    assert job["bytes_copied"] == 5000


def test_a_move_that_was_overtaken_does_not_overwrite_the_pointer(
    bootstrapped_client, tmp_path
):
    import pytest

    from app.core.errors import ApiError
    from app.library.relocate import MoveJob

    base = seed(bootstrapped_client, ["story.gguf"])
    move_ok(bootstrapped_client, tmp_path / "disk-a")

    # A move that planned before the first one switched is now holding a source
    # nobody reads from. Writing its own line of config would send the root to a
    # half-copied folder, so it has to lose instead of win.
    stale = MoveJob(
        id="move:models:stale",
        root="models",
        source=str(base),
        target=str(tmp_path / "disk-b"),
    )
    with pytest.raises(ApiError) as err:
        bootstrapped_client.app.state.move_jobs._switch(stale)
    assert err.value.code == "already_moved"
    assert roots_of(bootstrapped_client).root_path("models") == tmp_path / "disk-a"


def test_a_model_started_midway_stops_the_switch(bootstrapped_client, tmp_path, monkeypatch):
    from app.runtime.llamacpp import LlamaInstance

    base = seed(bootstrapped_client, ["story.gguf"])
    target = tmp_path / "new-disk"
    release = hold_copy(monkeypatch)
    job_id = start(bootstrapped_client, target).json()["job"]["id"]

    # The plan said the disk was free to move; that was true then. Someone
    # starting a server while the bytes are in flight has to be heard.
    bootstrapped_client.app.state.llamacpp.instances["i1"] = LlamaInstance(
        id="i1", name="Story server", model_ref="models:story.gguf", port=8080, state="ready"
    )
    release.set()

    job = wait(bootstrapped_client, job_id)
    assert job["status"] == "failed"
    assert "just before the switch" in job["error"]
    assert roots_of(bootstrapped_client).root_path("models") == base


def test_a_cancelled_move_leaves_the_pointer_alone(bootstrapped_client, tmp_path, monkeypatch):
    base = seed(bootstrapped_client, ["story.gguf"])
    release = hold_copy(monkeypatch)
    job_id = start(bootstrapped_client, tmp_path / "new-disk").json()["job"]["id"]

    res = bootstrapped_client.delete(f"/api/v1/system/moves/{job_id}")
    assert res.status_code == 200, res.text
    release.set()

    job = wait(bootstrapped_client, job_id, want=("cancelled",))
    assert "nothing was switched" in job["error"]
    assert roots_of(bootstrapped_client).root_path("models") == base


def test_downloads_and_moves_keep_their_lists_apart(bootstrapped_client, tmp_path):
    seed(bootstrapped_client, ["story.gguf"])
    move_ok(bootstrapped_client, tmp_path / "new-disk")

    assert len(moves(bootstrapped_client)) == 1
    assert bootstrapped_client.get("/api/v1/library/jobs").json()["jobs"] == []


# -- the API surface --------------------------------------------------------


def test_move_routes_are_on_the_api_surface(bootstrapped_client):
    paths = bootstrapped_client.get("/openapi.json").json()["paths"]
    for path in (
        "/api/v1/system/move",
        "/api/v1/system/move/plan",
        "/api/v1/system/moves",
        "/api/v1/system/moves/{job_id}",
        "/api/v1/system/moves/{job_id}/cleanup",
    ):
        assert path in paths, path


def test_move_needs_an_admin(bootstrapped_client):
    bootstrapped_client.cookies.clear()
    assert bootstrapped_client.get("/api/v1/system/moves").status_code == 401


def test_plan_rejects_an_unknown_root(bootstrapped_client):
    res = bootstrapped_client.get(
        "/api/v1/system/move/plan", params={"root": "nope", "target": "/tmp/x"}
    )
    assert res.status_code == 422  # the pattern refuses it before anything is touched
