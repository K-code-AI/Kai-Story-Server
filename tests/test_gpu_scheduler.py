"""The GPU gate: who may hold the card, who waits, and what the page says about it.

A story turn and a picture want the same VRAM, and the failure modes are
symmetric — let both run and one dies on an out-of-memory; freeze the story and
the player waits on a spinner for a lighthouse nobody asked for. So these tests
are mostly about the *order* in which the two get the card, under each policy,
and about what a person is told while they wait.

No GPU and no llama.cpp are involved. `LlamaCppManager` is represented by a fake
that records stops and starts, and readiness is an injected predicate — the real
thing is a socket to a port, and a test that waits on a model load is a test that
fails on a slow disk instead of on a wrong decision.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.jobs import Cancelled
from app.runtime.gpu import POLICIES, GpuScheduler


class Inst:
    def __init__(self, id, port, embedding=False, state="ready", model_ref="models:m.gguf"):
        self.id = id
        self.name = id
        self.port = port
        self.embedding = embedding
        self.state = state
        self.model_ref = model_ref
        self.pid = 123


class Manager:
    """Enough of `LlamaCppManager` to see what the scheduler asks for."""

    def __init__(self, *insts):
        self.instances = {i.id: i for i in insts}
        self.stopped: list[str] = []
        self.started: list[str] = []

    def stop(self, instance_id):
        self.stopped.append(instance_id)
        self.instances[instance_id].state = "stopped"
        self.instances[instance_id].pid = None
        return self.instances[instance_id]

    def start(self, instance_id, model_path, resolve_binary=None):
        self.started.append(instance_id)
        self.instances[instance_id].state = "ready"
        return self.instances[instance_id]


class Roots:
    def resolve(self, ref):
        return Path("/tmp") / ref.split(":")[-1]


class Comfy:
    def __init__(self, devices=None, raises=False):
        self._devices = devices if devices is not None else []
        self._raises = raises

    def status(self, refresh=False):
        if self._raises:
            raise RuntimeError("connection refused")
        return {"connected": bool(self._devices), "devices": self._devices}


def sched(*insts, policy="coexist", comfy=None, ready=True):
    state = SimpleNamespace(storage_roots=Roots())
    g = GpuScheduler(
        state,
        instances=Manager(*insts) if insts else object(),
        comfy=comfy,
        probe=lambda port: ready,
        sleeper=lambda s: None,
    )
    g.set_policy(policy)
    g.set_basalt_url("")  # tests never touch a real Basalt unless they say so
    return g


# -- the policy knob ---------------------------------------------------------


def test_the_three_policies_are_named_with_what_each_one_does():
    g = sched(Inst("story", 8400))
    assert [p["id"] for p in g.snapshot()["policies"]] == list(POLICIES)
    assert all(p["note"] for p in g.snapshot()["policies"])
    assert g.snapshot()["policy"] == "coexist"
    assert g.snapshot()["policy_note"]


def test_an_unknown_policy_is_refused_in_words():
    g = sched(Inst("story", 8400))
    with pytest.raises(ValueError) as exc:
        g.set_policy("whatever")
    assert "whatever" in str(exc.value)
    assert g.policy == "coexist"


def test_moving_back_to_coexist_wakes_what_the_scheduler_parked():
    g = sched(Inst("story", 8400), policy="serialize")
    with g.acquire("a picture"):
        assert g.snapshot()["gate"]["parked"] == "story"
    g.set_policy("coexist")
    assert g.snapshot()["gate"]["parked"] is None
    assert g._instances.started == ["story"]  # type: ignore[attr-defined]


# -- who holds the card ------------------------------------------------------


def test_coexist_draws_without_touching_the_story_model():
    g = sched(Inst("story", 8400))
    with g.acquire("a picture") as info:
        assert info["parked"] is None
        assert g.snapshot()["gate"]["renders"] == 1
    assert g._instances.stopped == []  # type: ignore[attr-defined]
    assert g.snapshot()["gate"]["renders"] == 0


def test_serialize_takes_the_model_off_and_puts_it_back():
    g = sched(Inst("story", 8400), policy="serialize")
    with g.acquire("a picture") as info:
        assert info["parked"] == "story"
        assert g.snapshot()["llm"]["state"] == "parked"
    assert g._instances.stopped == ["story"]  # type: ignore[attr-defined]
    assert g._instances.started == ["story"]  # type: ignore[attr-defined]
    assert g.snapshot()["gate"]["parked"] is None


def test_image_first_stays_asleep_until_a_player_asks():
    """An authoring batch is not a player: waking after every picture is churn."""
    g = sched(Inst("story", 8400), policy="image-first")
    with g.acquire("a cover"):
        pass
    assert g._instances.started == []  # type: ignore[attr-defined]
    assert g.snapshot()["gate"]["parked"] == "story"

    woke = g.wake_for_story()
    assert woke["woke"] is True and woke["ready"] is True and woke["instance"] == "story"
    assert g._instances.started == ["story"]  # type: ignore[attr-defined]
    assert g.snapshot()["llm"]["reload_seconds"] is not None
    # Nothing parked, nothing to wake: a turn that follows pays nothing twice.
    assert g.wake_for_story()["woke"] is False


def test_the_embedding_model_is_never_parked():
    g = sched(Inst("story", 8400), Inst("embed", 8401, embedding=True), policy="serialize")
    assert g.snapshot()["embeddings"]["resident"] is True
    with g.acquire("a picture"):
        pass
    assert g._instances.stopped == ["story"]  # type: ignore[attr-defined]
    assert g._instances.started == ["story"]  # type: ignore[attr-defined]


def test_a_model_the_admin_stopped_is_left_stopped():
    """The gate wakes what *it* parked, and takes no interest in anything else."""
    g = sched(Inst("story", 8400), policy="serialize")
    with g.acquire("a picture"):
        pass
    g._instances.stop("story")  # the admin pressed Stop in another window
    g._instances.started.clear()
    assert g.wake_for_story()["woke"] is False
    assert g._instances.started == []  # type: ignore[attr-defined]


def test_nothing_is_parked_when_the_story_is_not_on_this_machine():
    """Two story models and no gateway: guessing which one to stop is a bad idea."""
    g = sched(Inst("a", 8400), Inst("b", 8401), policy="serialize")
    with g.acquire("a picture") as info:
        assert info["parked"] is None
    snap = g.snapshot()
    assert snap["llm"]["instance"] is None
    assert "managed instance" in snap["llm"]["why"]
    assert g._instances.stopped == []  # type: ignore[attr-defined]


# -- waiting ----------------------------------------------------------------


def test_a_render_waits_for_the_turn_in_front_of_it():
    g = sched(Inst("story", 8400))
    g.turn_started(1)
    said: list[str] = []
    inside = threading.Event()

    def worker():
        with g.acquire("a picture", on_wait=said.append):
            inside.set()

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.3)
    assert not inside.is_set(), "art took the card while a turn was generating"
    assert said == ["a turn is being written"]
    g.turn_finished(1)
    inside.wait(3)
    t.join(3)
    assert inside.is_set()


def test_a_cancelled_render_never_parks_anything():
    g = sched(Inst("story", 8400), policy="serialize")
    g.turn_started(1)
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        with g.acquire("a picture", stop=stop):
            pass
    assert g._instances.stopped == []  # type: ignore[attr-defined]
    assert g.snapshot()["gate"]["renders"] == 0


def test_a_wedged_turn_does_not_starve_the_picture_queue_forever():
    import app.runtime.gpu as gpu_module

    g = sched(Inst("story", 8400))
    g.turn_started(1)
    deadline = time.monotonic()
    entered = False
    original = gpu_module.TURN_GRACE
    gpu_module.TURN_GRACE = 0.2
    try:
        with g.acquire("a picture"):
            entered = True
    finally:
        gpu_module.TURN_GRACE = original
        g.turn_finished(1)
    assert entered and time.monotonic() - deadline < 2
    assert any(e["kind"] == "impatient" for e in g.snapshot()["recent"])


def test_turn_counting_is_not_a_single_global_counter():
    """Two stories, one finished: the card is still busy until both are done."""
    g = sched(Inst("story", 8400))
    g.turn_started(1)
    g.turn_started(2)
    g.turn_finished(1)
    assert g.snapshot()["gate"]["story_turns"] == 1
    g.turn_finished(2)
    assert g.snapshot()["gate"]["story_turns"] == 0
    g.turn_finished(2)  # a stray finish cannot go negative
    assert g.snapshot()["gate"]["story_turns"] == 0


# -- what the page reads ----------------------------------------------------


def test_the_engine_that_answers_is_the_one_named_as_the_source():
    g = sched(
        Inst("story", 8400),
        comfy=Comfy([{"name": "cuda:0", "vram_total": 12 * 1024**3, "vram_free": 4 * 1024**3}]),
    )
    vram = g.snapshot()["vram"]
    assert vram["source"] == "comfyui"
    assert vram["total_mib"] == pytest.approx(12 * 1024)
    assert vram["free_mib"] == pytest.approx(4 * 1024)


def test_a_stopped_engine_is_reported_rather_than_raised(monkeypatch):
    """Nothing on this page is allowed to fail, including the things that do."""
    import app.setupmod.preflight as preflight

    monkeypatch.setattr(preflight, "probe_gpu", lambda: {"ok": False, "error": "no driver"})
    g = sched(Inst("story", 8400), comfy=Comfy(raises=True))
    snap = g.snapshot()
    assert snap["policy"] == "coexist"
    assert snap["llm"]["instance"] == "story"
    assert all(snap["vram"][k] is None for k in ("total_mib", "used_mib", "free_mib", "source"))


def test_the_driver_is_asked_when_no_engine_is_running(monkeypatch):
    import app.setupmod.preflight as preflight

    monkeypatch.setattr(
        preflight,
        "probe_gpu",
        lambda: {"data": {"gpus": [{"name": "rtx", "memory_total_mib": 12288, "memory_used_mib": 9000}]}},
    )
    g = sched(Inst("story", 8400), comfy=Comfy([]))
    vram = g.snapshot()["vram"]
    assert vram["source"] == "nvidia-smi"
    assert vram["used_mib"] == 9000
    assert vram["free_mib"] == pytest.approx(3288)


def test_a_driver_that_will_not_answer_says_unknown_not_zero(monkeypatch):
    import app.setupmod.preflight as preflight

    monkeypatch.setattr(
        preflight,
        "probe_gpu",
        lambda: {"data": {"gpus": [{"name": "apu", "memory_total_mib": 4096, "memory_used_mib": None}]}},
    )
    g = sched(Inst("story", 8400))
    vram = g.snapshot()["vram"]
    assert vram["used_mib"] is None and vram["free_mib"] is None and vram["source"] is None


def test_the_gate_says_what_it_is_doing_in_its_own_words():
    g = sched(Inst("story", 8400), policy="serialize")
    with g.acquire("a cover"):
        pass
    kinds = [e["kind"] for e in g.snapshot()["recent"]]
    assert "park" in kinds and "resume" in kinds
    text = " ".join(e["text"] for e in g.snapshot()["recent"])
    assert "story" in text


# -- the turn and the job pass through the gate ------------------------------


def test_a_render_asks_the_gate_before_it_touches_the_engine():
    from app.images import jobs as jobs_module

    seen: list[str] = []

    class Gate:
        def acquire(self, reason, on_wait=None, stop=None):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                seen.append("gate")
                yield {"waited": 0.0, "parked": None, "policy": "coexist"}

            return cm()

    state = SimpleNamespace(gpu=Gate())
    j = jobs_module.ImageJobs(state, engine=None)
    j._render = lambda job, workflow, timeout: seen.append("render")  # type: ignore[method-assign]
    job = SimpleNamespace(cancel=threading.Event())
    j._run(job, {}, 30)  # type: ignore[arg-type]
    assert seen == ["gate", "render"]


def test_a_waiting_job_says_why_on_the_job_itself():
    from app.images import jobs as jobs_module

    published: list = []
    registry = SimpleNamespace(publish=lambda job: published.append(job.progress.copy()))
    job = SimpleNamespace(progress={})
    jobs_module._queued(registry, job, "a turn is being written")  # type: ignore[arg-type]
    assert job.progress["state"] == "queued"
    assert "a turn is being written" in job.progress["stage"]
    assert published, "a queued job that never publishes looks exactly like a hung one"


# -- the route and the turn --------------------------------------------------


def h(c):
    token = getattr(c, "token", None) or getattr(c, "admin_token", None)
    return {"Authorization": f"Bearer {token}"} if token else {}


def code(res):
    return res.json().get("error", {}).get("code")


class GateRecorder:
    """What the story asked the scheduler for, and in what order."""

    def __init__(self, wake=None):
        self.log: list[str] = []
        self._wake = wake or {"woke": False}

    def wake_for_story(self):
        self.log.append("wake")
        return self._wake

    def turn_started(self, story_id=None):
        self.log.append("start")

    def turn_finished(self, story_id=None):
        self.log.append("finish")


class ScriptedGateway:
    def __init__(self, text):
        self.text = text

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        class Meta:
            model = "scripted-1"
            dropped_params: list[str] = []

        yield ("resolved", Meta())
        yield ("delta", self.text)


def test_the_gpu_page_shows_and_keeps_the_choice(bootstrapped_client):
    c = bootstrapped_client
    snap = c.get("/api/v1/system/gpu", headers=h(c))
    assert snap.status_code == 200, snap.text
    assert snap.json()["policy"] == "coexist"

    res = c.put("/api/v1/system/gpu", json={"policy": "serialize"}, headers=h(c))
    assert res.status_code == 200, res.text
    assert res.json()["policy"] == "serialize"
    assert c.get("/api/v1/system/gpu", headers=h(c)).json()["policy"] == "serialize"

    # A restart reads the same row the page wrote, not a default.
    fresh = GpuScheduler(c.app.state)
    with c.app.state.session_factory() as db:
        fresh.load(db)
    assert fresh.policy == "serialize"


def test_a_policy_that_does_not_exist_is_answered_with_the_ones_that_do(
    bootstrapped_client,
):
    c = bootstrapped_client
    res = c.put("/api/v1/system/gpu", json={"policy": "yolo"}, headers=h(c))
    assert res.status_code == 400
    assert code(res) == "unknown_policy"
    assert "coexist" in res.json()["error"]["message"]
    assert c.get("/api/v1/system/gpu", headers=h(c)).json()["policy"] == "coexist"


def test_a_player_is_not_shown_the_machines(player_client):
    res = player_client.get("/api/v1/system/gpu", headers=h(player_client))
    assert res.status_code in (401, 403)


def test_a_turn_tells_the_gate_it_holds_the_card(player_client):
    c = player_client
    res = c.post("/api/v1/stories", headers=h(c), json={"title": "Ferry", "premise": "P"})
    story_id = res.json()["story"]["id"]  # the opening turn ran with no gate notice

    gate = GateRecorder(wake={"woke": True, "instance": "story", "seconds": 2.5, "ready": True})
    old_gateway, old_gpu = c.app.state.gateway, c.app.state.gpu
    c.app.state.gateway = ScriptedGateway('{"narrative": "The rope is cold.", "choices": ["Pull"]}')
    c.app.state.gpu = gate
    try:
        res = c.post(f"/api/v1/stories/{story_id}/turns", headers=h(c), json={"action": "Pull"})
        assert res.status_code == 200, res.text
    finally:
        c.app.state.gateway, c.app.state.gpu = old_gateway, old_gpu

    # Wake first — the model has to be on the card before it can be asked —
    # then the window that owns it, opened and closed around the generation.
    assert gate.log == ["wake", "start", "finish"]
    items = c.get("/api/v1/events?after_seq=0", headers=h(c)).json()["items"]
    wakes = [e for e in items if e["type"] == "gpu.wake"]
    assert wakes and wakes[-1]["payload"]["seconds"] == 2.5


# -- the Basalt handoff -------------------------------------------------------


def _record_calls(g, model=None, sleep_ok=True):
    """Replace Basalt's two HTTP seams with a recorder."""
    calls = []
    g._basalt_loaded_model = lambda: model
    def call(path, payload=None, timeout=15.0):
        calls.append((path, payload))
        return sleep_ok if path == "/sleep" else True
    g._basalt_call = call
    return calls


def test_a_picture_puts_basalt_to_sleep_and_wakes_it_after():
    g = sched()
    g.set_basalt_url("http://basalt.test")
    calls = _record_calls(g)
    freed = []
    g._comfy = SimpleNamespace(
        client=lambda: SimpleNamespace(_send=lambda m, p, **k: freed.append(p))
    )
    with g.acquire("a picture"):
        pass
    assert [c[0] for c in calls] == ["/sleep", "/wake"]
    assert freed == ["/free"], "ComfyUI must be freed before the wake"


def test_a_huge_pack_is_unloaded_not_slept():
    g = sched()
    g.set_basalt_url("http://basalt.test")
    calls = _record_calls(g, model="qwen3.8-fn-uncensored")
    with g.acquire("a picture"):
        pass
    assert [c[0] for c in calls] == ["/unload", "/load"]
    assert calls[1][1] == {"model": "qwen3.8-fn-uncensored"}


def test_a_host_without_basalt_pays_nothing():
    g = sched()
    calls = _record_calls(g)
    with g.acquire("a picture"):
        pass
    assert calls == []


def test_a_refused_sleep_falls_back_to_unload():
    g = sched()
    g.set_basalt_url("http://basalt.test")
    calls = _record_calls(g, sleep_ok=False)
    with g.acquire("a picture"):
        pass
    assert [c[0] for c in calls] == ["/sleep", "/unload", "/load"]
