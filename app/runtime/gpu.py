"""One card, two appetites: the story and the pictures (§2a).

A story turn and a picture want the same VRAM at the same moment, and the two
ways to lose are symmetric. Let both run and the turn stutters or the render
dies on an out-of-memory; freeze the story until every picture is in and the
player is staring at a spinner because Kai felt like drawing a lighthouse. So
the arbitration lives in one place, and the place is not the image code — an
image job that decides for itself when it may touch the GPU is an image job
that will be joined later by the next thing that wants VRAM.

Three policies, admin-chosen, because hosts differ more than opinions do:

* ``coexist`` (default) — LLM, embeddings and ComfyUI stay resident. A render
  waits for the turn in front of it to finish and renders run one at a time.
  This is what a 12 GB machine with a MoE tier and ``--lowvram`` actually does.
* ``image-first`` — for an authoring session (covers and portraits in a batch).
  The story model comes off the card while art is being made and is woken when
  a player asks for a turn, so the batch costs nobody a stutter.
* ``serialize`` — tight-VRAM hosts. The story model comes off before a render
  and is reloaded as soon as the card is free, because on those hosts a player
  is waiting, not an author.

Two rules the policies do not touch. **The embedding model stays resident**: it
is small, and a parked embedder does not merely delay a turn, it makes memory
retrieval fail in the middle of a story. **A turn outranks a picture**: art is
the thing that can wait, and a render that has already been cancelled while
waiting never gets to park anything at all.

Waking a model is measured and reported rather than absorbed. A reload is
minutes on a cold NVMe and the honest interface says "waking the story model"
with the number next to it; a spinner that hides a two-minute load teaches the
player that Kai is slow, which is a lie about a disk.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from app.core.jobs import Cancelled

log = logging.getLogger(__name__)

POLICY_SETTING = "gpu.policy"
POLICIES = ("coexist", "image-first", "serialize")
DEFAULT_POLICY = "coexist"

BASALT_URL_SETTING = "gpu.basalt_url"
DEFAULT_BASALT_URL = "http://127.0.0.1:8080"
# Packs too big for /sleep's "weights stay in RAM" trick get fully unloaded,
# exactly as the render scripts do.
HUGE_MODEL_MARKERS = ("qwen3.8", "flash-next")

#: What each policy promises, in the words the admin page shows next to it.
POLICY_NOTES = {
    "coexist": (
        "Story model, embeddings and ComfyUI all stay in VRAM. A picture waits "
        "for the turn in front of it and renders go one at a time."
    ),
    "image-first": (
        "Authoring sessions. The story model is taken off the card while art is "
        "being made and woken again when a player asks for a turn."
    ),
    "serialize": (
        "One thing at a time. The story model comes off before a render and is "
        "reloaded as soon as the card is free, because a player is waiting."
    ),
}

TURN_GRACE = 120.0  # how long a render waits for a turn in front of it
READY_TIMEOUT = 300.0  # how long a woken model gets to answer
POLL = 0.2


def _port_of(url: str | None) -> int | None:
    """The port a base URL points at, or None when it is not a local server."""
    if not url:
        return None
    marker = "127.0.0.1:"
    idx = url.find(marker)
    if idx < 0:
        return None
    digits = ""
    for ch in url[idx + len(marker) :]:
        if not ch.isdigit():
            break
        digits += ch
    return int(digits) if digits else None


def _http_ready(port: int) -> bool:
    """Does a llama-server answer /health yet? Blocking; call off the loop."""
    import httpx

    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


class GpuScheduler:
    """The single place that decides who may hold the GPU, and who waits."""

    def __init__(
        self,
        state: Any,
        *,
        instances: Any = None,
        comfy: Any = None,
        probe: Callable[[int], bool] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._state = state
        self._instances = instances if instances is not None else getattr(state, "llamacpp", None)
        self._comfy = comfy if comfy is not None else getattr(state, "comfy", None)
        self._probe = probe or _http_ready
        self._sleep = sleeper or time.sleep
        self._policy = DEFAULT_POLICY
        self._basalt_url: str | None = DEFAULT_BASALT_URL
        self._basalt_mode: str | None = None  # what the last pause did: sleep|unload
        self._basalt_model: str | None = None
        self._cv = threading.Condition()
        self._turns = 0
        self._renders = 0
        self._waiting = 0
        # The instance *this scheduler* stopped, so that only what we parked is
        # ever restarted. An instance the admin stopped is the admin's business.
        self._parked: str | None = None
        self._parked_reason: str | None = None
        self._last_reload: float | None = None
        self._events: list[dict[str, Any]] = []  # last few decisions, for the page

    # -- the policy ---------------------------------------------------------

    @property
    def policy(self) -> str:
        return self._policy

    def set_policy(self, name: str) -> str:
        if name not in POLICIES:
            raise ValueError(
                f"Unknown policy '{name}'. Kai knows: {', '.join(POLICIES)}."
            )
        changed = name != self._policy
        self._policy = name
        # Switching to coexist while a model is parked must not leave the story
        # asleep: the whole point of the new policy is that nothing gets parked.
        if changed and name == "coexist":
            self._resume("policy changed")
        if changed:
            self._record("policy", f"policy is now {name}")
            self._publish()
        return self._policy

    def load(self, db: Any) -> str:
        """Read the saved policy. An unreadable value falls back, loudly logged."""
        from app.db.models import Setting

        row = db.get(Setting, POLICY_SETTING)
        value = row.value if row and isinstance(row.value, str) else None
        if value is None:
            return self._policy
        try:
            return self.set_policy(value)
        except ValueError:
            log.warning("ignoring saved gpu policy %r", value)
            return self._policy

    def load_basalt(self, db: Any) -> None:
        """Read the saved Basalt address. An empty value switches handoff off."""
        from app.db.models import Setting

        row = db.get(Setting, BASALT_URL_SETTING)
        if row and isinstance(row.value, str):
            self._basalt_url = row.value.rstrip("/") or None

    def save(self, db: Any) -> None:
        from app.db.models import Setting

        db.merge(Setting(key=POLICY_SETTING, value=self._policy))
        db.merge(Setting(key=BASALT_URL_SETTING, value=self._basalt_url or ""))
        db.commit()

    # -- the story side -----------------------------------------------------

    def turn_started(self, story_id: int | None = None) -> None:
        with self._cv:
            self._turns += 1
        self._publish()

    def turn_finished(self, story_id: int | None = None) -> None:
        with self._cv:
            self._turns = max(0, self._turns - 1)
            self._cv.notify_all()
        self._publish()

    def wake_for_story(self) -> dict[str, Any]:
        """Bring a parked story model back before a turn. Blocking; off the loop.

        Returns what the player is about to wait, so the turn can say it out
        loud instead of leaving the first token to explain a cold model.
        """
        with self._cv:
            parked, reason = self._parked, self._parked_reason
        if not parked:
            return {"woke": False, "seconds": 0.0, "instance": None}
        started = time.monotonic()
        ok = self._start_instance(parked)
        waited = round(time.monotonic() - started, 1)
        self._last_reload = waited
        with self._cv:
            if self._parked == parked:
                self._parked = None
                self._parked_reason = None
        self._record("wake", f"woke {parked} in {waited}s" + ("" if ok else " (not answering)"))
        self._publish()
        return {
            "woke": True,
            "instance": parked,
            "seconds": waited,
            "ready": ok,
            "reason": reason,
        }

    # -- the external engine (Basalt) --------------------------------------

    def set_basalt_url(self, url: str) -> None:
        """Point the handoff at a Basalt, or empty-string to switch it off."""
        self._basalt_url = url.strip().rstrip("/") or None
        self._record("basalt", self._basalt_url or "handoff off")
        self._publish()

    def _basalt_call(self, path: str, payload: dict | None = None, timeout: float = 15.0) -> bool:
        import httpx

        try:
            res = httpx.post(f"{self._basalt_url}{path}", json=payload or {}, timeout=timeout)
            return res.status_code < 400
        except httpx.HTTPError:
            return False

    def _basalt_loaded_model(self) -> str | None:
        """The model Basalt holds, the way the render scripts find it."""
        import httpx

        try:
            data = httpx.get(f"{self._basalt_url}/v1/models", timeout=3.0).json()
        except (httpx.HTTPError, ValueError):
            return None
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return None
        for m in items:
            if isinstance(m, dict) and (
                m.get("loaded") is True or (m.get("status") or {}).get("value") == "loaded"
            ):
                return m.get("id")
        return items[0].get("id") if len(items) == 1 and isinstance(items[0], dict) else None

    def basalt_pause(self) -> str | None:
        """Free the card for a render, the way the skill's handoff does.

        /sleep keeps weights warm in RAM and is the fast path; a pack too big
        for that — or a Basalt that refuses /sleep — gets fully unloaded.
        Returns what was done ("sleep", "unload") or None if there is no
        Basalt to hand off to, so a host without one pays nothing.
        """
        base = self._basalt_url
        if not base:
            return None
        model = self._basalt_loaded_model()
        mode = (
            "unload"
            if model and any(m in model.lower() for m in HUGE_MODEL_MARKERS)
            else ("sleep" if self._basalt_call("/sleep", timeout=15.0) else "unload")
        )
        if mode == "unload" and not self._basalt_call("/unload", timeout=30.0):
            return None  # neither worked; the render proceeds and says if it dies
        self._basalt_mode, self._basalt_model = mode, model
        self._record("basalt", f"{mode} for a picture")
        return mode

    def basalt_resume(self) -> None:
        """Put the chat model back after the card is free.

        ComfyUI keeps 5–7 GB resident after a render, so the card must be
        freed before the wake — otherwise the wake lands in a half-full card
        and the chat model never comes back, which is exactly how a player
        ends up killing ComfyUI by hand.
        """
        mode = self._basalt_mode
        if not mode or not self._basalt_url:
            return
        self._basalt_mode = None
        self._comfy_free()
        if mode == "sleep":
            self._basalt_call("/wake", timeout=60.0)
        else:
            payload = {"model": self._basalt_model} if self._basalt_model else {}
            self._basalt_call("/load", payload, timeout=180.0)
        self._record("basalt", "woken after the picture")

    def _comfy_free(self) -> None:
        """Ask ComfyUI to unload its models and let the cache go.

        unload_models alone answers 200 and still sits on the allocation,
        which is how a finished render leaves the card holding ten gigs.
        """
        comfy = self._comfy
        if comfy is None:
            return
        try:
            comfy.client()._send(
                "POST", "/free", json={"unload_models": True, "free_memory": True}
            )
        except Exception:  # noqa: BLE001 — freeing is a courtesy, not a gate
            log.debug("comfy free failed", exc_info=True)

    # -- the art side -------------------------------------------------------

    @contextmanager
    def acquire(
        self,
        reason: str = "a picture",
        on_wait: Callable[[str], None] | None = None,
        stop: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Hold the card for one render, under whatever the policy says.

        ``on_wait`` gets the sentence the job should show while it waits; the
        wait is not a bug to hide, it is the player's own turn finishing.
        """
        info: dict[str, Any] = {"waited": 0.0, "parked": None, "policy": self._policy}
        with self._cv:
            self._waiting += 1
        try:
            waited = self._await_turn(reason, on_wait, stop)
        finally:
            with self._cv:
                self._waiting = max(0, self._waiting - 1)
        info["waited"] = waited
        if waited:
            self._record("yield", f"art waited {waited}s for the story turn")
        if self._policy != "coexist":
            info["parked"] = self._park_for_art(reason)
        info["basalt"] = self.basalt_pause()
        with self._cv:
            self._renders += 1
        self._publish()
        try:
            yield info
        finally:
            self.basalt_resume()
            with self._cv:
                self._renders = max(0, self._renders - 1)
                more = self._renders > 0
            # `serialize` reloads as soon as the card is free because a player
            # is waiting on it; `image-first` stays parked through the batch and
            # wakes only when a turn actually asks.
            if self._policy == "serialize" and not more:
                self._resume("the card is free")
            self._publish()

    def _await_turn(
        self,
        reason: str,
        on_wait: Callable[[str], None] | None,
        stop: threading.Event | None,
    ) -> float:
        started = time.monotonic()
        told = False
        deadline = started + TURN_GRACE
        with self._cv:
            while self._turns > 0:
                if stop is not None and stop.is_set():
                    raise Cancelled("stopped before the GPU was free")
                if time.monotonic() > deadline:
                    # A wedged turn must not starve the picture queue forever;
                    # 120 seconds of a stalled generation is a broken turn, not
                    # a player mid-sentence.
                    self._record("impatient", "art stopped waiting: the turn is taking too long")
                    break
                if on_wait and not told:
                    told = True
                    on_wait("a turn is being written")
                self._cv.wait(POLL)
        return round(time.monotonic() - started, 1) if told else 0.0

    # -- the mechanism ------------------------------------------------------

    def _story_instance(self) -> tuple[str | None, str]:
        """Which llama.cpp instance is *the story*, for parking purposes.

        Matched by the port the story task's provider actually points at. With
        nothing configured there is exactly one non-embedding instance on a
        single-model host, and saying so is better than refusing to answer.
        """
        mgr = self._instances
        if mgr is None or not getattr(mgr, "instances", None):
            return None, "no managed llama.cpp instances"
        port = self._story_port()
        plain = [i for i in mgr.instances.values() if not i.embedding]
        if port is not None:
            for inst in plain:
                if inst.port == port:
                    return inst.id, "the port the story task points at"
        if len(plain) == 1:
            return plain[0].id, "the only story model on this host"
        return None, "the story task does not point at a managed instance"

    def _story_port(self) -> int | None:
        factory = getattr(self._state, "session_factory", None)
        gateway = getattr(self._state, "gateway", None)
        if not (factory and gateway):
            return None
        try:
            with factory() as db:
                profile = gateway.resolve_profile(db, "story")
                base = getattr(getattr(profile, "provider", None), "base_url", None)
            return _port_of(base)
        except Exception:  # noqa: BLE001 — an unconfigured server has no port
            return None

    def _park_for_art(self, reason: str) -> str | None:
        mgr = self._instances
        inst_id, why = self._story_instance()
        if not inst_id:
            self._record("park-skipped", f"nothing parked: {why}")
            return None
        with self._cv:
            if self._parked == inst_id:
                return None  # already off the card for art
            self._parked = inst_id
            self._parked_reason = reason
        try:
            mgr.stop(inst_id)
        except Exception as exc:  # noqa: BLE001 — a failed park is reported, not fatal
            with self._cv:
                self._parked = None
                self._parked_reason = None
            self._record("park-failed", f"could not stop {inst_id}: {exc}")
            return None
        self._record("park", f"{inst_id} taken off the card for {reason}")
        self._publish()
        return inst_id

    def _resume(self, reason: str) -> None:
        with self._cv:
            inst_id, self._parked = self._parked, None
            self._parked_reason = None
        if not inst_id:
            return
        ok = self._start_instance(inst_id)
        self._record(
            "resume", f"{inst_id} loading again ({reason})" + ("" if ok else " — start refused")
        )
        self._publish()

    def _start_instance(self, inst_id: str) -> bool:
        """Start it and wait for it to answer. Blocking; call off the loop."""
        mgr = self._instances
        inst = getattr(mgr, "instances", {}).get(inst_id)
        if inst is None:
            return False
        try:
            path = self._state.storage_roots.resolve(inst.model_ref)
            mgr.start(inst_id, path)
        except Exception as exc:  # noqa: BLE001 — reported through the snapshot
            self._record("start-failed", f"could not start {inst_id}: {exc}")
            return False
        started = time.monotonic()
        while time.monotonic() - started < READY_TIMEOUT:
            if self._probe(inst.port):
                return True
            self._sleep(POLL)
        return False

    # -- what the page reads ------------------------------------------------

    def snapshot(self, live: bool = True) -> dict[str, Any]:
        """Gate, models and VRAM in one read, for the admin dashboard (§3.7).

        Never raises. A dashboard that 500s because ComfyUI is off is a
        dashboard that cannot tell you ComfyUI is off.
        """
        with self._cv:
            parked, parked_reason = self._parked, self._parked_reason
            gate = {
                "story_turns": self._turns,
                "renders": self._renders,
                "waiting": self._waiting,
                "parked": parked,
                "parked_reason": parked_reason,
            }
        inst_id, why = self._story_instance()
        mgr = self._instances
        inst = getattr(mgr, "instances", {}).get(inst_id) if inst_id else None
        llm = {
            "instance": inst_id,
            "state": "parked" if parked and inst_id == parked else (inst.state if inst else "none"),
            "model_ref": inst.model_ref if inst else None,
            "why": why,
            "reload_seconds": self._last_reload,
        }
        return {
            "policy": self._policy,
            "policy_note": POLICY_NOTES[self._policy],
            "policies": [{"id": p, "note": POLICY_NOTES[p]} for p in POLICIES],
            "basalt": {"url": self._basalt_url, "handoff": self._basalt_mode},
            "gate": gate,
            "llm": llm,
            "embeddings": self._embeddings(),
            "vram": self._vram(live),
            "recent": list(self._events[-8:]),
        }

    def _embeddings(self) -> dict[str, Any]:
        """The embedder, which no policy is allowed to park.

        Retrieval runs in the middle of a turn. An embedding model stopped "for
        the picture" would not slow a story down, it would silently make it
        forget, so the scheduler reports it as resident and leaves it alone.
        """
        empty = {"resident": False, "instance": None, "state": None}
        mgr = self._instances
        if mgr is None:
            return {**empty, "note": "no managed instances"}
        for inst in mgr.instances.values():
            if inst.embedding:
                return {
                    "resident": inst.state == "ready",
                    "instance": inst.id,
                    "state": inst.state,
                    "note": "never parked by a policy; a parked embedder breaks retrieval mid-story",
                }
        return {**empty, "note": "no embedding instance configured"}

    def _vram(self, live: bool) -> dict[str, Any]:
        """Free and total, from the engine that is closest to the allocation.

        ComfyUI knows what it has left; nvidia-smi knows what the card holds
        even when no engine is running. Whichever answers is named, because
        "4 GB free" from a stopped engine and "4 GB free" from the driver are
        not the same sentence.
        """
        out: dict[str, Any] = {
            "name": None,
            "total_mib": None,
            "free_mib": None,
            "used_mib": None,
            "source": None,
        }
        if self._comfy is not None:
            try:
                status = self._comfy.status()
                devices = status.get("devices") or [] if status.get("connected") else []
                device = max(devices, key=lambda d: d.get("vram_total") or 0) if devices else {}
                if device:
                    out["name"] = device.get("name")
                    out["total_mib"] = _mib(device.get("vram_total"))
                    out["free_mib"] = _mib(device.get("vram_free"))
                    out["source"] = "comfyui"
            except Exception:  # noqa: BLE001 — an offline engine is a fact, not a crash
                pass
        if live and out["free_mib"] is None:
            try:
                from app.setupmod.preflight import probe_gpu

                row = probe_gpu().get("data") or {}
                gpus = row.get("gpus") or []
                if gpus:
                    best = max(gpus, key=lambda g: g.get("memory_total_mib") or 0)
                    out["name"] = best.get("name")
                    out["total_mib"] = _mib(best.get("memory_total_mib"))
                    out["used_mib"] = _mib(best.get("memory_used_mib"))
                    if out["used_mib"] is not None and out["total_mib"]:
                        out["free_mib"] = max(0.0, out["total_mib"] - out["used_mib"])
                    out["source"] = "nvidia-smi" if out["used_mib"] is not None else None
            except Exception:  # noqa: BLE001
                pass
        return out

    # -- the small plumbing -------------------------------------------------

    def _record(self, kind: str, text: str) -> None:
        self._events.append({"at": time.time(), "kind": kind, "text": text})
        del self._events[:-16]
        log.info("gpu %s: %s", kind, text)

    def _publish(self) -> None:
        bus = getattr(self._state, "event_bus", None)
        factory = getattr(self._state, "session_factory", None)
        if not (bus and factory):
            return
        try:
            from app.core.ws import publish_event

            with factory() as db:
                publish_event(db, bus, "gpu.state", self.snapshot(live=False))
        except Exception:  # noqa: BLE001 — a page catches up when it re-reads
            log.debug("gpu state not published", exc_info=True)



def _mib(value: Any) -> float | None:
    """Memory as MiB, from whichever unit whoever answered chose.

    ComfyUI's `/system_stats` reports bytes and nvidia-smi reports MiB, and a
    page that showed both would be a page with two different lies on it. No
    card holds a terabyte, so anything at that size arrived as bytes.
    """
    if not isinstance(value, (int, float)):
        return None
    return round(value / 1048576.0, 1) if value >= 1 << 20 else round(float(value), 1)
