"""ComfyUI, from the outside.

Kai does not draw. It asks a ComfyUI instance to run a graph and hands back the
picture, so this module is the whole conversation with that instance: what it
is, which nodes it actually has, whether a given workflow will run there, a job
onto its queue, and the bytes out of its output folder.

Two decisions are worth arguing with, so they are written down here rather than
buried in a function.

*Validation happens against the instance, not against a spec.* A ComfyUI
workflow is a list of node names, and which names exist depends on which custom
nodes that machine has installed — nothing about the JSON says whether
`IPAdapterAdvanced` will be there tomorrow. `/object_info` is the truth for the
instance we are about to send to, so a workflow is checked against it before it
is queued. An unsupported graph then fails in a request that cost nothing
instead of in a queue slot that costs someone their turn.

*Progress comes from the websocket when it can, and from polling when it
cannot.* ComfyUI pushes step counts on `/ws` and offers nothing equivalent over
REST — `/queue` says which job is running, not how far along it is. Following
that socket means a second connection per job and a reader that can die in the
middle of it, so the socket is treated as an enhancement: when it is up the bar
has real numbers, when it is not the job still finishes and says *queued*,
*drawing*, *done*. Either way what the browser sees is Kai's own event bus,
which the play screen already listens to; nobody's page opens a socket to
ComfyUI.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import httpx

from app.core.errors import ApiError
from app.core.jobs import Cancelled

DEFAULT_BASE_URL = "http://127.0.0.1:8188"

# What we are willing to copy out of ComfyUI's output folder. The media route
# has its own, separate ceiling for what it will put back on the wire; the two
# numbers agree today because a picture bigger than this is not a portrait, but
# they answer different questions and are allowed to drift.
MAX_OUTPUT_BYTES = 32 * 1024 * 1024
MAX_WORKFLOW_NODES = 200
POLL_SECONDS = 0.5
DEFAULT_TIMEOUT = 900.0

UA = {"User-Agent": "kai-story-server"}
_OUTPUT_TYPES = ("output", "input", "temp")


class ComfyError(ApiError):
    """ComfyUI was unreachable, said no, or took too long.

    An `ApiError` rather than a plain exception because the same answer has to
    reach two places intact — an endpoint's JSON body and a job's `error_code` —
    and a mapping layer in between would mostly be a place to lose the code.
    """

    def __init__(
        self,
        code: str,
        message: str,
        http_status: int = 502,
        details: Any | None = None,
    ) -> None:
        super().__init__(code, message, http_status, details)


@dataclass
class Progress:
    """Where a prompt is, as far as anyone can tell.

    `value`/`max` only ever come from the websocket; without it a bar gets a
    state and an elapsed time, which is what ComfyUI's REST API actually knows.
    """

    state: str = "unknown"  # queued | running | done | error | unknown
    value: float | None = None
    max: float | None = None
    stage: str | None = None
    queue_position: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "value": self.value,
            "max": self.max,
            "percent": round(100.0 * self.value / self.max, 1)
            if self.value is not None and self.max
            else None,
            "stage": self.stage,
            "queue_position": self.queue_position,
        }


class Feed(Protocol):
    """A source of ComfyUI websocket messages. Replaceable in tests."""

    def events(self) -> Iterator[dict[str, Any]]: ...

    def close(self) -> None: ...


def _ws_url(base_url: str, client_id: str) -> str:
    scheme, _, rest = base_url.partition("://")
    return f"{'wss' if scheme == 'https' else 'ws'}://{rest}/ws?clientId={client_id}"


class _SocketFeed:
    """ComfyUI's progress websocket as an iterator of decoded messages.

    Reads carry a short timeout so the caller's stop button is noticed between
    messages. A stalled socket is the caller's problem to give up on, not ours
    to spin at.
    """

    def __init__(self, url: str, read_timeout: float = POLL_SECONDS) -> None:
        import websockets.sync.client as ws  # noqa: PLC0415 — optional at import time

        self._conn = ws.connect(url, open_timeout=5.0, read_timeout=read_timeout)
        self._read_timeout = read_timeout

    def events(self) -> Iterator[dict[str, Any]]:
        while True:
            try:
                raw = self._conn.recv(timeout=self._read_timeout)
            except TimeoutError:
                yield {}  # nothing to say this tick; the caller re-checks its clocks
                continue
            if isinstance(raw, (bytes, bytearray)):
                continue  # binary frames are preview images nobody asked for
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                yield msg

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 — closing a dead socket is not news
            pass


def _default_ws_factory(url: str) -> Feed:
    return _SocketFeed(url)


@dataclass
class ComfyEngine:
    """The one ComfyUI install this Kai talks to, and where that is written down.

    Same shape as the llama.cpp manager: the address persists, the connection
    does not. A Kai that boots with ComfyUI switched off comes up and says so,
    rather than failing to start over a picture engine nobody was using.
    """

    persist_path: Path
    base_url: str = DEFAULT_BASE_URL
    # Swapped in tests to hand the engine a transport that talks to a fake
    # ComfyUI; production leaves it None and gets the real client.
    client_factory: Callable[[str], "ComfyClient"] | None = field(default=None, repr=False)
    _client: "ComfyClient | None" = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # How to start ComfyUI ourselves when its address refuses us: a command
    # and the folder it must run in. Persisted, so a reboot does not lose it.
    _autostart: "tuple[list[str], str] | None" = field(default=None, repr=False)
    _launch_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _last_launch: float = field(default=0.0, repr=False)

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.persist_path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        url = raw.get("base_url")
        if isinstance(url, str) and url.strip():
            self.base_url = normalise_url(url)
        auto = raw.get("autostart")
        if isinstance(auto, list) and len(auto) == 2 and isinstance(auto[0], list) and isinstance(auto[1], str):
            self._autostart = (list(auto[0]), auto[1])

    def save(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"base_url": self.base_url}
        if self._autostart is not None:
            payload["autostart"] = [self._autostart[0], self._autostart[1]]
        self.persist_path.write_text(json.dumps(payload, indent=2) + "\n")

    def set_autostart(self, cmd: list[str] | None, cwd: str | None = None) -> None:
        """Remember how to start ComfyUI ourselves, if it is not running.

        Set from the folder a person points Kai at (or from a managed
        install), and kept across reboots: an engine that was off when Kai
        started is still an engine Kai can wake on the first picture.
        """
        with self._lock:
            self._autostart = (list(cmd), cwd or "") if cmd else None
            self.save()

    def _revive(self) -> bool:
        """Start ComfyUI and wait for it to answer. One attempt at a time.

        A status probe and a render both meet the same refused connection,
        so the launch is guarded by time as well as by lock: whoever gets
        there first spawns the process, and the next two minutes of refusals
        are answered by a two-second look instead of a second spawn.
        """
        with self._lock:
            spec = self._autostart
            url = self.base_url
        if spec is None:
            return False
        cmd, cwd = spec
        with self._launch_lock:
            if time.monotonic() - self._last_launch < 120.0:
                try:
                    httpx.get(f"{url}/queue", timeout=2.0)
                    return True
                except httpx.HTTPError:
                    return False
            self._last_launch = time.monotonic()
        log_dir = self.persist_path.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        logf = open(log_dir / "comfy-autostart.log", "ab")  # noqa: SIM115
        subprocess.Popen(
            cmd,
            cwd=cwd or None,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 90.0
        while time.time() < deadline:
            try:
                httpx.get(f"{url}/queue", timeout=2.0)
                return True  # any answer means the server is listening
            except httpx.HTTPError:
                time.sleep(1.0)
        return False

    def set_url(self, url: str) -> str:
        """Point at another instance. The old connection goes with the old URL."""
        with self._lock:
            self.base_url = normalise_url(url)
            if self._client is not None:
                self._client.close()
            self._client = None
            self.save()
        return self.base_url

    def client(self) -> "ComfyClient":
        with self._lock:
            if self._client is None or self._client.base_url != self.base_url:
                if self.client_factory is not None:
                    self._client = self.client_factory(self.base_url)
                else:
                    self._client = ComfyClient(self.base_url, on_down=self._revive)
            return self._client

    def shutdown(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None


def normalise_url(raw: str) -> str:
    """Trim an address into the one form the rest of this module assumes.

    Only http(s) is accepted: an address whose scheme is `file:` would turn
    "fetch the rendered picture" into "read a path on this disk", and the admin
    field is not where anyone should discover that.
    """
    text = str(raw or "").strip().rstrip("/")
    if not text:
        raise ComfyError(
            "comfy_bad_url", "An address is required, like http://127.0.0.1:8188", 400
        )
    scheme, sep, rest = text.partition("://")
    if not sep or scheme not in ("http", "https") or not rest:
        raise ComfyError(
            "comfy_bad_url",
            f"'{raw}' is not an address. Use http://host:port, the way ComfyUI listens.",
            400,
        )
    return f"{scheme}://{rest}"


class ComfyClient:
    """One ComfyUI instance's HTTP API, plus its progress socket."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
        ws_factory: Callable[[str], Feed] | None = None,
        on_down: Callable[[], bool] | None = None,
    ) -> None:
        self.base_url = normalise_url(base_url)
        self.client_id = uuid.uuid4().hex
        self._owns_client = client is None
        self._http = client or httpx.Client(timeout=timeout)
        self._ws_factory = ws_factory
        # Called when the address refuses a connection: the engine starts
        # ComfyUI itself and returns True if it came up, and the request is
        # retried once. Without this, a switched-off engine means a dead
        # picture until someone notices and opens a terminal.
        self._on_down = on_down
        self._info: dict[str, Any] | None = None
        self._info_at = 0.0
        # Held while `wait` runs: node id -> human name, so an `executing` frame
        # can say "KSampler" instead of "5".
        self._stages: dict[str, str] = {}
        self._events: Iterator[dict[str, Any]] = iter(())

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    # -- transport ----------------------------------------------------------

    def _send(self, method: str, path: str, **kw: Any) -> httpx.Response:
        try:
            res = self._http.request(method, f"{self.base_url}{path}", headers=UA, **kw)
        except httpx.ConnectError as exc:
            # The one failure that can be cured from here: the engine is not
            # running. Start it, wait for it to answer, and try once more —
            # a player who pressed "draw" should not also have to press
            # "start ComfyUI".
            if self._on_down is not None and self._on_down():
                try:
                    return self._http.request(method, f"{self.base_url}{path}", headers=UA, **kw)
                except httpx.HTTPError:
                    pass
            raise ComfyError(
                "comfy_unreachable",
                f"No answer from ComfyUI at {self.base_url}. Is it running? ({type(exc).__name__})",
                502,
            ) from exc
        except httpx.HTTPError as exc:
            raise ComfyError(
                "comfy_unreachable",
                f"No answer from ComfyUI at {self.base_url}. Is it running? ({type(exc).__name__})",
                502,
            ) from exc
        return res

    def _json(self, method: str, path: str, **kw: Any) -> Any:
        res = self._send(method, path, **kw)
        if res.status_code >= 400:
            raise ComfyError(
                "comfy_error",
                f"ComfyUI answered {res.status_code} on {path}: {_brief(res)}",
                502 if res.status_code >= 500 else 400,
            )
        try:
            return res.json()
        except ValueError as exc:
            raise ComfyError(
                "comfy_bad_response",
                f"ComfyUI answered {path} with something that is not JSON.",
                502,
            ) from exc

    # -- what is this -------------------------------------------------------

    def status(self, *, refresh: bool = False) -> dict[str, Any]:
        """Everything the admin page needs about the engine, or why it is out."""
        try:
            stats = self._json("GET", "/system_stats")
        except ComfyError as exc:
            return {
                "url": self.base_url,
                "connected": False,
                "version": None,
                "nodes": None,
                "checkpoints": [],
                "devices": [],
                "error": exc.message,
                "error_code": exc.code,
            }
        system = stats.get("system") if isinstance(stats, dict) else None
        devices = stats.get("devices") if isinstance(stats, dict) else None
        checkpoints: list[str] = []
        nodes: int | None = None
        try:
            info = self.object_info(refresh=refresh)
            nodes = len(info)
            checkpoints = self.checkpoints(info)
        except ComfyError:
            pass  # reachable is still the headline; the gap shows as an empty list
        return {
            "url": self.base_url,
            "connected": True,
            "version": (system or {}).get("comfyui_version"),
            "nodes": nodes,
            "checkpoints": checkpoints,
            "devices": [_device(d) for d in (devices or []) if isinstance(d, dict)],
            "error": None,
            "error_code": None,
        }

    def object_info(self, *, refresh: bool = False, ttl: float = 30.0) -> dict[str, Any]:
        """Every node this instance has. Cached: the answer is megabytes."""
        now = time.monotonic()
        if refresh or self._info is None or (now - self._info_at) > ttl:
            info = self._json("GET", "/object_info")
            if not isinstance(info, dict):
                raise ComfyError("comfy_bad_response", "ComfyUI's node list came back malformed.")
            self._info = info
            self._info_at = now
        return self._info

    def node_names(self) -> set[str]:
        return set(self.object_info())

    def checkpoint_names(self) -> list[str]:
        return self.checkpoints(self.object_info())

    @staticmethod
    def checkpoints(info: dict[str, Any]) -> list[str]:
        """Checkpoint files this instance can load, in the order it lists them.

        Read out of the loader node's own combo box rather than from a folder
        listing: that is the list ComfyUI will accept, and it already deals with
        subfolders and with whatever a custom loader adds.
        """
        node = info.get("CheckpointLoaderSimple")
        if not isinstance(node, dict):
            return []
        required = node.get("input")
        required = required.get("required") if isinstance(required, dict) else None
        spec = required.get("ckpt_name") if isinstance(required, dict) else None
        choices = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else spec
        if not isinstance(choices, list):
            return []
        return [str(name) for name in choices if name]

    @staticmethod
    def combo(info: dict[str, Any], loaders: tuple[tuple[str, str], ...]) -> tuple[list[str], str | None]:
        """The file list a loader node offers, and which node it came from.

        Node spellings move between ComfyUI versions and custom nodes replace
        them outright, so a kind is a list of places to look rather than one
        name. Which node answered is reported with the list: when the page says
        an engine has no LoRAs, the person can tell whether that is the folder
        or a loader we do not know the name of yet.
        """
        for node_name, input_name in loaders:
            node = info.get(node_name)
            if not isinstance(node, dict):
                continue
            inputs = node.get("input") if isinstance(node.get("input"), dict) else {}
            # Combos live under `required`; a custom loader that made the input
            # optional puts the same list under `optional`.
            spec = (inputs.get("required") or {}).get(input_name) or (
                inputs.get("optional") or {}
            ).get(input_name)
            choices = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else spec
            if isinstance(choices, list):
                return [str(name) for name in choices if name], node_name
        return [], None

    # -- workflows ----------------------------------------------------------

    def validate(self, workflow: dict[str, Any], *, refresh: bool = False) -> list[str]:
        """Node types this instance does not have, in the order they appear.

        `refresh` is for the one caller that is *asking about the present* —
        someone who installed a node pack a minute ago and wants to know if the
        graph will run now. A render preflight takes the cached answer, because
        that one happens on every picture.
        """
        names = set(self.object_info(refresh=refresh))
        missing = []
        for node_id, node in workflow_items(workflow):
            if node["class_type"] not in names:
                missing.append(f"{node['class_type']} (node {node_id})")
        return missing

    def submit(self, workflow: dict[str, Any]) -> str:
        """Queue a graph and return the id to follow it by."""
        workflow_items(workflow)  # shape check first; it is cheap and it is ours
        res = self._send("POST", "/prompt", json={"prompt": workflow, "client_id": self.client_id})
        if res.status_code == 400:
            raise ComfyError(
                "comfy_rejected",
                f"ComfyUI refused the workflow: {_refusal(res)}",
                400,
                _node_errors(res),
            )
        if res.status_code >= 400:
            raise ComfyError("comfy_error", f"ComfyUI answered {res.status_code}: {_brief(res)}", 502)
        try:
            prompt_id = res.json().get("prompt_id")
        except ValueError as exc:
            raise ComfyError(
                "comfy_bad_response", "ComfyUI did not say which prompt it queued."
            ) from exc
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyError("comfy_bad_response", "ComfyUI queued the job without an id to follow.")
        return prompt_id

    # -- following a job ----------------------------------------------------

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        raw = self._json("GET", f"/history/{prompt_id}")
        entry = raw.get(prompt_id) if isinstance(raw, dict) else None
        return entry if isinstance(entry, dict) else None

    def snapshot(self, prompt_id: str) -> Progress:
        """State from REST alone: what ComfyUI admits it knows."""
        entry = self.history(prompt_id)
        if entry is not None:
            failed, why = _history_error(entry)
            return Progress(state="error" if failed else "done", stage=why)
        queue = self._json("GET", "/queue")
        if not isinstance(queue, dict):
            raise ComfyError("comfy_bad_response", "ComfyUI's queue came back malformed.")
        running = queue.get("queue_running") or []
        pending = queue.get("queue_pending") or []
        if any(_entry_id(item) == prompt_id for item in running):
            return Progress(state="running")
        for index, item in enumerate(pending):
            if _entry_id(item) == prompt_id:
                return Progress(state="queued", queue_position=index + 1)
        # Between submit and the queue noticing, there is nothing to read.
        return Progress(state="queued")

    def wait(
        self,
        prompt_id: str,
        workflow: dict[str, Any] | None = None,
        *,
        on_progress: Callable[[Progress], None] | None = None,
        stop: threading.Event | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> dict[str, Any]:
        """Block until the prompt is over and return its history entry.

        The socket is opened once and dropped on any trouble, after which this
        is a polling loop: a lost progress feed must never become a lost
        picture.
        """
        self._stages = _node_titles(workflow)
        deadline = time.monotonic() + timeout
        feed = self._open_feed()
        known = Progress(state="queued")
        reported: Progress | None = None
        last_poll = 0.0

        def publish(snap: Progress) -> None:
            """Tell whoever is watching, but only about something new."""
            nonlocal reported
            if snap != reported:
                reported = replace(snap)
                if on_progress is not None:
                    on_progress(reported)

        try:
            while True:
                if stop is not None and stop.is_set():
                    self.cancel(prompt_id)
                    raise Cancelled
                if time.monotonic() > deadline:
                    self.cancel(prompt_id)
                    raise ComfyError(
                        "comfy_timeout",
                        f"ComfyUI was still drawing after {int(timeout)}s, so Kai stopped waiting. "
                        "It may still finish in its own queue.",
                        504,
                    )
                tick = time.monotonic()
                if feed is not None:
                    event = self._next_event(prompt_id)
                    if event is not None:
                        kind = event[0]
                        if kind in ("done", "error"):
                            # The numbers a render ended on are the numbers worth
                            # keeping: a job that died at 92% should read 92% and
                            # not a blank.
                            if kind == "error" and event[1]:
                                known.stage = event[1]
                            return self._finish(replace(known, state=kind), prompt_id)
                        if kind == "step":
                            known.value, known.max = event[1], event[2]
                        elif kind == "stage":
                            known.stage = event[1]
                        elif kind == "dead":
                            feed.close()
                            feed = None
                        if known.state == "queued":
                            # A frame about a node means the node is running.
                            known.state = "running"
                        publish(known)
                if feed is not None and time.monotonic() - last_poll < POLL_SECONDS:
                    # The socket is still holding the read, so there is nothing to
                    # ask. Without this every progress frame would drag a /history
                    # and a /queue request along with it.
                    continue
                # REST is the ground truth for whether the job is over; the
                # socket only ever makes the answer finer.
                last_poll = time.monotonic()
                snap = self.snapshot(prompt_id)
                if known.value is not None:
                    # Both are describing the same render, and the socket's
                    # numbers are the finer pair.
                    snap.value, snap.max = known.value, known.max
                if known.stage:
                    snap.stage = known.stage
                known = replace(snap)
                if snap.state in ("done", "error"):
                    return self._finish(snap, prompt_id)
                publish(snap)
                if feed is None:
                    # Nothing is pushing updates, so this is a poll at a human
                    # cadence: quick enough to feel live, slow enough that Kai is
                    # not the reason the engine's log is unreadable. Waiting on
                    # the stop flag rather than the clock is what makes a cancel
                    # land inside a tenth of a second instead of after a sleep.
                    remainder = max(0.0, POLL_SECONDS - (time.monotonic() - tick))
                    (stop.wait if stop is not None else time.sleep)(remainder)
        finally:
            if feed is not None:
                feed.close()

    def _next_event(self, prompt_id: str) -> tuple[Any, ...] | None:
        """Translate one websocket frame into something the loop can report.

        One message per call, which is also one tick: ComfyUI sends frames as it
        works and the read carries a short timeout, so a stop press is answered
        inside it. Frames about somebody else's job, and the chatty ones that
        carry no numbers (`executed`, `status`), come back as nothing rather
        than as a progress update nobody asked for.
        """
        try:
            msg = next(self._events)
        except StopIteration:
            return ("dead",)
        except Exception:  # noqa: BLE001 — a dead feed degrades, it never fails the job
            return ("dead",)
        data = msg.get("data")
        if not isinstance(data, dict):
            return None
        if data.get("prompt_id") not in (None, prompt_id):
            return None
        kind = msg.get("type")
        if kind == "progress":
            top, step = data.get("max"), data.get("value")
            if not isinstance(top, (int, float)) or not top:
                return None
            if not isinstance(step, (int, float)):
                return None
            return ("step", float(step), float(top))
        if kind == "executing":
            node = data.get("node")
            if node is None:
                return ("done",)
            return ("stage", self._stages.get(str(node)))
        if kind == "execution_success":
            return ("done",)
        if kind in ("execution_error", "execution_interrupted"):
            return ("error", _error_brief(data) or "the graph stopped")
        return None

    def _finish(self, snap: Progress, prompt_id: str) -> dict[str, Any]:
        entry = self.history(prompt_id)
        if entry is None:
            raise ComfyError(
                "comfy_no_output", "ComfyUI says the picture is finished but has no record of it."
            )
        failed, why = _history_error(entry)
        if failed:
            raise ComfyError("comfy_failed", f"ComfyUI could not draw it: {why}", 502)
        if snap.state == "error":
            raise ComfyError("comfy_failed", f"ComfyUI could not draw it: {snap.stage}", 502)
        if not outputs_of(entry):
            raise ComfyError(
                "comfy_no_output",
                "ComfyUI finished without producing a picture — a workflow has to end "
                "in a Save Image node.",
            )
        return entry

    def _open_feed(self) -> Feed | None:
        """Connect to the progress socket, or return None and carry on.

        Every failure lands the same way, because this is a nicety: a Kai behind
        a proxy that eats websockets still draws pictures, just without a
        percentage to show.
        """
        factory = self._ws_factory or _default_ws_factory
        try:
            feed = factory(_ws_url(self.base_url, self.client_id))
            self._events = feed.events()
            return feed
        except Exception:  # noqa: BLE001 — progress is optional, the picture is not
            return None

    # -- outputs ------------------------------------------------------------

    def outputs(self, prompt_id: str) -> list[dict[str, Any]]:
        entry = self.history(prompt_id)
        if entry is None:
            raise ComfyError("comfy_no_output", "ComfyUI has no finished picture for that job.")
        return outputs_of(entry)

    def fetch(self, item: dict[str, Any]) -> bytes:
        """Pull one rendered file out of ComfyUI's output folder."""
        filename = str(item.get("filename") or "")
        if not filename:
            raise ComfyError("comfy_no_output", "ComfyUI listed a picture with no name.")
        kind = str(item.get("type") or "output")
        res = self._send(
            "GET",
            "/view",
            params={
                "filename": filename,
                "subfolder": str(item.get("subfolder") or ""),
                # Only ever ask for one of the three folders ComfyUI knows; a
                # workflow that invented a fourth gets the default rather than
                # a path we did not mean to request.
                "type": kind if kind in _OUTPUT_TYPES else "output",
            },
        )
        if res.status_code >= 400:
            raise ComfyError(
                "comfy_no_output",
                f"ComfyUI would not hand over {filename} (HTTP {res.status_code}).",
                502,
            )
        data = res.content
        if len(data) > MAX_OUTPUT_BYTES:
            raise ComfyError(
                "image_too_large",
                f"{filename} is {len(data) // 1048576} MB, past the "
                f"{MAX_OUTPUT_BYTES // 1048576} MB Kai copies out of an engine.",
                502,
            )
        if not data:
            raise ComfyError("comfy_no_output", f"ComfyUI handed back nothing for {filename}.")
        return data

    # -- stopping -----------------------------------------------------------

    def cancel(self, prompt_id: str) -> None:
        """Best effort: pull it from the queue, then interrupt the running one.

        Neither call may raise. A stop that reports failure would leave the job
        marked as still running when the real problem is that we could not reach
        the engine, which is a worse answer than "we tried".
        """
        try:
            queue = self._json("GET", "/queue")
            for item in (queue or {}).get("queue_pending") or []:
                if _entry_id(item) == prompt_id:
                    number = item[0] if isinstance(item, list) and item else None
                    if isinstance(number, int):
                        self._send("POST", "/queue", json={"delete": [number]})
                    break
        except Exception:  # noqa: BLE001
            pass
        try:
            self._send("POST", "/interrupt", json={"prompt_id": prompt_id})
        except Exception:  # noqa: BLE001
            pass


def workflow_items(workflow: Any) -> list[tuple[str, dict[str, Any]]]:
    """Normalised (node_id, node) pairs, with the shape rules in one place.

    Kai builds workflows and can import them, so the shape is checked here
    rather than trusted: a graph is a bag of nodes, and a bag that turns out to
    be a string should fail now instead of twelve layers down inside httpx.
    """
    if not isinstance(workflow, dict) or not workflow:
        raise ComfyError("comfy_bad_workflow", "A workflow has to be a non-empty graph.", 400)
    if len(workflow) > MAX_WORKFLOW_NODES:
        raise ComfyError(
            "comfy_bad_workflow",
            f"{len(workflow)} nodes is past the {MAX_WORKFLOW_NODES} Kai will queue.",
            400,
        )
    items: list[tuple[str, dict[str, Any]]] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            raise ComfyError("comfy_bad_workflow", f"Node '{node_id}' is not a node.", 400)
        class_type = node.get("class_type")
        if not isinstance(class_type, str) or not class_type:
            raise ComfyError("comfy_bad_workflow", f"Node '{node_id}' does not name a node type.", 400)
        if not isinstance(node.get("inputs", {}), dict):
            raise ComfyError("comfy_bad_workflow", f"Node '{node_id}' has malformed inputs.", 400)
        items.append((str(node_id), node))
    return items


def outputs_of(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The pictures a finished history entry produced."""
    found: list[dict[str, Any]] = []
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return found
    for node in outputs.values():
        if not isinstance(node, dict):
            continue
        for image in node.get("images") or []:
            if isinstance(image, dict) and image.get("filename"):
                found.append(image)
    return found


def _node_titles(workflow: Any) -> dict[str, str]:
    titles: dict[str, str] = {}
    if isinstance(workflow, dict):
        for node_id, node in workflow.items():
            if not isinstance(node, dict):
                continue
            meta = node.get("_meta")
            title = meta.get("title") if isinstance(meta, dict) else None
            titles[str(node_id)] = str(title or node.get("class_type") or node_id)
    return titles


def _entry_id(item: Any) -> str | None:
    if isinstance(item, list) and len(item) > 1 and isinstance(item[1], str):
        return item[1]
    return None


def _history_error(entry: dict[str, Any]) -> tuple[bool, str | None]:
    status = entry.get("status")
    if not isinstance(status, dict):
        return False, None
    if status.get("status_str") == "error":
        return True, _status_brief(status)
    return False, None


def _status_brief(status: dict[str, Any]) -> str:
    for item in status.get("messages") or []:
        payload = item[1] if isinstance(item, list) and len(item) > 1 else item
        brief = _error_brief(payload)
        if brief:
            return brief
    return "ComfyUI reported an error without saying why"


def _error_brief(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    for key in ("exception_message", "message", "reason"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:400]
    return None


def _brief(res: httpx.Response) -> str:
    text = (res.text or "").strip().replace("\n", " ")
    return text[:200] or "no body"


def _refusal(res: httpx.Response) -> str:
    try:
        body = res.json()
    except ValueError:
        return _brief(res)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return _error_brief(error) or _brief(res)
    return _brief(res)


def _node_errors(res: httpx.Response) -> Any | None:
    try:
        body = res.json()
    except ValueError:
        return None
    errors = body.get("node_errors") if isinstance(body, dict) else None
    return errors or None


def _device(d: dict[str, Any]) -> dict[str, Any]:
    total = d.get("vram_total")
    free = d.get("vram_free")
    return {
        "name": str(d.get("name") or d.get("type") or "device"),
        "type": d.get("type"),
        "vram_total": total if isinstance(total, (int, float)) else None,
        "vram_free": free if isinstance(free, (int, float)) else None,
    }
