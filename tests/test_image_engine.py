"""ComfyUI seen from inside Kai, against a fake that answers literally.

A picture engine is a second product running on someone's machine, so every
test here is about what Kai does with what it says: an engine that is off, a
graph it cannot run, a queue that takes a minute, a render that dies with
"CUDA out of memory", a socket that stops. Each of those has a different answer
for the person watching, and the difference is the thing under test — not
whether ComfyUI can draw.

The fake is deliberately unhelpful about shapes. `/queue` really is a list of
lists whose second element is the prompt id, `/history` really is keyed by
prompt id, and the checkpoint list really is a combo box wrapped in a second
list. A fake that smoothed those into something nicer would let Kai's parsing
pass while the real engine left it reading `None`.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.images import jobs as image_jobs
from app.io_adapters import png
from app.runtime.comfyui import ComfyClient

PICTURE = png.blank_png("engine", size=6)

STOCK_NODES = [
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
]


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


@pytest.fixture()
def as_player(admin):
    """Somebody else on the same server, with their own login."""
    res = admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": "viewer", "password": "passw0rld2", "role": "player"},
    )
    assert res.status_code == 201, res.text
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "viewer", "password": "passw0rld2", "issue_token": True},
        )
        assert login.status_code == 200, login.text
        player.token = login.json()["access_token"]  # type: ignore[attr-defined]
        yield player


class FakeFeed:
    """A websocket that says its piece and then ends, like a real one eventually does."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.closed = False

    def events(self):
        for message in self.messages:
            yield message

    def close(self):
        self.closed = True


class FakeComfy:
    def __init__(self):
        self.version = "0.47.0"
        self.checkpoints = ["anime.safetensors"]
        self.nodes = list(STOCK_NODES)
        self.running_polls = 1  # how many looks still show the job in flight
        self.reject = None  # a 400 body for /prompt
        self.status_str = "success"
        self.error_message = None
        self.picture = PICTURE
        self.view_status = 200
        self.ws_messages = []
        self.ws_error = None
        self.submitted = []
        self.interrupted = []
        self.deleted = []
        self.prompt_ids = 0
        self.polls = 0
        self.pid = None
        self.transport = httpx.MockTransport(self.handle)

    # -- the wiring Kai is handed -------------------------------------------

    def client_factory(self, base_url):
        return ComfyClient(
            base_url,
            client=httpx.Client(transport=self.transport),
            ws_factory=self.make_feed,
        )

    def make_feed(self, url):
        if self.ws_error is not None:
            raise self.ws_error
        return FakeFeed(self.ws_messages)

    # -- the server ---------------------------------------------------------

    @staticmethod
    def _json(payload, status=200):
        return httpx.Response(status, json=payload)

    def handle(self, request):  # noqa: C901 — a route table, not logic
        path = request.url.path
        if path == "/system_stats":
            return self._json(
                {
                    "system": {"comfyui_version": self.version, "os": "posix"},
                    "devices": [
                        {
                            "name": "cuda:0 Mock",
                            "type": "cuda",
                            "vram_total": 12_000_000_000,
                            "vram_free": 9_000_000_000,
                        }
                    ],
                }
            )
        if path == "/object_info":
            info = {name: {"name": name, "input": {"required": {}}} for name in self.nodes}
            loader = info.get("CheckpointLoaderSimple")
            if loader is not None:
                loader["input"]["required"]["ckpt_name"] = [list(self.checkpoints), {}]
            return self._json(info)
        if path == "/prompt" and request.method == "POST":
            body = json.loads(request.content)
            if self.reject is not None:
                return httpx.Response(400, json=self.reject)
            self.submitted.append(body["prompt"])
            assert body.get("client_id"), "the queue needs a client id to send progress to"
            self.prompt_ids += 1
            self.pid = f"prompt-{self.prompt_ids}"
            self.polls = 0
            return self._json({"prompt_id": self.pid, "number": self.prompt_ids, "node_errors": {}})
        if path.startswith("/history/"):
            self.polls += 1
            if self.pid is None or self.polls <= self.running_polls:
                return self._json({})
            return self._json({self.pid: self._entry()})
        if path == "/queue":
            if request.method == "POST":
                self.deleted.append(json.loads(request.content))
                return self._json({})
            if self.pid is not None and self.polls <= self.running_polls:
                return self._json(
                    {"queue_running": [[self.prompt_ids, self.pid, {}, {}, []]], "queue_pending": []}
                )
            return self._json({"queue_running": [], "queue_pending": []})
        if path == "/view":
            if self.view_status != 200:
                return httpx.Response(self.view_status, text="that file is gone")
            return httpx.Response(200, content=self.picture, headers={"content-type": "image/png"})
        if path == "/interrupt":
            self.interrupted.append(json.loads(request.content))
            return self._json({})
        return self._json({"error": f"fake ComfyUI has no {path}"}, 404)

    def _entry(self):
        status = {"status_str": self.status_str, "completed": self.status_str == "success"}
        if self.error_message:
            status["messages"] = [["execution_error", {"exception_message": self.error_message}]]
        if self.status_str != "success":
            return {"outputs": {}, "status": status}
        return {
            "outputs": {
                "7": {"images": [{"filename": "kai_00001.png", "subfolder": "", "type": "output"}]}
            },
            "status": status,
        }


@pytest.fixture()
def comfy(admin):
    fake = FakeComfy()
    engine = admin.app.state.comfy
    engine.client_factory = fake.client_factory
    engine.set_url("http://comfy.test")
    return fake


def wait_job(c, job_id, want=("complete", "failed", "cancelled"), timeout=30.0):
    deadline = time.time() + timeout
    job = None
    while time.time() < deadline:
        res = c.get(f"/api/v1/images/jobs/{job_id}", headers=h(c))
        assert res.status_code == 200, res.text
        job = res.json()["job"]
        if job["status"] in want:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job never settled: {job}")


def generate(c, **body):
    res = c.post("/api/v1/images/generate", headers=h(c), json=body)
    return res


# -- the engine as a thing on the network ------------------------------------


def test_the_admin_sees_which_engine_answers(admin, comfy):
    res = admin.get("/api/v1/images/engine", headers=h(admin))
    assert res.status_code == 200
    status = res.json()
    assert status["connected"] is True
    assert status["version"] == "0.47.0"
    assert status["checkpoints"] == ["anime.safetensors"]
    assert status["devices"][0]["vram_total"] == 12_000_000_000


def test_an_address_that_is_not_an_address_is_refused_as_text(admin, comfy):
    res = admin.put("/api/v1/images/engine", headers=h(admin), json={"base_url": "file:///etc"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "comfy_bad_url"
    assert admin.app.state.comfy.base_url == "http://comfy.test"


def test_a_new_address_is_answered_by_trying_it(admin, comfy):
    res = admin.put("/api/v1/images/engine", headers=h(admin), json={"base_url": "http://gpu-box:8188/"})
    assert res.status_code == 200
    assert res.json()["url"] == "http://gpu-box:8188"
    assert res.json()["connected"] is True


def test_an_engine_that_is_switched_off_is_reported_not_raised(admin):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    admin.app.state.comfy.client_factory = lambda base_url: ComfyClient(
        base_url, client=httpx.Client(transport=httpx.MockTransport(refuse)), ws_factory=None
    )
    res = admin.get("/api/v1/images/engine", headers=h(admin))
    assert res.status_code == 200, "a page about an offline engine is not a page that failed to load"
    body = res.json()
    assert body["connected"] is False
    assert body["error_code"] == "comfy_unreachable"
    assert "running" in body["error"].lower()


def test_generating_against_an_off_engine_says_so_immediately(admin):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    admin.app.state.comfy.client_factory = lambda base_url: ComfyClient(
        base_url, client=httpx.Client(transport=httpx.MockTransport(refuse)), ws_factory=None
    )
    res = generate(admin, prompt="a lighthouse at dusk")
    assert res.status_code == 502
    assert res.json()["error"]["code"] == "comfy_unreachable"
    assert admin.get("/api/v1/images/jobs", headers=h(admin)).json()["jobs"] == []


def test_a_player_can_draw_but_cannot_move_the_engine(admin, as_player, comfy):
    res = as_player.put(
        "/api/v1/images/engine", headers=h(as_player), json={"base_url": "http://somewhere-else:8188"}
    )
    assert res.status_code == 403
    assert admin.app.state.comfy.base_url == "http://comfy.test"
    assert as_player.get("/api/v1/images/engine", headers=h(as_player)).status_code == 200
    assert (
        as_player.post(
            "/api/v1/images/workflow/validate", headers=h(as_player), json={"workflow": {}}
        ).status_code
        == 403
    )


def test_the_picker_offers_styles_shapes_and_this_engines_checkpoints(admin, comfy):
    body = admin.get("/api/v1/images/presets", headers=h(admin)).json()
    assert {style["id"] for style in body["styles"]} >= {"anime", "painting"}
    cover = next(shape for shape in body["shapes"] if shape["id"] == "cover")
    assert cover["width"] > cover["height"], "a cover is a strip"
    assert body["checkpoints"] == ["anime.safetensors"]


# -- drawing ------------------------------------------------------------------


def test_a_request_comes_back_as_a_job_and_then_a_picture(admin, comfy):
    res = generate(admin, prompt="a fox in the rain", shape="portrait")
    assert res.status_code == 202, res.text
    job = res.json()["job"]
    assert job["status"] == "running"
    assert job["seed"] is not None, "Kai picks a seed so two asks are two pictures"

    done = wait_job(admin, job["id"])
    assert done["status"] == "complete", done
    assert done["media_ref"].startswith("data:media/generated/")

    served = admin.get("/api/v1/media", headers=h(admin), params={"ref": done["media_ref"]})
    assert served.status_code == 200, served.text
    assert served.headers["content-type"] == "image/png"
    assert served.content == PICTURE


def test_the_picture_lives_in_kai_storage_not_in_the_engine_folder(admin, comfy):
    done = wait_job(admin, generate(admin, prompt="a wet market at dawn").json()["job"]["id"])
    stored = admin.app.state.storage_roots.resolve(done["media_ref"])
    assert stored.is_file(), done["media_ref"]
    assert stored.read_bytes() == PICTURE
    comfy.picture = b""  # the engine's copy is irrelevant once the bytes are ours
    assert admin.app.state.storage_roots.resolve(done["media_ref"]).read_bytes() == PICTURE


def test_the_graph_sent_to_the_engine_is_the_one_kai_built(admin, comfy):
    done = wait_job(
        admin,
        generate(
            admin, prompt="a fox in the rain", style="painting", shape="cover", steps=8, seed=42
        ).json()["job"]["id"],
    )
    assert done["status"] == "complete"
    graph = comfy.submitted[0]
    assert {node["class_type"] for node in graph.values()} == set(STOCK_NODES)
    assert graph["1"]["inputs"]["ckpt_name"] == "anime.safetensors"
    assert graph["2"]["inputs"]["text"] == "a fox in the rain, concept art, matte painting, textured brushwork, dramatic lighting"
    assert "extra fingers" in graph["3"]["inputs"]["text"], "the negative is what kills the hands"
    assert "photorealistic" not in graph["3"]["inputs"]["text"]
    assert graph["4"]["inputs"]["width"] == 1216 and graph["4"]["inputs"]["height"] == 704
    assert graph["5"]["inputs"]["seed"] == 42
    assert graph["5"]["inputs"]["steps"] == 8
    assert graph["5"]["inputs"]["positive"] == ["2", 0]
    assert graph["7"]["inputs"]["filename_prefix"] == "kai/art"


def test_the_same_slot_twice_is_one_render(admin, comfy):
    story_id = _story(admin, "Harbour")
    subject = {"slot": "cover", "story_id": story_id}
    first = generate(admin, prompt="a harbour in fog", subject=subject)
    second = generate(admin, prompt="a harbour in fog", subject=subject)
    assert first.json()["job"]["id"] == second.json()["job"]["id"]
    wait_job(admin, first.json()["job"]["id"])
    assert len(comfy.submitted) == 1, "a double click is not two renders"


def test_a_second_free_form_ask_is_a_second_picture(admin, comfy):
    first = generate(admin, prompt="a harbour in fog")
    second = generate(admin, prompt="a harbour in fog")
    assert first.json()["job"]["id"] != second.json()["job"]["id"]


def test_progress_arrives_as_a_percentage_and_a_stage(admin, comfy):
    comfy.ws_messages = [
        {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}}},
        {"type": "executing", "data": {"node": "5", "prompt_id": "prompt-1"}},
        {"type": "progress", "data": {"value": 5, "max": 20, "prompt_id": "prompt-1"}},
        {"type": "progress", "data": {"value": 19, "max": 20, "prompt_id": "prompt-1"}},
    ]
    job_id = generate(admin, prompt="a bridge at night").json()["job"]["id"]
    done = wait_job(admin, job_id)
    assert done["status"] == "complete"
    assert done["progress"]["percent"] == 95.0
    assert done["progress"]["stage"] == "Sampling", "node 5 has a name a person can read"


def test_progress_survives_a_socket_that_stops_talking(admin, comfy):
    comfy.ws_messages = [{"type": "progress", "data": {"value": 1, "max": 4, "prompt_id": "prompt-1"}}]
    done = wait_job(admin, generate(admin, prompt="a candle in a window").json()["job"]["id"])
    assert done["status"] == "complete", "a dead progress feed must never lose the picture"
    assert done["progress"]["percent"] == 25.0


def test_no_socket_at_all_still_draws(admin, comfy):
    comfy.ws_error = ConnectionError("proxy ate it")
    comfy.running_polls = 2
    done = wait_job(admin, generate(admin, prompt="snow on a roof").json()["job"]["id"])
    assert done["status"] == "complete"
    assert done["progress"].get("percent") is None, "no numbers, but not a lie about numbers"


# -- the answers that come back before anything is spent ----------------------


def test_a_node_this_engine_lacks_is_answered_before_queueing(admin, comfy):
    comfy.nodes.remove("KSampler")
    res = generate(admin, prompt="a fox in the rain")
    assert res.status_code == 409
    body = res.json()["error"]
    assert body["code"] == "comfy_unknown_nodes"
    assert "KSampler" in body["message"]
    assert comfy.submitted == []


def test_an_engine_with_no_checkpoint_says_what_to_do_about_it(admin, comfy):
    comfy.checkpoints = []
    res = generate(admin, prompt="a fox in the rain")
    assert res.status_code == 409
    body = res.json()["error"]
    assert body["code"] == "comfy_no_checkpoint"
    assert "safetensors" in body["message"]
    assert comfy.submitted == []


def test_a_checkpoint_that_is_not_there_lists_the_ones_that_are(admin, comfy):
    comfy.checkpoints = ["anime.safetensors", "other.safetensors"]
    res = generate(admin, prompt="a fox", checkpoint="my_dream_model.safetensors")
    assert res.status_code == 400
    body = res.json()["error"]
    assert body["code"] == "unknown_checkpoint"
    assert "other.safetensors" in body["message"]
    assert comfy.submitted == []


def test_a_prompt_that_is_only_spaces_is_not_a_picture(admin, comfy):
    res = generate(admin, prompt="   ")
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "prompt_required"
    assert comfy.submitted == []


def test_odd_sizes_become_ones_the_model_can_actually_draw(admin, comfy):
    done = wait_job(
        admin,
        generate(admin, prompt="a stairwell", width=500, height=333).json()["job"]["id"],
    )
    graph = comfy.submitted[0]
    assert (graph["4"]["inputs"]["width"], graph["4"]["inputs"]["height"]) == (496, 328)
    assert done["status"] == "complete"


@pytest.mark.parametrize(
    "raw",
    [
        "../../home/whoever/whatever",
        "kai/../../etc/passwd",  # the dangerous shape: not at either end
        "/etc/passwd",
        "....//kai",
        "kai//nested//folder",  # a subfolder is allowed and is the point
    ],
)
def test_a_prefix_cannot_walk_out_of_the_engines_output_folder(admin, comfy, raw):
    job_id = generate(admin, prompt="a fox", prefix=raw).json()["job"]["id"]
    wait_job(admin, job_id)
    prefix = comfy.submitted[-1]["7"]["inputs"]["filename_prefix"]
    assert ".." not in prefix, f"'{raw}' became '{prefix}'"
    assert not prefix.startswith("/"), f"'{raw}' became an absolute path"
    assert prefix.strip("/."), f"'{raw}' tidied away to nothing"


def test_a_prompt_over_the_limit_is_answered_before_the_engine_sees_it():
    from app.core.errors import ApiError
    from app.images.workflows import ArtRequest

    with pytest.raises(ApiError) as caught:
        ArtRequest(prompt="fox " * 1500)
    assert caught.value.code == "prompt_too_long"


def test_an_unknown_style_is_answered_with_the_list(admin, comfy):
    res = generate(admin, prompt="a fox", style="vaporwave-core")
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "unknown_style"


# -- what the engine says later ------------------------------------------------


def test_a_refusal_at_the_queue_becomes_a_failed_job_with_its_reason(admin, comfy):
    comfy.reject = {
        "error": {"type": "invalid_prompt", "message": "No KSampler output named samples"},
        "node_errors": {"5": {"errors": [{"message": "bad link"}]}},
    }
    job_id = generate(admin, prompt="a fox in the rain").json()["job"]["id"]
    done = wait_job(admin, job_id, want=("complete", "failed", "cancelled"))
    assert done["status"] == "failed"
    assert done["error_code"] == "comfy_rejected"
    assert "No KSampler output" in done["error"], "the engine's own words, not just a status"


def test_a_render_that_dies_midway_reports_the_engines_reason(admin, comfy):
    comfy.status_str = "error"
    comfy.error_message = "CUDA out of memory. Tried to allocate 2.00 GiB"
    done = wait_job(admin, generate(admin, prompt="a very large castle").json()["job"]["id"])
    assert done["status"] == "failed"
    assert done["error_code"] == "comfy_failed"
    assert "out of memory" in done["error"]


def test_a_finished_job_that_produced_no_picture_says_so(admin, comfy):
    original = FakeComfy._entry

    def silent(self):
        entry = original(self)
        entry["outputs"] = {}
        return entry

    comfy._entry = lambda: silent(comfy)  # noqa: SLF001 — the fake, not the product
    done = wait_job(admin, generate(admin, prompt="a fox in the rain").json()["job"]["id"])
    assert done["status"] == "failed"
    assert done["error_code"] == "comfy_no_output"


def test_an_output_the_engine_will_not_hando_over_is_reported(admin, comfy):
    comfy.view_status = 404
    done = wait_job(admin, generate(admin, prompt="a fox in the rain").json()["job"]["id"])
    assert done["status"] == "failed"
    assert done["error_code"] == "comfy_no_output"
    assert "kai_00001.png" in done["error"]


def test_a_picture_too_big_to_store_is_refused_rather_than_streamed(admin, comfy):
    comfy.picture = png.blank_png("huge", size=6) + b" " * (33 * 1024 * 1024)
    done = wait_job(admin, generate(admin, prompt="a fox in the rain").json()["job"]["id"])
    assert done["status"] == "failed"
    assert done["error_code"] == "image_too_large"


def test_stopping_a_render_stops_waiting_and_tells_the_engine(admin, comfy):
    comfy.running_polls = 10_000
    job_id = generate(admin, prompt="an enormous battle scene").json()["job"]["id"]
    deadline = time.time() + 5
    while time.time() < deadline and comfy.pid is None:
        time.sleep(0.01)
    assert comfy.pid is not None, "the fake never saw the job"

    res = admin.post(f"/api/v1/images/jobs/{job_id}/cancel", headers=h(admin))
    assert res.status_code == 200
    done = wait_job(admin, job_id, want=("cancelled",))
    assert done["status"] == "cancelled"
    assert {"prompt_id": comfy.pid} in comfy.interrupted


def test_a_render_that_never_ends_stops_being_waited_on(admin, comfy):
    """The one guard that keeps a stuck engine from holding a thread forever."""
    from app.images.workflows import ArtRequest, build
    from app.runtime.comfyui import ComfyError

    comfy.running_polls = 10_000
    client = admin.app.state.comfy.client()
    prompt_id = client.submit(build(ArtRequest(prompt="a picture forever"), "anime.safetensors"))
    with pytest.raises(ComfyError) as caught:
        client.wait(prompt_id, timeout=0.6)
    assert caught.value.code == "comfy_timeout"
    assert comfy.interrupted == [{"prompt_id": prompt_id}]


def test_a_step_counter_does_not_become_a_page_redraw():
    from types import SimpleNamespace

    from app.images.jobs import ImageJob, _reporter
    from app.runtime.comfyui import Progress

    published: list = []
    registry = SimpleNamespace(publish=lambda job: published.append(job.progress.get("percent")))
    job = ImageJob(id="art-tick", prompt="a ticking clock")
    report = _reporter(registry, job)
    for step in range(1, 101):
        report(Progress(state="running", value=step, max=100, stage="Sampling"))
    assert job.progress["percent"] == 100.0, "the job keeps the exact number"
    assert published[0] == 1.0 and published[-1] >= 95.0, "it never stalls short of the end"
    assert len(published) <= 25, f"100 frames became {len(published)} redraws: {published}"


def test_a_job_that_never_existed_is_answered_plainly(admin, comfy):
    res = admin.get("/api/v1/images/jobs/art-nope", headers=h(admin))
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "job_not_found"


def test_the_job_list_carries_what_a_page_needs(admin, comfy):
    job_id = generate(admin, prompt="a market street", shape="square").json()["job"]["id"]
    wait_job(admin, job_id)
    jobs = admin.get("/api/v1/images/jobs", headers=h(admin)).json()["jobs"]
    assert [job["id"] for job in jobs] == [job_id]
    job = jobs[0]
    assert job["prompt"] == "a market street"
    assert job["width"] == job["height"] == 1024
    assert job["elapsed"] >= 0


# -- subjects and imported graphs ---------------------------------------------


def test_a_picture_for_someone_elses_story_is_not_yours(admin, as_player, comfy):
    story = admin.post(
        "/api/v1/stories", headers=h(admin), json={"title": "The Quiet Pier", "premise": "fog"}
    )
    story_id = story.json()["story"]["id"]
    res = generate(as_player, prompt="a pier", subject={"slot": "cover", "story_id": story_id})
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "not_your_story"
    assert comfy.submitted == []


def test_a_subject_kai_does_not_know_about_is_refused(admin, comfy):
    res = generate(admin, prompt="a fox", subject={"slot": "poster"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "bad_subject"
    res = generate(admin, prompt="a fox", subject={"slot": "cover", "cursed_by": "someone"})
    assert res.status_code == 400
    assert "cursed_by" in res.json()["error"]["message"]


def test_a_brought_graph_is_checked_against_this_engine_without_queueing(admin, comfy):
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "anime.safetensors"}},
        "2": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "x"}},
    }
    res = admin.post("/api/v1/images/workflow/validate", headers=h(admin), json={"workflow": graph})
    assert res.status_code == 200
    body = res.json()
    assert body["usable"] is False
    assert any("ControlNetLoader" in name for name in body["missing"])
    assert comfy.submitted == []

    comfy.nodes.append("ControlNetLoader")
    # A node pack installed a minute ago is why this endpoint asks again instead
    # of trusting the cached node list the render preflight is happy with.
    body = admin.post(
        "/api/v1/images/workflow/validate", headers=h(admin), json={"workflow": graph}
    ).json()
    assert body == {"nodes": 2, "missing": [], "usable": True}


def test_an_interface_export_is_refused_with_instructions(admin, comfy):
    res = admin.post(
        "/api/v1/images/workflow/validate",
        headers=h(admin),
        json={"workflow": {"nodes": [], "links": [], "version": 0.4}},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "ui_workflow_not_supported"
    assert "API Format" in res.json()["error"]["message"]


def test_a_graph_of_two_hundred_nodes_is_not_a_picture(admin, comfy):
    huge = {
        str(index): {"class_type": "CheckpointLoaderSimple", "inputs": {}}
        for index in range(201)
    }
    res = admin.post("/api/v1/images/workflow/validate", headers=h(admin), json={"workflow": huge})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "comfy_bad_workflow"


# -- where a finished picture goes -------------------------------------------


def _story(c, title="The Quiet Pier"):
    res = c.post("/api/v1/stories", headers=h(c), json={"title": title, "premise": "fog"})
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


def _job_id(res):
    assert res.status_code == 202, res.text
    return res.json()["job"]["id"]


def test_a_cover_lands_on_the_story_that_asked_for_it(admin, comfy):
    story_id = _story(admin)
    job = wait_job(
        admin,
        _job_id(generate(admin, prompt="a pier in fog", subject={"slot": "cover", "story_id": story_id})),
    )
    assert job["media_ref"], job["error"]
    assert "cover" in job["attached"]
    story = admin.get(f"/api/v1/stories/{story_id}", headers=h(admin)).json()["story"]
    assert story["cover_image"] == job["media_ref"]
    events = admin.get("/api/v1/events?after_seq=0", headers=h(admin)).json()["items"]
    attach = [e for e in events if e["type"] == "art.attach"]
    assert attach and attach[-1]["payload"]["story_id"] == story_id


def test_a_scene_picture_lands_on_the_scene_it_was_drawn_for(admin, comfy):
    story_id = _story(admin, "Pipes")
    opened = admin.post(
        f"/api/v1/stories/{story_id}/scenes",
        headers=h(admin),
        json={"title": "Boiler room", "location": "under the pier"},
    )
    assert opened.status_code == 201, opened.text
    scene_id = opened.json()["scene"]["id"]
    job = wait_job(
        admin,
        _job_id(
            generate(
                admin,
                prompt="pipes and steam",
                subject={"slot": "scene", "story_id": story_id, "scene_id": scene_id},
            )
        ),
    )
    assert job["media_ref"], job["error"]
    outline = admin.get(f"/api/v1/stories/{story_id}/outline", headers=h(admin)).json()
    filled = [
        scene["background_ref"]
        for chapter in outline["chapters"]
        for scene in chapter["scenes"]
        if scene["id"] == scene_id
    ]
    assert filled == [job["media_ref"]]


def test_a_portrait_lands_on_the_character_it_was_drawn_for(admin, comfy):
    made = admin.post("/api/v1/characters", headers=h(admin), json={"name": "Mira"})
    assert made.status_code == 201, made.text
    character_id = made.json()["id"]
    job = wait_job(
        admin,
        _job_id(
            generate(
                admin,
                prompt="a woman in the rain",
                shape="portrait",
                subject={"slot": "portrait", "character_id": character_id},
            )
        ),
    )
    assert job["media_ref"], job["error"]
    assert "Mira" in job["attached"]
    seen = admin.get(f"/api/v1/characters/{character_id}", headers=h(admin)).json()
    assert seen["portrait_ref"] == job["media_ref"]


def test_a_free_form_ask_files_nowhere_and_stays_in_the_job(admin, comfy):
    job = wait_job(admin, _job_id(generate(admin, prompt="an abandoned lighthouse")))
    assert job["media_ref"]
    assert job["attached"] is None


def test_a_row_that_vanished_mid_render_still_leaves_a_picture(admin, comfy):
    made = admin.post("/api/v1/characters", headers=h(admin), json={"name": "Nils"})
    character_id = made.json()["id"]
    comfy.running_polls = 10_000  # the render outlives the character it was for
    job_id = _job_id(
        generate(admin, prompt="a man at the window", subject={"slot": "portrait", "character_id": character_id})
    )
    assert admin.delete(f"/api/v1/characters/{character_id}", headers=h(admin)).status_code in (200, 204)
    comfy.running_polls = comfy.polls  # let the in-flight render finish now the row is gone
    job = wait_job(admin, job_id, timeout=10.0)
    assert job["status"] == "complete", job
    assert job["media_ref"]
    assert job["attached"] is None


def test_a_scene_must_be_inside_the_story_it_claims(admin, comfy):
    mine = _story(admin, "Mine")
    theirs = _story(admin, "Theirs")
    scene = admin.post(
        f"/api/v1/stories/{theirs}/scenes", headers=h(admin), json={"title": "Elsewhere"}
    ).json()["scene"]["id"]
    res = generate(admin, prompt="a door", subject={"slot": "scene", "story_id": mine, "scene_id": scene})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "bad_subject"
    assert "not in story" in res.json()["error"]["message"]
    res = generate(admin, prompt="a door", subject={"slot": "scene", "scene_id": scene})
    assert res.status_code == 400
    assert "story_id" in res.json()["error"]["message"]
    assert comfy.submitted == []


def test_a_picture_that_cannot_be_filed_is_still_a_picture(admin, comfy, monkeypatch):
    story_id = _story(admin)

    def refuse(*args, **kwargs):
        raise RuntimeError("the row is locked by something else")

    monkeypatch.setattr(image_jobs, "attach", refuse)
    job = wait_job(
        admin,
        _job_id(generate(admin, prompt="a pier", subject={"slot": "cover", "story_id": story_id})),
    )
    assert job["status"] == "complete", job
    assert job["media_ref"]
    assert job["attached"] is None


def test_a_scene_can_hold_its_own_cast_portrait(admin, comfy):
    story_id = _story(admin, "Guest star")
    scene_id = admin.post(
        f"/api/v1/stories/{story_id}/scenes", headers=h(admin), json={"title": "The ferry"}
    ).json()["scene"]["id"]
    job = wait_job(
        admin,
        _job_id(
            generate(
                admin,
                prompt="a stranger with a ticket",
                shape="portrait",
                subject={"slot": "portrait", "story_id": story_id, "scene_id": scene_id},
            )
        ),
    )
    assert job["media_ref"], job["error"]
    outline = admin.get(f"/api/v1/stories/{story_id}/outline", headers=h(admin)).json()
    drawn = [
        scene["portrait_ref"]
        for chapter in outline["chapters"]
        for scene in chapter["scenes"]
        if scene["id"] == scene_id
    ]
    assert drawn == [job["media_ref"]]


def test_a_slot_with_no_row_to_land_on_is_refused_before_the_gpu_is_busy(admin, comfy):
    """A picture filed nowhere is a picture nobody finds, so the ask is refused."""
    res = generate(admin, prompt="a pier", subject={"slot": "cover"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "bad_subject"
    assert "story_id" in res.json()["error"]["message"]

    story_id = _story(admin, "Nowhere")
    res = generate(admin, prompt="a room", subject={"slot": "scene", "story_id": story_id})
    assert res.status_code == 400
    assert "scene_id" in res.json()["error"]["message"]

    res = generate(admin, prompt="a face", subject={"slot": "portrait", "story_id": story_id})
    assert res.status_code == 400
    assert "character_id or a scene_id" in res.json()["error"]["message"]

    assert comfy.submitted == []


def test_a_chapter_holds_no_picture_of_its_own_but_names_the_scene_that_does(admin, comfy):
    story_id = _story(admin, "Two rooms")
    opened = admin.post(
        f"/api/v1/stories/{story_id}/scenes", headers=h(admin), json={"title": "Room one"}
    )
    scene = opened.json()["scene"]
    res = generate(
        admin,
        prompt="a hallway",
        subject={"slot": "scene", "story_id": story_id, "chapter_id": scene["chapter_id"]},
    )
    assert res.status_code == 400
    assert "scene_id" in res.json()["error"]["message"]

    job = wait_job(
        admin,
        _job_id(
            generate(
                admin,
                prompt="a hallway",
                subject={
                    "slot": "scene",
                    "story_id": story_id,
                    "chapter_id": scene["chapter_id"],
                    "scene_id": scene["id"],
                },
            )
        ),
    )
    assert job["media_ref"], job["error"]


def test_a_scene_named_under_the_wrong_chapter_is_refused(admin, comfy):
    story_id = _story(admin, "Misfiled")
    scene = admin.post(
        f"/api/v1/stories/{story_id}/scenes", headers=h(admin), json={"title": "One"}
    ).json()["scene"]
    later = admin.post(
        f"/api/v1/stories/{story_id}/chapters", headers=h(admin), json={"title": "Two"}
    ).json()["chapter"]
    res = generate(
        admin,
        prompt="a door",
        subject={"slot": "scene", "story_id": story_id, "chapter_id": later["id"], "scene_id": scene["id"]},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "bad_subject"
    assert "not chapter" in res.json()["error"]["message"]
    assert comfy.submitted == []


def test_a_second_drawing_of_one_scene_is_a_new_file_not_a_rewrite(admin, comfy):
    """A ref is a promise about bytes. Re-drawing must not change the picture
    somebody is already looking at, nor throw away the one before it."""
    story_id = _story(admin, "Twice")
    scene_id = admin.post(
        f"/api/v1/stories/{story_id}/scenes", headers=h(admin), json={"title": "The deck"}
    ).json()["scene"]["id"]
    subject = {"slot": "scene", "story_id": story_id, "scene_id": scene_id}

    first = wait_job(admin, _job_id(generate(admin, prompt="the deck at dawn", subject=subject)))
    again = wait_job(admin, _job_id(generate(admin, prompt="the deck at dusk", subject=subject)))

    assert first["media_ref"] and again["media_ref"]
    assert first["media_ref"] != again["media_ref"]

    outline = admin.get(f"/api/v1/stories/{story_id}/outline", headers=h(admin)).json()
    drawn = [
        scene["background_ref"]
        for chapter in outline["chapters"]
        for scene in chapter["scenes"]
        if scene["id"] == scene_id
    ]
    assert drawn == [again["media_ref"]]

    for ref in (first["media_ref"], again["media_ref"]):
        got = admin.get("/api/v1/media", headers=h(admin), params={"ref": ref})
        assert got.status_code == 200, (ref, got.text)
        assert got.headers["content-type"].startswith("image/")


# ---------- the sampler names this instance actually has ----------


class _SamplerInfo:
    """A client whose KSampler knows only these names."""

    def object_info(self):
        return {
            "KSampler": {
                "input": {
                    "required": {
                        "sampler_name": [["dpmpp_2m", "euler"], {}],
                        "scheduler": [["karras", "simple"], {}],
                    }
                }
            }
        }


def test_a_sampler_the_instance_lacks_is_moved_to_one_it_has():
    from app.images.jobs import _fit_sampler

    workflow = {"5": {"inputs": {"sampler_name": "euler_a", "scheduler": "normal"}}}
    _fit_sampler(_SamplerInfo(), workflow)
    assert workflow["5"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert workflow["5"]["inputs"]["scheduler"] == "karras"


def test_a_sampler_the_instance_has_is_left_alone():
    from app.images.jobs import _fit_sampler

    workflow = {"5": {"inputs": {"sampler_name": "euler", "scheduler": "simple"}}}
    _fit_sampler(_SamplerInfo(), workflow)
    assert workflow["5"]["inputs"]["sampler_name"] == "euler"
    assert workflow["5"]["inputs"]["scheduler"] == "simple"


def test_the_default_graph_uses_a_pair_every_build_knows():
    from app.images.workflows import ArtRequest, build

    graph = build(ArtRequest(prompt="a test picture"), "x.safetensors")
    assert graph["5"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert graph["5"]["inputs"]["scheduler"] == "karras"


def test_a_filed_picture_joins_the_turn_it_was_drawn_for(admin, comfy):
    """The transcript is text, picture, answer, picture.

    A render that lands only on the story's one slot is forgotten the moment a
    newer picture arrives, so the history showed words with no drawings between
    them. Filing a cover for a story must therefore also list it on the turn
    being drawn for, in order, once.
    """
    from app.db.models import Story, StoryTurn, User

    with admin.app.state.session_factory() as db:
        owner = db.query(User).first()
        story = Story(owner_id=owner.id, title="Lanterns")
        db.add(story)
        db.flush()
        sid = story.id
        turn = StoryTurn(story_id=sid, seq=0, narrative="The lanterns come near.")
        db.add(turn)
        db.commit()
        tid = turn.id

    res = admin.post(
        "/api/v1/images/generate",
        headers=h(admin),
        json={
            "prompt": "lanterns over cinder ford",
            "shape": "cover",
            "subject": {"slot": "cover", "story_id": sid},
        },
    )
    assert res.status_code == 202, res.text
    done = wait_job(admin, res.json()["job"]["id"])
    assert done["status"] == "complete", done

    with admin.app.state.session_factory() as db:
        t = db.get(StoryTurn, tid)
        assert t.art == [{"ref": done["media_ref"], "slot": "cover"}]
