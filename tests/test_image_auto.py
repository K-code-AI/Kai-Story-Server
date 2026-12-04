"""Between-turn art: the render Kai starts on its own, and every reason not to.

An illustration that appears by itself is a promise with two halves — it has to
arrive, and it has to stay out of the way. So the interesting behaviour here is
negative: a story plays exactly the same when the engine is off, when the scene
already has its picture, when the same slot is already being drawn, or when the
last render died. A picture pipeline that costs a turn when it fails is worse
than no pipeline, and one that retries a broken workflow every turn spends the
afternoon on the same mistake.

The GPU is represented by a recorder rather than the fake ComfyUI of
`test_image_engine.py`. That file is about what a real engine says; this one is
about what Kai decides, and a stub that answers "yes, that is a job" keeps the
decision — not the render — under test. The slot's job id comes from
`images.jobs.slot_job_id`, the same function the render path uses, so "already
drawing this scene" is one fact in two places rather than two that happen to
agree.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app.db.models import Scene
from app.images import auto
from app.images.jobs import slot_job_id
from app.runtime.comfyui import ComfyError
from app.story import engine as story_engine


def h(c):
    token = getattr(c, "token", None) or getattr(c, "admin_token", None)
    return {"Authorization": f"Bearer {token}"} if token else {}


def code(res):
    return res.json().get("error", {}).get("code")


class ScriptedGateway:
    """One canned reply per call, so a test decides what the model said."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        self.calls += 1
        text = self.replies[min(self.calls - 1, len(self.replies) - 1)]

        class Meta:
            model = "scripted-1"
            dropped_params: list[str] = []

        yield ("resolved", Meta())
        yield ("delta", text)


class Recorder:
    """Stands in for ImageJobs: what was asked for, and what this slot did before."""

    def __init__(self, previous=None, refuse=None):
        self.asks: list[tuple] = []
        self.previous = dict(previous or {})
        self.refuse = refuse
        self.asked = threading.Event()

    def get(self, job_id):
        status = self.previous.get(job_id)
        if status is None:
            return None
        return SimpleNamespace(id=job_id, status=status, error="CUDA out of memory")

    def start(self, req, subject=None, **_extra):
        if self.refuse is not None:
            raise self.refuse
        self.asks.append((req, subject))
        self.asked.set()
        return SimpleNamespace(id=slot_job_id(subject), status="running")


class Engine:
    """A ComfyUI that answers the two questions `plan` asks and nothing more."""

    def __init__(self, checkpoints=("anime.safetensors",), offline=None):
        self.checkpoints = list(checkpoints)
        self.offline = offline

    def client(self):
        return self

    def status(self, refresh=False):
        if self.offline:
            return {"connected": False, "error": self.offline, "checkpoints": []}
        return {"connected": True, "checkpoints": list(self.checkpoints)}


@contextmanager
def wired(c, engine=None, jobs=None):
    """Swap the engine and the job list, then put them back.

    Takes the test client or the app behind it; both are handy depending on
    whether a test is making a request or calling into Kai directly.

    Both move together: `ImageJobs` holds on to the engine it was built with, so
    replacing only the engine would have the decision read one ComfyUI and the
    render go to another.
    """
    app = getattr(c, "app", c)
    old_engine, old_jobs = app.state.comfy, app.state.image_jobs
    app.state.comfy = engine or Engine()
    app.state.image_jobs = jobs or Recorder()
    try:
        yield app.state.image_jobs
    finally:
        app.state.comfy, app.state.image_jobs = old_engine, old_jobs


@contextmanager
def scripted(c, *replies):
    gateway = ScriptedGateway(*replies)
    original = c.app.state.gateway
    c.app.state.gateway = gateway
    try:
        yield gateway
    finally:
        c.app.state.gateway = original


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


def reply(narrative="The tide is out. Gulls turn the mud over.", choices=("Wade out",)):
    return json.dumps({"narrative": narrative, "choices": list(choices), "changes": []})


def new_story(c, title="Salt and Cinder"):
    res = c.post("/api/v1/stories", headers=h(c), json={"title": title, "premise": "P"})
    assert res.status_code == 201, res.text
    return res.json()["story"]["id"]


def play(c, story_id, action="Look around", narrative=None):
    with scripted(c, reply(narrative) if narrative else reply()):
        res = c.post(f"/api/v1/stories/{story_id}/turns", headers=h(c), json={"action": action})
    assert res.status_code == 200, res.text
    return res.json()


def settled(c, seconds=3.0):
    """Wait for the work a finished turn left behind.

    Between-turn art is started as a task, not as part of the reply, so a test
    that expects nothing has to wait for the nothing to have been decided. The
    task list is the one place that says whether the turn is really done.
    """
    deadline = time.time() + seconds
    while time.time() < deadline and story_engine._JOBS:
        time.sleep(0.02)
    return not story_engine._JOBS


def scenes_of(c, story_id):
    res = c.get(f"/api/v1/stories/{story_id}/outline", headers=h(c))
    assert res.status_code == 200, res.text
    return [s for chapter in res.json()["chapters"] for s in chapter["scenes"]]


def patch_scene(app, scene_id, **fields):
    with app.state.session_factory() as db:
        row = db.get(Scene, scene_id)
        for key, value in fields.items():
            setattr(row, key, value)
        db.commit()


def decision(c, story_id):
    """Ask Kai what it would draw, on the engine the test is standing in.

    Always called inside `wired(...)`: asked outside it, every story answers
    "engine_offline", which is true of the test server and says nothing about
    the case under test.
    """
    app = getattr(c, "app", c)
    with app.state.session_factory() as db:
        return auto.plan(app, db, story_id)


# --------------------------------------------------------------- the ask itself


def test_a_finished_turn_asks_for_the_scene_on_screen(admin):
    story = new_story(admin)
    with wired(admin) as jobs:
        play(admin, story)
        assert jobs.asked.wait(3), "the scene on screen should have been asked for"
    assert len(jobs.asks) == 1, "one scene on screen is one render, not one per turn"
    req, subject = jobs.asks[0]
    scene = scenes_of(admin, story)[0]
    assert subject == {"slot": "scene", "story_id": story, "scene_id": scene["id"]}
    assert req.shape == "scene"
    assert req.prompt == "The tide is out. Gulls turn the mud over."


def test_the_scene_says_where_and_the_prose_says_what(admin):
    story = new_story(admin)
    play(admin, story, narrative="Fog comes in over the harbour.")
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                title="The last ferry", location="The long dock")
    with wired(admin.app) as jobs:
        asyncio.run(auto.art_after_turn(admin.app, story))
    assert len(jobs.asks) == 1
    prompt = jobs.asks[0][0].prompt
    assert prompt.startswith("The last ferry, The long dock, ")
    assert "Fog comes in over the harbour." in prompt


def test_a_long_turn_is_cut_at_a_word_not_through_one(admin):
    story = new_story(admin)
    prose = " ".join(f"word{n}" for n in range(200))
    play(admin, story, narrative=prose)
    with wired(admin.app) as jobs:
        asyncio.run(auto.art_after_turn(admin.app, story))
    prompt = jobs.asks[0][0].prompt
    assert len(prompt) <= auto._PROSE_CHARS
    last = prompt.rsplit(" ", 1)[-1]
    assert last in prose.split(), "a prompt that ends mid-word describes nothing"


def test_a_story_between_scenes_is_not_a_reason_to_invent_one(admin):
    story = new_story(admin)
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"], status="closed")
    before = len(scenes_of(admin, story))
    with wired(admin) as jobs:
        asyncio.run(auto.art_after_turn(admin.app, story))
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "no_scene"
    assert len(scenes_of(admin, story)) == before, "art does not get to open beats"


# ---------------------------------------------------------------- what stops it


def test_an_engine_that_is_switched_off_costs_the_story_nothing(admin):
    story = new_story(admin)
    with wired(admin, engine=Engine(offline="Connection refused")) as jobs:
        result = play(admin, story)
        assert settled(admin)
        found = decision(admin, story)
    assert result["turn"]["narrative"], "the words arrived anyway"
    assert jobs.asks == []
    assert found["reason"] == "engine_offline"


def test_an_engine_with_nothing_to_draw_says_where_to_fix_it(admin):
    story = new_story(admin)
    with wired(admin, engine=Engine(checkpoints=[])) as jobs:
        play(admin, story)
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "no_checkpoint"
    assert "Images" in found["message"]


def test_a_scene_that_already_has_a_picture_is_left_alone(admin):
    story = new_story(admin)
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/earlier.png")
    with wired(admin) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "already_drawn"


def test_one_scene_is_one_render_even_across_turns(admin):
    story = new_story(admin)
    play(admin, story)
    subject = {"slot": "scene", "story_id": story,
               "scene_id": scenes_of(admin, story)[0]["id"]}
    running = Recorder(previous={slot_job_id(subject): "running"})
    with wired(admin, jobs=running):
        play(admin, story, action="Still waiting?")
        assert settled(admin)
        found = decision(admin, story)
    assert running.asks == []
    assert found["reason"] == "drawing"
    assert found["job"] == slot_job_id(subject)


def test_a_render_that_died_is_not_tried_again_every_turn(admin):
    story = new_story(admin)
    play(admin, story)
    failed = Recorder(previous={
        slot_job_id({"slot": "scene", "story_id": story,
                     "scene_id": scenes_of(admin, story)[0]["id"]}): "failed"
    })
    with wired(admin, jobs=failed):
        play(admin, story, action="Again?")
        assert settled(admin)
        play(admin, story, action="And again?")
        assert settled(admin)
        found = decision(admin, story)
    assert failed.asks == []
    assert found["reason"] == "last_failed"
    assert "CUDA out of memory" in found["message"]


def test_a_story_can_decline_its_illustrations(admin):
    story = new_story(admin)
    res = admin.patch(f"/api/v1/stories/{story}", headers=h(admin), json={"auto_art": False})
    assert res.status_code == 200, res.text
    assert res.json()["auto_art"] is False
    with wired(admin) as jobs:
        play(admin, story)
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "auto_off"


def test_a_new_story_asks_for_pictures_by_default(admin):
    res = admin.get(f"/api/v1/stories/{new_story(admin, title='Fresh')}", headers=h(admin))
    assert res.json()["story"]["auto_art"] is True


# ----------------------------------------------------------- when it goes wrong


def test_a_refusal_from_the_gpu_is_not_a_failed_turn(admin):
    story = new_story(admin)
    refused = Recorder(refuse=ComfyError("comfy_unreachable", "ComfyUI is not answering.", 502))
    with wired(admin, jobs=refused):
        result = play(admin, story)
        assert settled(admin)
    assert result["turn"]["narrative"]
    assert refused.asks == []
    # Filtered to this turn on purpose: the opening turn of a story on a server
    # with no model configured already failed, before any picture was in question.
    mine = result["turn"]["id"]
    items = admin.get("/api/v1/events?after_seq=0", headers=h(admin)).json()["items"]
    assert not [
        e for e in items
        if e["type"] == "turn.error" and e["payload"].get("turn_id") == mine
    ]


def test_art_after_turn_never_raises_whatever_the_state_says(admin):
    class Exploding:
        @property
        def state(self):
            raise RuntimeError("the database is on its way out")

    assert asyncio.run(auto.art_after_turn(Exploding(), 1)) is None


# ------------------------------------------------------------------- explaining


def test_the_page_can_ask_what_kai_would_draw(admin):
    story = new_story(admin)
    play(admin, story, narrative="A lighthouse, and no light in it.")
    scene = scenes_of(admin, story)[0]
    with wired(admin):
        res = admin.get(f"/api/v1/images/auto?story_id={story}", headers=h(admin))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["will_draw"] is True
    assert body["reason"] == "would_draw"
    assert body["scene_id"] == scene["id"]
    assert body["prompt"] == "A lighthouse, and no light in it."
    assert body["message"] is None


def test_an_empty_slot_comes_with_a_reason(admin):
    story = new_story(admin)
    with wired(admin, engine=Engine(offline="Connection refused")):
        play(admin, story)
        assert settled(admin)
        res = admin.get(f"/api/v1/images/auto?story_id={story}", headers=h(admin))
    body = res.json()
    assert body["will_draw"] is False
    assert body["reason"] == "engine_offline"
    assert "Connection refused" in body["message"]


def test_reading_the_plan_never_starts_a_render(admin):
    story = new_story(admin)
    play(admin, story, narrative="Wet sand, and the smell of diesel.")
    with wired(admin) as jobs:
        for _ in range(3):
            assert admin.get(
                f"/api/v1/images/auto?story_id={story}", headers=h(admin)
            ).status_code == 200
    assert jobs.asks == []


def test_nobody_draws_for_a_story_that_is_not_theirs(admin, player_client):
    story = new_story(admin)
    res = player_client.get(f"/api/v1/images/auto?story_id={story}", headers=h(player_client))
    assert res.status_code == 403, res.text
    assert code(res) == "not_your_story"
    missing = admin.get("/api/v1/images/auto?story_id=424242", headers=h(admin))
    assert missing.status_code == 404
    assert code(missing) == "story_not_found"
