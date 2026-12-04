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

from app.db.models import Character, Scene, Story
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


def new_story(c, title="Salt and Cinder", premise="P", character_id=None):
    res = c.post(
        "/api/v1/stories",
        headers=h(c),
        json={"title": title, "premise": premise, "character_id": character_id},
    )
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


def patch_row(app, model, row_id, **fields):
    """Set a row's own slots by hand — a cover somebody uploaded, a face that exists.

    The automatic path only ever *fills* these, so a test that wants one full has
    to write it. It is also the honest way to say "this picture was asked for":
    the column Kai writes is the column Kai checks.
    """
    with app.state.session_factory() as db:
        row = db.get(model, row_id)
        for key, value in fields.items():
            setattr(row, key, value)
        db.commit()


def patch_scene(app, scene_id, **fields):
    patch_row(app, Scene, scene_id, **fields)


def patch_story(app, story_id, **fields):
    patch_row(app, Story, story_id, **fields)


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
    # The shelf still wants its picture; what art will not do is invent a scene
    # to have somewhere to put one.
    assert [subject for _, subject in jobs.asks] == [{"slot": "cover", "story_id": story}]
    assert found["scene"]["reason"] == "no_scene"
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
    patch_story(admin.app, story, cover_image="data:kai/art/cover.png")
    with wired(admin) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "already_drawn"
    assert found["scene"]["reason"] == "already_drawn"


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


# ------------------------------------------------- the shelf and the cast list

def make_character(c, name="Ilse Marren", appearance="Red braids, a burn across the jaw",
                   summary="A lighthouse keeper who does not sleep"):
    res = c.post(
        "/api/v1/characters",
        headers=h(c),
        json={"name": name, "appearance": appearance, "summary": summary},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_the_three_empty_slots_are_filled_one_turn_at_a_time(admin):
    """A story left alone draws itself a page, a shelf and a face, in that order.

    One render per finished turn is the whole budget. It is what keeps an idle
    evening from turning into three queue-ups at once, and it is slow enough that
    nobody watches a spinner: by the time a player notices the beach is blank,
    the blank is already on its way to being filled.

    The `patch_*` calls stand in for the render finishing — the stub engine
    records what was asked and does not come back with a file, so the slots are
    filled by hand the way `attach` would fill them.
    """
    character = make_character(admin)
    story = new_story(admin, character_id=character)
    play(admin, story)

    with wired(admin) as jobs:
        def turn(action):
            before = len(jobs.asks)
            play(admin, story, action=action)
            assert settled(admin)
            return [subject["slot"] for _, subject in jobs.asks[before:]]

        assert turn("And now?") == ["scene"]
        patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                    background_ref="data:kai/art/bg.png")
        assert turn("And then?") == ["cover"]
        patch_story(admin.app, story, cover_image="data:kai/art/cover.png")
        assert turn("And after that?") == ["portrait"]
        patch_row(admin.app, Character, character, portrait_ref="data:kai/art/hers.png")
        assert turn("Fine.") == []


def test_a_cover_is_drawn_from_what_the_story_is(admin):
    """A shelf tile shows the story, not whatever was happening on turn nine.

    The premise and the genre are what a person typed when they chose this
    evening; the newest narration changes every minute and would repaint the
    library every time the plot turned.
    """
    story = new_story(admin, title="Salt and Cinder", premise="A drowned town keeps its receipts")
    patch_story(admin.app, story, genre="nautical horror", tone="wet, patient")
    play(admin, story, narrative="The tide is out. Gulls turn the mud over.")
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/bg.png")
    with wired(admin) as jobs:
        asyncio.run(auto.art_after_turn(admin.app, story))
    ask = next(a for a, s in jobs.asks if s["slot"] == "cover")
    assert ask.shape == "cover"
    assert "Salt and Cinder" in ask.prompt
    assert "nautical horror" in ask.prompt and "wet, patient" in ask.prompt
    assert "A drowned town keeps its receipts" in ask.prompt
    assert "Gulls" not in ask.prompt, "a cover is not the last sentence"


def test_the_face_the_story_was_started_with_gets_a_portrait(admin):
    story = new_story(admin, character_id=make_character(admin))
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/bg.png")
    patch_story(admin.app, story, cover_image="data:kai/art/cover.png")
    with wired(admin) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
        found = decision(admin, story)
    ask, subject = jobs.asks[-1]
    assert subject == {"slot": "portrait", "character_id": subject["character_id"],
                       "story_id": story}
    assert ask.shape == "portrait"
    assert "Ilse Marren" in ask.prompt
    assert "Red braids, a burn across the jaw" in ask.prompt
    # The scene keeps its own answer: a portrait winning the turn says nothing
    # about the picture above the prose, which is already there.
    assert found["slot"] == "portrait"
    assert found["scene"]["reason"] == "already_drawn"


def test_a_story_with_no_character_of_its_own_stops_at_the_cover(admin):
    """Nobody was cast, so nobody gets drawn, and Kai does not invent a face."""
    story = new_story(admin)
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/bg.png")
    patch_story(admin.app, story, cover_image="data:kai/art/cover.png")
    with wired(admin) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["will_draw"] is False
    # The answer is still about the scene, because that is where it was asked.
    assert found["slot"] == "scene"
    assert found["reason"] == "already_drawn"


def test_a_face_that_already_has_a_portrait_is_left_alone(admin):
    """Whatever the person chose — a card's own PNG, a hand-drawn one — stays."""
    character = make_character(admin)
    patch_row(admin.app, Character, character, portrait_ref="data:kai/art/hers.png")
    story = new_story(admin, character_id=character)
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/bg.png")
    patch_story(admin.app, story, cover_image="data:kai/art/cover.png")
    with wired(admin) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
    assert jobs.asks == []


def test_a_failed_cover_is_not_chased_every_turn(admin):
    """The scene is fine; it is the cover that died, and only the cover gives up."""
    story = new_story(admin)
    play(admin, story)
    patch_scene(admin.app, scenes_of(admin, story)[0]["id"],
                background_ref="data:kai/art/bg.png")
    cover = slot_job_id({"slot": "cover", "story_id": story})
    with wired(admin, jobs=Recorder(previous={cover: "failed"})) as jobs:
        play(admin, story, action="And now?")
        assert settled(admin)
        found = decision(admin, story)
    assert jobs.asks == []
    assert found["reason"] == "last_failed"
    assert found["slot"] == "cover"
    assert "CUDA out of memory" in found["message"]


def test_the_page_hears_about_the_cover_and_sees_the_scene_separately(admin):
    """Two questions, one response: what would be drawn, and why this slot is blank."""
    story = new_story(admin)
    play(admin, story)
    scene = scenes_of(admin, story)[0]["id"]
    patch_scene(admin.app, scene, background_ref="data:kai/art/bg.png")
    with wired(admin):
        res = admin.get("/api/v1/images/auto", params={"story_id": story}, headers=h(admin))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["will_draw"] is True and body["slot"] == "cover"
    # A cover belongs to no scene, so the flat answer has no scene in it — and
    # the scene's own answer is the only place that number appears now.
    assert body["scene_id"] is None
    assert body["scene"] == {
        "scene_id": scene,
        "job": None,
        "reason": "already_drawn",
        "message": None,
        "will_draw": False,
    }
