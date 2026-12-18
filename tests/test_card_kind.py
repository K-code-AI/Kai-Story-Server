"""A card knows what it is: character, or world to play in.

The shelf's two-way start lives or dies on this: a world card imported as a
person is a setting trapped in a cast list, and a character card treated as a
world is a person with no one to talk to. These tests pin the detection, the
preview that shows it, the confirm that lands each kind in the right shelf,
and the generated start that needs no card at all.
"""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager

from app.io_adapters import cards, png

# ---------------------------------------------------------------- detection


WORLD_CARD = {
    "spec": "chara_card_v2",
    "spec_version": "2.0",
    "data": {
        "name": "Athesh RPG",
        "description": "You are ATHESH, a living high-fantasy RPG world. You control all NPCs.",
        "tags": ["Scenario", "Simulator", "RPG"],
        "first_mes": "The world does not announce itself.",
    },
}

PERSON_CARD = {
    "spec": "chara_card_v2",
    "spec_version": "2.0",
    "data": {
        "name": "Raya West",
        "description": "{{char}}'s full name: Raya West. She is your online bestie.",
        "personality": "Warm, chaotic, always online.",
        "first_mes": "hey you",
    },
}


def doc(payload) -> cards.CardDoc:
    return cards.decode_payload(payload)


def test_a_tagged_card_is_a_world():
    assert cards.detect_kind(doc(WORLD_CARD)) == cards.KIND_SCENARIO


def test_a_world_says_so_in_its_own_words():
    untagged = json.loads(json.dumps(WORLD_CARD))
    untagged["data"]["tags"] = []
    assert cards.detect_kind(doc(untagged)) == cards.KIND_SCENARIO


def test_a_person_is_a_person():
    assert cards.detect_kind(doc(PERSON_CARD)) == cards.KIND_CHARACTER


def test_a_bare_card_is_a_person_until_it_says_otherwise():
    bare = {"spec": "chara_card_v1", "name": "Quiet", "description": "A quiet fellow."}
    assert cards.detect_kind(doc(bare)) == cards.KIND_CHARACTER


def test_the_preview_says_what_the_card_is():
    assert doc(WORLD_CARD).preview()["kind"] == cards.KIND_SCENARIO
    assert doc(PERSON_CARD).preview()["kind"] == cards.KIND_CHARACTER


def test_a_world_card_becomes_a_setting_not_a_character():
    fields = cards.world_fields(doc(WORLD_CARD))
    assert fields["name"] == "Athesh RPG"
    assert "ATHESH" in fields["description"]
    assert "Scenario" in fields["tags"]


# ------------------------------------------------------- over HTTP, both kinds


def h(c):
    return {"Authorization": f"Bearer {c.admin_token}"}


def card_png(payload) -> str:
    base = png.blank_png(seed=payload["data"]["name"], size=64)
    return base64.b64encode(cards.png_with_card(base, doc(payload))).decode()


def import_card(c, payload):
    return c.post(
        "/api/v1/characters/import",
        headers=h(c),
        json={"file_b64": card_png(payload), "filename": "card.png"},
    )


def test_a_world_card_lands_in_the_worlds_shelf(bootstrapped_client):
    c = bootstrapped_client
    res = import_card(c, WORLD_CARD)
    assert res.status_code == 201, res.text
    assert res.json()["preview"]["kind"] == cards.KIND_SCENARIO
    token = res.json()["token"]
    out = c.post("/api/v1/characters/import/confirm", headers=h(c), json={"token": token})
    assert out.status_code == 201, out.text
    body = out.json()
    assert body["kind"] == cards.KIND_SCENARIO
    assert body["name"] == "Athesh RPG"
    assert c.get("/api/v1/characters", headers=h(c)).json()["characters"] == []
    worlds = c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]
    assert [w["name"] for w in worlds] == ["Athesh RPG"]


def test_a_world_card_twice_says_you_already_have_it(bootstrapped_client):
    c = bootstrapped_client
    token = import_card(c, WORLD_CARD).json()["token"]
    assert c.post(
        "/api/v1/characters/import/confirm", headers=h(c), json={"token": token}
    ).status_code == 201
    again = import_card(c, WORLD_CARD)
    assert again.json()["is_duplicate"] is True
    refused = c.post(
        "/api/v1/characters/import/confirm",
        headers=h(c),
        json={"token": again.json()["token"]},
    )
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "duplicate_world"


def test_a_character_card_still_lands_in_the_cast(bootstrapped_client):
    c = bootstrapped_client
    token = import_card(c, PERSON_CARD).json()["token"]
    out = c.post("/api/v1/characters/import/confirm", headers=h(c), json={"token": token})
    assert out.status_code == 201, out.text
    assert out.json()["kind"] == cards.KIND_CHARACTER
    assert out.json()["name"] == "Raya West"


# ------------------------------------------------------- the player overrides


def test_a_world_confirmed_as_a_character_joins_the_cast(bootstrapped_client):
    c = bootstrapped_client
    token = import_card(c, WORLD_CARD).json()["token"]
    out = c.post(
        "/api/v1/characters/import/confirm",
        headers=h(c),
        json={"token": token, "kind": "character"},
    )
    assert out.status_code == 201, out.text
    assert out.json()["kind"] == "character"
    assert c.get("/api/v1/worlds", headers=h(c)).json()["worlds"] == []
    assert [ch["name"] for ch in c.get("/api/v1/characters", headers=h(c)).json()["characters"]] == [
        "Athesh RPG"
    ]


def test_a_character_confirmed_as_a_world_lands_on_the_shelf(bootstrapped_client):
    c = bootstrapped_client
    token = import_card(c, PERSON_CARD).json()["token"]
    out = c.post(
        "/api/v1/characters/import/confirm",
        headers=h(c),
        json={"token": token, "kind": "scenario"},
    )
    assert out.status_code == 201, out.text
    assert out.json()["kind"] == "scenario"
    assert c.get("/api/v1/characters", headers=h(c)).json()["characters"] == []
    assert [w["name"] for w in c.get("/api/v1/worlds", headers=h(c)).json()["worlds"]] == [
        "Raya West"
    ]


def test_an_unknown_override_is_refused(bootstrapped_client):
    c = bootstrapped_client
    token = import_card(c, PERSON_CARD).json()["token"]
    res = c.post(
        "/api/v1/characters/import/confirm",
        headers=h(c),
        json={"token": token, "kind": "villain"},
    )
    assert res.status_code == 422


# ---------------------------------------------------------- generate a start


class SeedGateway:
    """Answers the seed call with a fixed story, and streams an opening turn."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.text = json.dumps(spec)
        self.seen_vibe: str = ""

    async def generate(self, task, messages, story_id=None, user_id=None, json_contract=False):
        last = messages[-1]
        self.seen_vibe = last["content"] if isinstance(last, dict) else last.content

        class Result:
            text = ""
            dropped_params: list[str] = []

        result = Result()
        result.text = self.text
        return result

    async def generate_stream(
        self, task, messages, story_id=None, user_id=None, json_contract=False
    ):
        class Meta:
            model = "seed-1"
            dropped_params: list[str] = []

        yield ("resolved", Meta())
        yield ("delta", '{"narrative": "The gate opens.", "choices": ["Step through"]}')


@contextmanager
def seeded(c, spec):
    gateway = SeedGateway(spec)
    original = c.app.state.gateway
    c.app.state.gateway = gateway
    try:
        yield gateway
    finally:
        c.app.state.gateway = original


def test_generate_start_invents_the_story_from_a_mood(bootstrapped_client):
    c = bootstrapped_client
    spec = {"title": "The Drowned Bell", "premise": "You hear it ring.", "tone": "horror", "genre": "gothic"}
    with seeded(c, spec) as gw:
        res = c.post("/api/v1/stories/generate-start", headers=h(c), json={"vibe": "something under the sea"})
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["story"]["title"] == "The Drowned Bell"
    assert body["story"]["premise"] == "You hear it ring."
    assert body["opening"]["narrative"] == "The gate opens."
    assert gw.seen_vibe == "something under the sea"


def test_generate_start_without_a_mood_still_works(bootstrapped_client):
    c = bootstrapped_client
    spec = {"title": "Surprise", "premise": "", "tone": "", "genre": ""}
    with seeded(c, spec):
        res = c.post("/api/v1/stories/generate-start", headers=h(c), json={})
    assert res.status_code == 201, res.text
    assert res.json()["story"]["title"] == "Surprise"


def test_the_choices_reach_the_seed(bootstrapped_client):
    c = bootstrapped_client
    spec = {"title": "T", "premise": "", "tone": "horror", "genre": "gothic"}
    with seeded(c, spec) as gw:
        res = c.post(
            "/api/v1/stories/generate-start",
            headers=h(c),
            json={
                "vibe": "fog",
                "tone": "horror",
                "genre": "gothic",
                "setting": "underwater",
                "role": "a diver",
            },
        )
    assert res.status_code == 201, res.text
    assert "fog" in gw.seen_vibe
    assert "Tone: horror" in gw.seen_vibe
    assert "Genre: gothic" in gw.seen_vibe
    assert "Setting: underwater" in gw.seen_vibe
    assert "Your role: a diver" in gw.seen_vibe


def test_a_seed_that_is_not_json_is_a_refusal(bootstrapped_client):
    c = bootstrapped_client
    gateway = SeedGateway({"title": "x"})
    gateway.text = "I thought about a story but said nothing."
    original = c.app.state.gateway
    c.app.state.gateway = gateway
    try:
        res = c.post("/api/v1/stories/generate-start", headers=h(c), json={})
    finally:
        c.app.state.gateway = original
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "generation_failed"