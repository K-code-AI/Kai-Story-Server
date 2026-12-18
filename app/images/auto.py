"""Drawing what a story is missing, after the words are already safe.

A picture above the prose is the difference between a story page and a wall of
text, and asking a player to notice that and press a button every scene means
most scenes go unillustrated. So Kai draws when the turn is finished: the prose
is committed, streamed and saved by then, and the render happens in a job on
another thread while the player reads. Nothing a turn waits for is in here.

Three slots can be empty — the scene on screen, the story's cover on the shelf,
the portrait of the character the story is about — and one finished turn pays
for at most one of them, taken in that order. A turn is a slow enough unit for a
GPU and a fast enough one that a story opened on a quiet evening fills its shelf
by itself.

What is in here instead is the list of reasons a picture should *not* be
requested, each one a case where drawing would cost something:

- the story has the switch off — some stories are kept to read, not to look at;
- the slot already has a picture, which is the usual state after the first turn;
- the engine is switched off or has nothing to draw with, which is a normal
  evening and not a reason to log an error every turn;
- this very slot is already being drawn, or its last render failed. A failed
  workflow retried once per turn is a GPU spent on the same broken thing, so
  the failure stays on the record and a person presses Draw when they want
  another try — the automatic path gives up, the human one never does;
- the scene picture is paced: a picture on every turn is a slideshow, so a
  scene waits a few turns between its pictures (`_SCENE_SPACING`).

The prompt is built from the slot's own words rather than from a second model
call. A call for every scene would sit on the same GPU as the story and delay
the next turn, and the scene already says where it is; what it cannot say is
what it looks like, which is what the style preset is for. A cover asks the
story what it is rather than what is happening, and a portrait asks the
character card, so neither drifts with the plot. Anyone who wants different
words types them into the Draw dialog — a hand-written prompt always wins, and
Kai never overwrites a picture a person asked for.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Character, Scene, Story, StoryTurn
from app.images.jobs import slot_job_id
from app.images.workflows import ArtRequest
from app.story import scenes as scene_rules

log = logging.getLogger("kai.art")

#: How much prose goes into a prompt. A whole turn is not a prompt: the model
#: weighs the opening tokens and the rest is noise that pushes the scene's own
#: words out of the window.
_PROSE_CHARS = 260

#: Reasons that describe a normal state rather than a problem worth a log line.
_QUIET = {"already_drawn", "auto_off", "drawing", "spacing"}

#: Turns between two scene pictures. A picture on every turn is a slideshow;
#: every few turns is a beat that lands. The one-shot slots — the cover, the
#: portrait — are not paced: each is drawn once for the whole story.
_SCENE_SPACING = 3


def plan(app, db: Session, story_id: int, status: dict[str, Any] | None = None) -> dict[str, Any]:
    """What Kai would draw for this story right now, and why it would not.

    Answers a question rather than acting: the play screen asks it when it wants
    to say "Kai is drawing this scene" or "no picture tonight, ComfyUI is off",
    and `art_after_turn` asks the same thing before it spends a GPU.

    Three slots want a picture — the scene on screen, the story's cover, the
    face of whoever the story is about — and they are considered in that order,
    one render per finished turn. The order is what a player looks at: the place
    they are standing, then the shelf, then the cast. The scene's own verdict is
    reported separately (`scene`) because it is the one quoted above the prose,
    and it would be a small lie to answer "the cover is being drawn" to somebody
    wondering why the beach is blank.

    `status` is the engine's status; pass it when the caller already paid for
    one, since asking twice makes a page wait twice.
    """
    story = db.get(Story, story_id)
    if story is None:
        return _no("no_story", "There is no story here to draw for.")
    if not story.auto_art:
        return _no("auto_off", "Between-turn drawing is switched off for this story.")

    scene = _open_scene(db, story)
    scene_verdict = _scene_verdict(db, story, scene)
    wanted = [
        v
        for v in (scene_verdict, _cover_slot(story), _portrait_slot(db, story))
        if v is not None and v["reason"] == "would_draw"
    ]

    if not wanted:
        # Nothing anywhere wants a picture. The scene's own words answer that
        # best, because the scene is where the question was asked from.
        return _out(None, scene_verdict, story)

    chosen = wanted[0]
    subject = chosen["subject"]
    job_id = slot_job_id(subject)
    previous = app.state.image_jobs.get(job_id)
    if previous is not None and previous.status == "running":
        return _out(
            None,
            _no(
                "drawing",
                f"Kai is already drawing the {chosen['slot']} for this story.",
                scene_id=chosen.get("scene_id"),
                slot=chosen["slot"],
                job=job_id,
            ),
            story,
            scene_verdict=scene_verdict,
        )
    if previous is not None and previous.status == "failed":
        return _out(
            None,
            _no(
                "last_failed",
                f"The last picture for this {chosen['slot']} failed: "
                f"{previous.error or 'no reason given'}. "
                "Draw it again by hand once the engine looks right.",
                scene_id=chosen.get("scene_id"),
                slot=chosen["slot"],
                job=job_id,
            ),
            story,
            scene_verdict=scene_verdict,
        )

    status = status if status is not None else _status(app)
    if not status.get("connected"):
        refusal = _no(
            "engine_offline",
            status.get("error") or "ComfyUI is not answering, so there is nothing to draw with.",
            scene_id=chosen.get("scene_id"),
            slot=chosen["slot"],
        )
        return _out(None, refusal, story, scene_verdict=_merge(scene_verdict, refusal))
    if not status.get("checkpoints"):
        refusal = _no(
            "no_checkpoint",
            "That engine has no checkpoints installed. Link or fetch one under Images.",
            scene_id=chosen.get("scene_id"),
            slot=chosen["slot"],
        )
        return _out(None, refusal, story, scene_verdict=_merge(scene_verdict, refusal))

    return _out(chosen, chosen, story, scene_verdict=_merge(scene_verdict, chosen))


def _out(
    chosen: dict[str, Any] | None,
    verdict: dict[str, Any],
    story: Story,
    scene_verdict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten one verdict, with the scene's own answer riding beside it.

    The flat fields answer "what would a finished turn draw?" — the single
    question `art_after_turn` acts on. `scene` answers the narrower one the play
    screen asks, and is never quietly rewritten by a cover winning the turn.
    """
    scene_verdict = scene_verdict or verdict
    return {
        "ask": chosen["ask"] if chosen else None,
        "subject": chosen["subject"] if chosen else None,
        "slot": verdict.get("slot") or (chosen["slot"] if chosen else None),
        "job": verdict.get("job"),
        "scene_id": verdict.get("scene_id"),
        "reason": verdict["reason"],
        "message": verdict.get("message"),
        "will_draw": chosen is not None,
        "prompt": chosen["ask"].prompt if chosen else None,
        "story_id": story.id,
        "scene": {
            "scene_id": scene_verdict.get("scene_id"),
            "job": scene_verdict.get("job"),
            "reason": scene_verdict["reason"],
            "message": scene_verdict.get("message"),
            "will_draw": scene_verdict["reason"] == "would_draw",
        },
    }


def _merge(slot_verdict: dict[str, Any], shared: dict[str, Any]) -> dict[str, Any]:
    """Carry an engine-wide refusal into a slot's own answer.

    "ComfyUI is off" is true of every slot at once; "this scene already has a
    picture" is not. So the shared refusals travel into the scene's verdict and
    the slot-local ones never leave it.
    """
    if shared["reason"] in ("engine_offline", "no_checkpoint"):
        return {**shared, "scene_id": slot_verdict.get("scene_id") or shared.get("scene_id")}
    return slot_verdict


def _scene_verdict(db: Session, story: Story, scene: Scene | None) -> dict[str, Any]:
    """The scene on screen: drawable, already drawn, or why there is none."""
    if scene is None:
        return _no(
            "no_scene",
            "This story is between scenes, so there is nothing on screen yet.",
            slot="scene",
        )
    if scene.background_ref:
        return _no("already_drawn", None, scene_id=scene.id, slot="scene")
    if not _scene_gap_ok(db, story):
        return _no("spacing", None, scene_id=scene.id, slot="scene")
    return _slot("scene", subject_for(story, scene), ask_for(db, story, scene), scene_id=scene.id)


def _scene_gap_ok(db: Session, story: Story) -> bool:
    """Has it been long enough since the last picture for another one?

    A story with no picture at all always passes: the first beat of a story
    wants its scene drawn whatever the count says. After that the gap is
    measured in turns since the last filed picture, so a busy scene gets a
    picture every few turns rather than every turn.
    """
    last_art = db.execute(
        select(StoryTurn.seq)
        .where(
            StoryTurn.story_id == story.id,
            StoryTurn.art.isnot(None),
            StoryTurn.art != "[]",
        )
        .order_by(StoryTurn.seq.desc())
        .limit(1)
    ).scalar_one_or_none()
    if last_art is None:
        return True
    last_turn = db.execute(
        select(StoryTurn.seq)
        .where(StoryTurn.story_id == story.id)
        .order_by(StoryTurn.seq.desc())
        .limit(1)
    ).scalar_one_or_none()
    if last_turn is None:
        return True
    return last_turn - last_art >= _SCENE_SPACING


def _slot(slot: str, subject: dict[str, Any], ask: ArtRequest, **extra: Any) -> dict[str, Any]:
    """A slot that wants a picture, in the shape `plan` reasons over."""
    return {
        "slot": slot,
        "subject": subject,
        "ask": ask,
        "reason": "would_draw",
        "message": None,
        "job": None,
        "scene_id": None,
        **extra,
    }


def _cover_slot(story: Story) -> dict[str, Any] | None:
    """The shelf picture, asked for once and never over again.

    A cover is drawn from what the story *is* — title, genre, the premise the
    person typed — and not from the last sentence, because a shelf tile that
    shows whatever was happening on turn nine is a different tile every week.
    """
    if story.cover_image:
        return None
    return _slot("cover", {"slot": "cover", "story_id": story.id}, cover_ask(story))


def _portrait_slot(db: Session, story: Story) -> dict[str, Any] | None:
    """The face of the character the story was started with.

    Only that one: a story's cast is a library of people who may or may not
    appear again, and a GPU should not draw a face the player has not met. The
    words are the character's own `appearance`, which is the field card imports
    fill and the one a person edits when the picture looks wrong.
    """
    if not story.character_id:
        return None
    character = db.get(Character, story.character_id)
    if character is None or character.portrait_ref:
        return None
    return _slot(
        "portrait",
        {"slot": "portrait", "character_id": character.id, "story_id": story.id},
        portrait_ask(character),
    )


def ask_for(db: Session, story: Story, scene: Scene) -> ArtRequest:
    """The request for a scene's illustration: its words, in the default style."""
    return ArtRequest(prompt=prompt_for(db, story, scene), shape="scene")


def cover_ask(story: Story) -> ArtRequest:
    """The request for a cover: the story's own bill, in the default style."""
    return ArtRequest(prompt=cover_prompt(story), shape="cover")


def portrait_ask(character: Character) -> ArtRequest:
    """The request for a portrait: who they are, then how they look."""
    return ArtRequest(prompt=portrait_prompt(character), shape="portrait")


def cover_prompt(story: Story) -> str:
    """Title, genre and tone, then a hold of the premise.

    The premise goes in last and trimmed: it is the longest thing about the
    story and the least pictureable, and a prompt weighs its opening tokens.
    """
    kind = ", ".join(p for p in (_flat(story.genre), _flat(story.tone)) if p)
    head = ", ".join(p for p in (_flat(story.title), kind) if p)
    premise = _clip(_flat(story.premise or ""), _PROSE_CHARS)
    return ", ".join(p for p in (head.rstrip(" .,;:"), premise) if p)


def portrait_prompt(character: Character) -> str:
    """A face, described by the person who wrote them.

    `appearance` before `summary`: a summary says what a character does, which
    a picture cannot show, while appearance is the sentence a person edits when
    the drawn face is not the one they had in mind.
    """
    kind = ", ".join(p for p in (_flat(character.summary),) if p)
    body = ", ".join(p for p in (_clip(_flat(character.appearance or ""), _PROSE_CHARS), kind) if p)
    return ", ".join(p for p in (_flat(character.name), body) if p)


def prompt_for(db: Session, story: Story, scene: Scene) -> str:
    """Scene title, place, the player as they are, and a hold of the prose.

    The narration goes in as it was written, sentence and all. Trimming its
    punctuation to make the join tidy would rewrite the thing the player just
    read, and a prompt that describes a different moment than the prose is
    exactly the mismatch that makes an illustration feel wrong. The player's
    own look goes in beside it: a premise of a beggar in a cloak drawn as a
    silver-haired heroine is the same mismatch in a picture.
    """
    place = ", ".join(p for p in (_flat(scene.title), _flat(scene.location)) if p)
    parts = [place.rstrip(" .,;:")]
    who = _player_line(db, story)
    if who:
        parts.append(who)
    mood = ", ".join(p for p in (_flat(story.genre), _flat(story.tone)) if p)
    if mood:
        parts.append(mood)
    parts.append(_prose(db, scene))
    return ", ".join(p for p in parts if p)


def _player_line(db: Session, story: Story) -> str | None:
    """The player character's name and look, when the story has one on card."""
    if not story.character_id:
        return None
    character = db.get(Character, story.character_id)
    if character is None:
        return None
    bits = [character.name]
    if character.appearance:
        bits.append(_clip(_flat(character.appearance), 160))
    return ", ".join(bits)


def subject_for(story: Story, scene: Scene) -> dict[str, Any]:
    """Where the finished picture belongs, in the shape `/images/generate` takes.

    The story id goes with the scene id so the id names the slot rather than
    only the row: two stories whose scene 1 is both called "Dawn" are still two
    pictures.
    """
    return {"slot": "scene", "story_id": story.id, "scene_id": scene.id}


async def art_after_turn(app, story_id: int) -> None:
    """Called once a turn is saved. Never raises, never delays the reply.

    A story that cannot draw is not a story that failed, so every path out of
    here is a log line. The turn is already on the player's screen by now.
    """
    try:
        with app.state.session_factory() as db:
            decision = plan(app, db, story_id)
            ask, subject = decision["ask"], decision["subject"]
    except Exception as exc:  # noqa: BLE001 — a picture never breaks a turn
        log.warning("between-turn art skipped for story %s: %s", story_id, exc)
        return

    reason = decision["reason"]
    if ask is None:
        if reason not in _QUIET:
            log.info("no picture for story %s: %s (%s)", story_id, reason, decision["message"])
        return

    slot = decision["slot"]
    try:  # the preflight talks to ComfyUI, so it goes off the event loop
        job = await asyncio.to_thread(app.state.image_jobs.start, ask, subject)
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", "art_failed")
        log.info("between-turn render refused for story %s: %s", story_id, code)
        _announce(app, story_id, "art.fail", {"slot": slot, "message": str(exc)})
        return
    # Say the intention before the render starts: the story model is about to
    # leave the card, and a player who queries now waits for a reload. The play
    # screen blocks the next turn until art.attach or art.fail arrives.
    _announce(app, story_id, "art.start", {"slot": slot, "job": job.id})
    log.info(
        "drawing the %s of story %s between turns (%s)",
        slot, story_id, job.id,
    )


def _announce(app, story_id: int, type_: str, payload: dict[str, Any]) -> None:
    """Broadcast an art intention; a socket that misses it only waits once."""
    try:
        from app.core.ws import publish_event

        with app.state.session_factory() as db:
            publish_event(db, getattr(app.state, "event_bus", None), type_, payload)
    except Exception as exc:  # noqa: BLE001 — an unwitnessed intention is still true
        log.warning("could not announce %s for story %s: %s", type_, story_id, exc)


def _open_scene(db: Session, story: Story) -> Scene | None:
    """The scene the next turn would happen in, without creating one.

    `scenes.active` would open a scene to answer, and a picture pipeline that
    invents beats is worse than one that admits it has nothing to draw.
    """
    return db.execute(
        select(Scene)
        .where(Scene.story_id == story.id, Scene.status == "open")
        .order_by(Scene.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def _clip(text: str, limit: int) -> str:
    """A prompt's worth of a longer sentence, cut at a word and never through one."""
    if len(text) <= limit:
        return text
    head, _, _ = text[:limit].rpartition(" ")
    return head or text[:limit]


def _flat(text: str | None) -> str:
    """A title typed across two lines is still one line inside a prompt."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _prose(db: Session, scene: Scene) -> str:
    """The newest narration in this scene, squeezed into a prompt's worth."""
    text = db.execute(
        select(StoryTurn.narrative)
        .where(StoryTurn.scene_id == scene.id)
        .order_by(StoryTurn.seq.desc())
        .limit(1)
    ).scalar_one_or_none()
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    return _clip(clean, _PROSE_CHARS)


def _status(app) -> dict[str, Any]:
    try:
        return app.state.comfy.client().status()
    except Exception as exc:  # noqa: BLE001 — an engine that will not say is an engine that is off
        log.info("asking the image engine failed: %s", exc)
        return {"connected": False, "error": str(exc)}


def _no(reason: str, message: str | None, **extra: Any) -> dict[str, Any]:
    return {"ask": None, "subject": None, "job": None, "scene_id": None,
            "reason": reason, "message": message, **extra}
