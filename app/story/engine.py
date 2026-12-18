"""Story Engine v1: world prompt, context assembly, turn execution.

A turn is: player action → gateway (task=narrative) → structured
{narrative, choices, changes} persisted as a StoryTurn, streamed to WS
clients as `turn.delta` (live-only, keeps the durable log small) with durable
`turn.started` / `turn.complete` / `turn.error` for replay.

The `changes` a reply carries are proposals, never facts. They go through the
rules validator (app/story/state.py) via state_service, which commits or
refuses each one on its own and journals the verdict as a durable
`state.change`. Narrative that claims a gain the validator refused stays
exactly that: a claim.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import select

from app.core.errors import not_found
from app.core.ws import publish_event
from app.images import auto as art_service
from app.story import scenes
from app.db.models import Character, Story, StoryTurn, World, utcnow
from app.story import memory_service
from app.story import state as rules
from app.story.parser import NarrativeStreamParser
from app.story.state_service import apply_proposals, event_payload, load_doc

log = logging.getLogger("kai.story")

OPENING_ACTION = "(begin the story: set the opening scene)"

# Keep the recent transcript under this many chars (~4 chars/token, rough).
CONTEXT_CHAR_BUDGET = 20_000

SYSTEM_PROMPT = """You are the game master of an interactive story, running it for one player.

Story: {title}
{world_block}Premise: {premise}
Player character: {character}
Tone: {tone}
{scene_block}{state_block}{memory_block}
Rules:
- Write in second person ("you"), vivid but tight: 1–3 paragraphs per turn.
- Maintain continuity with everything that happened before.
- The last user message is what the player just did: answer it directly and
  concretely; never skip past it or pretend it was not said.
- Names, places and facts stay consistent with the premise, character and
  lore above; never contradict them, and never introduce a new one that
  denies an established one.
- The player's actions have concrete, fair consequences; the world reacts.
- Never write the player's dialogue or decisions for them.

The world keeps score on a server, and it does not read your prose. Only a
`changes` entry can move a number, an item or a quest. If something in this
turn should be recorded, propose it; if nothing should, send an empty list.
Allowed ops (extra keys are ignored, unknown ops are refused):
  stat.set {{name, value}}            stat.delta {{name, delta}}
  item.add {{name, qty}}              item.remove {{name, qty}}
  equip.set {{slot, item}}            quest.add {{name, note}}
  quest.status {{name, status: active|done|failed}}
  relationship.delta {{with, delta}}  flag.set {{name, value}}
  flag.clear {{name}}                 check.roll {{skill, dc}}
Never invent a dice result: when chance decides something, propose
`check.roll` with a skill name and a difficulty, and narrate whatever the
server reports next turn. The modifier comes from the stats above, not from
you: a `bonus` you type is read as a circumstance and capped. Keep changes
sparse and justified — at most 6 per turn.

Reply with ONLY a JSON object — no markdown, no code fences, no preamble;
your reply's first character must be the opening brace. Exactly:
{{"narrative": "<the story continuation>", "choices": ["<suggested action 1>", "<suggested action 2>", "<suggested action 3>"], "changes": []}}
Give 3 to 5 short, concrete choices in the player's voice. The player may also type any free-form action.
"""

REPAIR_NOTE = (
    "Your previous reply was not valid JSON. Reply again with ONLY the JSON "
    'object: {"narrative": "...", "choices": ["..."], "changes": []}'
)

# Lore shares one honest budget: pinned entries first, then the rest, and we
# say nothing rather than silently drop mid-entry.
LORE_CHAR_BUDGET = 2_000

# The state block is the one context section that must never be half-shown
# (see _state_block), so it gets its own small budget instead of eating the
# transcript's.
STATE_CHAR_BUDGET = 1_200


def _character_line(character, story: Story) -> str:
    if character is None:
        return story.character_name or "an original character of your design"
    bits = [character.name]
    for label in ("summary", "personality", "appearance"):
        value = getattr(character, label, None)
        if value:
            bits.append(f"{label.capitalize()}: {value}")
    return "; ".join(bits)


def _world_block(world, match_text: str = "") -> str:
    if world is None:
        return ""
    parts = [f"Setting: {world.name}"]
    if world.description:
        parts.append(world.description)
    if world.tech_level:
        parts.append(f"Tech level: {world.tech_level}")
    if world.magic_level:
        parts.append(f"Magic level: {world.magic_level}")
    if world.rules:
        parts.append(f"Hard world rules: {world.rules}")
    haystack = (match_text or "").casefold()

    def wanted(e):
        """Whether this entry belongs in the prompt at all.

        A trigger word means "say this when that comes up" to anybody who brings
        a book from elsewhere, so an entry with keys whose words never appeared
        is not merely last — it is silent. Sending it anyway would make trigger
        words decorative for every book small enough to fit in the budget, which
        is most of them. Pinned and constant entries override that because they
        were written to be there regardless, and an entry with no keys is
        background, because that is what every hand-written entry in this table
        has always meant.
        """
        if e.pinned or e.constant:
            return True
        keys = e.keys or []
        if not keys:
            return True
        return any(str(key).casefold() in haystack for key in keys)

    def rank(e):
        """Who gets the characters first, when there are not enough for everyone.

        Pinned, then a book's standing rules, then a keyed entry whose word is
        in the scene, then unkeyed background. Without the middle tiers a
        300-entry book would spend its characters on whichever names happen to
        sort first, which is how a lorebook stops being a lorebook.
        """
        keys = e.keys or []
        tier = (
            0 if e.pinned
            else 1 if e.constant
            else 2 if keys
            else 3
        )
        return (tier, e.sort_order if e.sort_order is not None else 100, e.id)

    entries = [
        e
        for e in (world.lore or [])
        if e.enabled is not False and wanted(e)
    ]
    kept: list[str] = []
    used = 0
    for e in sorted(entries, key=rank):
        line = f"- {e.title}: {e.content}"
        if kept and used + len(line) > LORE_CHAR_BUDGET:
            break
        kept.append(line)
        used += len(line)
    if kept:
        parts.append("Known lore:\n" + "\n".join(kept))
    return "\n".join(parts) + "\n"


def build_system_prompt(
    story: Story, world=None, character=None, state_doc=None,
    memory_block: str | None = None, scene: dict | None = None,
    match_text: str = "",
) -> str:
    return SYSTEM_PROMPT.format(
        title=story.title,
        world_block=_world_block(world, match_text),
        premise=story.premise or "An open-ended adventure; invent a compelling setting.",
        character=_character_line(character, story),
        tone=story.tone or "balanced, immersive",
        scene_block=_scene_block(scene),
        state_block=_state_block(state_doc),
        memory_block=_memory_section(memory_block),
    )


def _scene_block(scene: dict | None) -> str:
    """Where the story is right now, as the server grouped it.

    Groundwork, not direction: the model is told the place it is writing in
    and nothing more. The grouping is the server's, so a scene change is a
    fact the player or a later director decided, which keeps the model from
    wandering rooms on its own and stranding the client's background image.
    """
    if not scene:
        return ""
    label = scene.get("title") or f"Scene {scene.get('position', 1)}"
    line = f"Chapter {scene.get('chapter', 1)}, scene {scene.get('position', 1)}: {label}"
    if scene.get("location"):
        line += f" — {scene['location']}"
    return line + "\n"


def _memory_section(memory_block: str | None) -> str:
    """Recalled memories, already ranked and budgeted by the memory layer.

    The block arrives with its own header because what memories *are* is the
    memory layer's business; the prompt only has to place them.
    """
    if not memory_block:
        return ""
    return memory_block + "\n"


def _state_block(state_doc) -> str:
    """Authoritative state, phrased as the fact it is.

    An empty document adds nothing, and a document too big for its budget is
    left out whole: a truncated inventory reads like a finished one, and a
    model that believes it will narrate missing items the player still has.
    """
    if not state_doc:
        return ""
    body = rules.state_block(state_doc, budget=STATE_CHAR_BUDGET)
    if not body:
        return ""
    return "\nCurrent state (the server's record; change it only via `changes`):\n" + body + "\n"


def _canonical_assistant(t: StoryTurn) -> str:
    """Normalized transcript for context assembly. Echoing raw prose from a
    slipped turn teaches the model that prose is fine; replaying the
    canonical JSON we actually parsed keeps the contract alive."""
    if t.raw and t.raw.startswith("__error__"):
        return ""
    if t.narrative:
        return json.dumps(
            {"narrative": t.narrative, "choices": t.choices or []},
            ensure_ascii=False,
        )
    return (t.raw or "").strip()


def assemble_messages(
    story: Story, turns: list[StoryTurn], current_action: str | None = None,
    repair_from: str | None = None, world=None, character=None, state_doc=None,
    memory_block: str | None = None, scene: dict | None = None,
) -> list:
    """System + recent transcript (newest kept when trimming) + current action."""
    from app.ai.types import ChatMessage

    # Memories are context too. The transcript gives up exactly what they
    # took, so adding a memory layer cannot silently grow every prompt.
    budget = max(1_000, CONTEXT_CHAR_BUDGET - len(memory_block or ""))
    kept: list[tuple] = []
    used = 0
    for t in reversed(turns):
        assistant = _canonical_assistant(t)
        if not assistant:
            continue  # failed turns add nothing but noise
        pair = (
            ChatMessage(role="user", content=t.user_input or OPENING_ACTION),
            ChatMessage(role="assistant", content=assistant),
        )
        cost = len(pair[0].content) + len(pair[1].content)
        if kept and used + cost > budget:
            break
        kept.append(pair)
        used += cost

    # A keyed entry is worth sending when its word is on the table: in the
    # scene Kai can see, or in what the player just did. Reading the pairs we
    # actually keep, rather than the whole transcript, is the same limit a
    # lorebook's scan depth expresses — lore answers the part of the story the
    # model has in front of it, not everything that ever happened.
    match_text = " ".join(
        [*(m.content for pair in kept for m in pair), current_action or ""]
    )
    messages = [
        ChatMessage(
            role="system",
            content=build_system_prompt(
                story, world, character, state_doc, memory_block, scene, match_text
            ),
        )
    ]
    for user_m, asst_m in reversed(kept):
        messages.append(user_m)
        messages.append(asst_m)
    if current_action is not None:
        messages.append(ChatMessage(role="user", content=current_action))
    if repair_from is not None:
        messages.append(ChatMessage(role="assistant", content=repair_from[:2000]))
        messages.append(ChatMessage(role="user", content=REPAIR_NOTE))
    return messages


# Per-story serialization: two clients of one story never interleave turns.
_LOCKS: dict[int, asyncio.Lock] = {}


def _lock_for(story_id: int) -> asyncio.Lock:
    lock = _LOCKS.get(story_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[story_id] = lock
    return lock


async def play_turn(app, story_id: int, user_input: str | None, user_id: int) -> StoryTurn:
    """Execute one story turn end-to-end and return the persisted turn."""
    async with _lock_for(story_id):
        return await _play_turn_inner(app, story_id, user_input, user_id)


async def _play_turn_inner(app, story_id: int, user_input: str | None, user_id: int) -> StoryTurn:
    session_factory = app.state.session_factory
    bus = app.state.event_bus
    gateway = app.state.gateway

    async def publish(type_: str, payload: dict) -> None:
        with session_factory() as pdb:
            publish_event(pdb, bus, type_, payload)

    async def broadcast(type_: str, payload: dict) -> None:
        # Ephemeral envelope: seq=None — deltas are live-only, never replayed.
        await bus.broadcast(
            {"seq": None, "type": type_, "payload": payload, "ts": utcnow().isoformat()}
        )

    # Recall first, and on a session of its own: retrieval may call an
    # embedder, and no network round-trip belongs inside the transaction that
    # is about to write this turn.
    memory_block, memory_meta = await _recall(app, story_id, user_input)

    with session_factory() as db:
        story = db.get(Story, story_id)
        if story is None:
            raise not_found("story_not_found", "No such story")
        world = db.get(World, story.world_id) if story.world_id else None
        character = db.get(Character, story.character_id) if story.character_id else None
        prev_turns = list(
            db.execute(
                select(StoryTurn).where(StoryTurn.story_id == story_id).order_by(StoryTurn.seq)
            ).scalars()
        )
        seq = len(prev_turns)
        action = user_input if user_input else OPENING_ACTION
        scene_for_prompt = scenes.prompt_hint(*scenes.active(db, story))
        turn = StoryTurn(story_id=story_id, seq=seq, user_input=action, narrative="", choices=[], raw="")
        scenes.assign_turn(db, story, turn)
        db.add(turn)
        db.commit()
        turn_id = turn.id
        where = scenes.progress(db, story_id)
        # Read the state as it stands BEFORE this turn: the model proposes
        # against the world the player is standing in, not against a world
        # half-updated by its own guesses.
        state_doc, _revision = load_doc(db, story_id)
        messages = assemble_messages(
            story,
            prev_turns,
            current_action=action,
            world=world,
            character=character,
            state_doc=state_doc,
            memory_block=memory_block,
            scene=scene_for_prompt,
        )

    await publish(
        "turn.started",
        {
            "story_id": story_id,
            "turn_id": turn_id,
            "seq": seq,
            "user_input": action,
            "scene": where,
        },
    )

    async def on_delta(text: str) -> None:
        await broadcast("turn.delta", {"story_id": story_id, "turn_id": turn_id, "text": text})

    await _gpu_wake(app, story_id, publish)

    with _gpu_turn(app, story_id):
        try:
            raw, narrative, choices, model, dropped, proposals = await _generate(
                gateway, story_id, user_id, messages, on_delta
            )
        except Exception as exc:  # BackendError etc.: surface, never crash the loop
            code = getattr(exc, "code", "generation_failed")
            message = getattr(exc, "message", str(exc))
            log.warning("story %s turn %s failed: %s", story_id, turn_id, message)
            with session_factory() as db:
                t = db.get(StoryTurn, turn_id)
                t.raw = f"__error__:{message[:500]}"
                db.commit()
                db.refresh(t)
            await publish(
                "turn.error",
                {"story_id": story_id, "turn_id": turn_id, "code": code, "message": message},
            )
            return t

    with session_factory() as db:
        t = db.get(StoryTurn, turn_id)
        t.raw = raw
        t.narrative = narrative
        t.choices = choices
        t.model = model
        story_row = db.get(Story, story_id)
        story_row.updated_at = utcnow()
        db.commit()
        db.refresh(t)

    # Prose is already saved; now the proposals are judged. A refusal cannot
    # take the sentence back — the model wrote it and the player read it — so
    # the verdicts travel with turn.complete and the client can say plainly
    # "that did not happen" instead of letting a fake gain stand.
    with session_factory() as db:
        verdicts = apply_proposals(
            db, bus, story_id, proposals, origin="model", turn_id=turn_id, publish=False
        )

    await publish(
        "turn.complete",
        {
            "story_id": story_id,
            "turn_id": turn_id,
            "seq": seq,
            "narrative": narrative,
            "choices": choices,
            "model": model,
            "dropped_params": dropped,
            "changes": [v.as_dict() for v in verdicts],
            "memory": memory_meta,
            "scene": where,
        },
    )
    for i, v in enumerate(verdicts):
        await publish("state.change", event_payload(story_id, turn_id, "model", i, v))
    _schedule_memory(app, story_id)
    _schedule_art(app, story_id)
    return t


async def _recall(app, story_id: int, user_input: str | None) -> tuple[str, dict]:
    """What memory offers for this turn. Never raises.

    A story with no memories, no embedder, or a broken index has to play
    exactly like a story from before memory existed, so every failure here is
    a warning and an empty block.
    """
    empty = {"store": 0, "used": 0, "approx_tokens": 0, "index": "none", "embedded": False}
    try:
        with app.state.session_factory() as db:
            last = db.execute(
                select(StoryTurn.narrative)
                .where(StoryTurn.story_id == story_id)
                .order_by(StoryTurn.seq.desc())
                .limit(1)
            ).scalar_one_or_none()
            query = "\n".join(x for x in ((user_input or "").strip(), (last or "")[-500:]) if x)
            if not query:
                return "", empty
            block, meta = await memory_service.retrieve(
                db, story_id, query, gateway=app.state.gateway
            )
            return block, meta
    except Exception as exc:
        log.warning("memory recall skipped for story %s: %s", story_id, exc)
        return "", empty


# asyncio keeps only weak references to running tasks, and a garbage-collected
# extraction job looks exactly like a memory system that never writes anything.
_JOBS: set[asyncio.Task] = set()


@contextmanager
def _gpu_turn(app, story_id: int) -> Iterator[None]:
    """Tell the GPU scheduler a turn holds the card, for as long as it does.

    The scheduler exists so a picture can ask "is somebody mid-sentence?"
    without the story having to know anything about pictures. It only needs the
    truth about the window, which is this function: in before the first token,
    out after the last one, including the paths where the turn fell over.
    """
    gpu = getattr(app.state, "gpu", None)
    if gpu is None:  # a Server built without the scheduler plays stories anyway
        yield
        return
    gpu.turn_started(story_id)
    try:
        yield
    finally:
        gpu.turn_finished(story_id)


async def _gpu_wake(app, story_id: int, publish) -> None:
    """Bring a parked story model back before asking it for a turn.

    Under `image-first` and `serialize` the model is off the card because art
    wanted it, and the turn that follows is where the player would otherwise
    just find out. The wait is measured and said out loud: a reload is minutes
    on a cold disk, and a spinner that hides that teaches the player that Kai is
    slow, which is a lie about a disk. Blocking, so it goes off the loop.
    """
    gpu = getattr(app.state, "gpu", None)
    if gpu is None:
        return
    try:
        wake = await asyncio.to_thread(gpu.wake_for_story)
    except Exception:  # noqa: BLE001 — a turn must not die on the scheduler's arithmetic
        log.warning("gpu wake failed before story %s", story_id, exc_info=True)
        return
    if wake.get("woke"):
        await publish("gpu.wake", {"story_id": story_id, **wake})


def _schedule_memory(app, story_id: int) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # no loop: a sync caller, e.g. a script
        return
    task = loop.create_task(memory_service.run_after_turn(app, story_id))
    _JOBS.add(task)
    task.add_done_callback(_JOBS.discard)


def _schedule_art(app, story_id: int) -> None:
    """Draw the scene that is on screen, while the player reads what just happened.

    Same shape as the memory job and for the same reason: the turn is over, the
    reply is sent, and anything still owed happens on its own. Art waits for
    nothing here and nothing here waits for it — a story with an image engine
    switched off plays exactly like one with no engine at all.
    """
    if not hasattr(app.state, "image_jobs"):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # no loop: a sync caller, e.g. a script
        return
    task = loop.create_task(art_service.art_after_turn(app, story_id))
    _JOBS.add(task)
    task.add_done_callback(_JOBS.discard)


async def _generate(gateway, story_id: int, user_id: int | None, messages: list, on_delta):
    """Stream + parse; one repair retry when the model breaks the contract."""
    raw_parts: list[str] = []
    parser = NarrativeStreamParser()
    model: str | None = None
    dropped: list[str] = []

    async for kind, payload in gateway.generate_stream(
        "narrative", messages, story_id=story_id, user_id=user_id,
        json_contract=True,
    ):
        if kind == "resolved":
            model = payload.model
            dropped = payload.dropped_params
        elif kind == "delta":
            raw_parts.append(payload)
            visible = parser.feed(payload)
            if visible:
                await on_delta(visible)

    raw = "".join(raw_parts)
    parsed = parser.finish(raw)

    if raw and not parsed.valid_json:
        retry_msgs = assemble_messages_from(messages, raw)
        raw2_parts: list[str] = []
        async for kind, payload in gateway.generate_stream(
            "narrative", retry_msgs, story_id=story_id, user_id=user_id,
            json_contract=True,
        ):
            if kind == "delta":
                raw2_parts.append(payload)
        raw2 = "".join(raw2_parts)
        parsed2 = NarrativeStreamParser().finish(raw2)
        if parsed2.narrative and (
            parsed2.valid_json or len(parsed2.narrative) > len(parsed.narrative)
        ):
            return raw2, parsed2.narrative, parsed2.choices, model, dropped, parsed2.changes

    return raw, parsed.narrative, parsed.choices, model, dropped, parsed.changes


def assemble_messages_from(messages: list, bad_output: str) -> list:
    """Repair prompt: same context + the bad output + a strict note."""
    from app.ai.types import ChatMessage

    return list(messages) + [
        ChatMessage(role="assistant", content=bad_output[:2000]),
        ChatMessage(role="user", content=REPAIR_NOTE),
    ]
