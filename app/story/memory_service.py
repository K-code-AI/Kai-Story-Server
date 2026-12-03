"""Memory persistence: the vector index, the store, retrieval and the after-turn jobs.

Everything about this module is shaped by one constraint: memory must improve
the story when it works and cost the story nothing when it does not. So the
embedding is optional at every step — a memory without a vector is still a
memory, retrieval falls back to keyword overlap, and a failed extraction
publishes an event instead of breaking the turn the player is waiting on.

sqlite-vec is treated the same way: an index, not a source of truth. The
canonical vectors live as JSON on `memories`, the index can be dropped and
rebuilt at any time, and if a host cannot load extensions at all the scan
runs in Python over the same rows.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.engine import vec_state
from app.db.models import Memory, ServerEvent, Setting, StoryTurn
from app.story import memory as rules

log = logging.getLogger("kai.memory")

INDEX_TABLE = "memory_vec"
DIM_KEY = "memory.index.dim"
MODEL_KEY = "memory.index.model"
CURSOR_KEY = "memory.cursor:{story_id}"

EXTRACT_EVERY_TURNS = 3  # cadence of the extraction job
EXTRACT_WINDOW_TURNS = 8  # how far back it reads
SUMMARIZE_EVERY_TURNS = 12  # a chapter-sized digest of what happened
ANN_K = 24  # candidates pulled from the index before rules rank them


# ------------------------------------------------------------------ settings


def _setting(db: Session, key: str) -> Any:
    row = db.get(Setting, key)
    return row.value if row is not None else None


def _set_setting(db: Session, key: str, value: Any) -> None:
    row = db.get(Setting, key)
    if row is None:
        db.add(Setting(key=key, value=value))
    else:
        row.value = value
    db.commit()


def cursor(db: Session, story_id: int) -> dict[str, int]:
    value = _setting(db, CURSOR_KEY.format(story_id=story_id))
    return value if isinstance(value, dict) else {}


def _set_cursor(db: Session, story_id: int, **updates: int) -> None:
    current = cursor(db, story_id)
    current.update(updates)
    _set_setting(db, CURSOR_KEY.format(story_id=story_id), current)


# --------------------------------------------------------------- vector index


def vec_available(db: Session) -> bool:
    if vec_state() != "ready":
        return False
    try:
        db.connection().exec_driver_sql("select vec_version()")
        return True
    except Exception:
        return False


def index_status(db: Session) -> dict[str, Any]:
    """What the index is, in the terms an operator needs."""
    dim = _setting(db, DIM_KEY)
    return {
        "extension": vec_state(),
        "dim": dim,
        "model": _setting(db, MODEL_KEY),
        "built": bool(dim),
    }


def ensure_index(db: Session, dim: int, model: str) -> str:
    """Create the ANN index for this vector width, or rebuild it on a change.

    Switching embedding models changes the width and the meaning of every
    vector, so the honest move is to rebuild the index rather than let two
    incompatible spaces share one table and return confident nonsense.
    """
    if not vec_available(db):
        return "unavailable"
    current = _setting(db, DIM_KEY)
    if current == dim and _setting(db, MODEL_KEY) == model:
        return "ready"
    conn = db.connection()
    exists = conn.exec_driver_sql(
        "select name from sqlite_master where type='table' and name = ?", (INDEX_TABLE,)
    ).fetchone()
    if exists is not None:
        conn.exec_driver_sql(f"drop table if exists {INDEX_TABLE}")
    conn.exec_driver_sql(
        f"create virtual table {INDEX_TABLE} using vec0("
        "memory_id integer primary key, story_id integer partition key,"
        f"embedding float[{int(dim)}])"
    )
    _set_setting(db, DIM_KEY, int(dim))
    _set_setting(db, MODEL_KEY, model or "")
    log.info("memory index rebuilt: dim=%s model=%s", dim, model)
    return "rebuilt"


def _index_write(db: Session, memory_id: int, story_id: int, vec: list[float]) -> None:
    import sqlite_vec

    conn = db.connection()
    conn.exec_driver_sql(f"delete from {INDEX_TABLE} where memory_id = ?", (memory_id,))
    conn.exec_driver_sql(
        f"insert into {INDEX_TABLE}(memory_id, story_id, embedding) values (?,?,?)",
        (memory_id, story_id, sqlite_vec.serialize_float32([float(x) for x in vec])),
    )


def _index_drop(db: Session, memory_id: int) -> None:
    if not vec_available(db):
        return
    try:
        db.connection().exec_driver_sql(f"delete from {INDEX_TABLE} where memory_id = ?", (memory_id,))
    except Exception:  # a missing index must not block a delete
        pass


def _index_search(db: Session, story_id: int, vec: list[float], k: int) -> list[int]:
    import sqlite_vec

    rows = db.connection().exec_driver_sql(
        f"select memory_id from {INDEX_TABLE}"
        " where embedding match ? and story_id = ? and k = ?",
        (sqlite_vec.serialize_float32([float(x) for x in vec]), story_id, int(k)),
    ).fetchall()
    return [int(r[0]) for r in rows]


# ------------------------------------------------------------------ embedding


async def _embed(gateway: Any, db: Session, texts: list[str]) -> tuple[list[list[float]], str]:
    """Embed or give up quietly: (vectors, model). Empty means no vectors today.

    A missing embedder is a normal state for a fresh install, not an error —
    memories still store and recall by keyword until one is configured.
    """
    if gateway is None or not texts:
        return [], ""
    try:
        profile = gateway.resolve_profile(db, "embeddings")
    except Exception:
        return [], ""
    try:
        vectors = await gateway.embed(texts)
    except Exception as exc:
        log.warning("embedding failed, storing without vectors: %s", exc)
        return [], ""
    if not vectors or len(vectors) != len(texts):
        return [], ""
    return vectors, profile.model_id


# ----------------------------------------------------------------- serialise


def memory_out(row: Memory) -> dict[str, Any]:
    return {
        "id": row.id,
        "kind": row.kind,
        "text": row.text,
        "importance": row.importance,
        "pinned": bool(row.pinned),
        "source": row.source,
        "turn_id": row.turn_id,
        "embedded": bool(row.embedding),
        "embedding_model": row.embedding_model,
        "embedding_dim": row.embedding_dim,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _publish(db: Session, bus: Any, type_: str, payload: dict[str, Any]) -> None:
    if bus is None:
        return
    from app.core.ws import publish_event

    publish_event(db, bus, type_, payload)


# ----------------------------------------------------------------- store ops


async def remember(
    db: Session,
    bus: Any,
    story_id: int,
    *,
    text: str,
    kind: str = "fact",
    importance: int = 5,
    source: str = "player",
    turn_id: int | None = None,
    gateway: Any = None,
    pinned: bool = False,
    publish: bool = True,
) -> dict[str, Any]:
    """Store one memory, or update the one this text already describes.

    The dedupe is the whole difference between a memory store and a log:
    extraction reruns must not collect paraphrases of the same fact until
    retrieval is nothing but echoes.
    """
    cleaned = rules.clean_memory({"text": text, "kind": kind, "importance": importance})
    if cleaned is None:
        return {"status": "rejected", "reason": "invalid_memory", "memory": None}

    key = rules.identity(cleaned["text"])
    existing = db.execute(
        select(Memory).where(Memory.story_id == story_id, Memory.dedupe_key == key)
    ).scalar_one_or_none()

    if existing is not None:
        # A player wrote this: the model does not get to soften it.
        if existing.source == "player" and source != "player":
            return {"status": "unchanged", "memory": memory_out(existing)}
        changed = existing.kind != cleaned["kind"] or existing.importance != cleaned["importance"]
        existing.kind = cleaned["kind"]
        existing.importance = cleaned["importance"]
        db.commit()
        db.refresh(existing)
        if publish and changed:
            _publish(db, bus, "memory.updated", {"story_id": story_id, "memory": memory_out(existing)})
        return {"status": "updated" if changed else "unchanged", "memory": memory_out(existing)}

    row = Memory(
        story_id=story_id,
        kind=cleaned["kind"],
        text=cleaned["text"],
        importance=cleaned["importance"],
        pinned=pinned,
        source=source,
        turn_id=turn_id,
        dedupe_key=key,
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    vectors, model = await _embed(gateway, db, [row.text])
    if vectors:
        _attach_vector(db, row, vectors[0], model)
    if publish:
        _publish(db, bus, "memory.created", {"story_id": story_id, "memory": memory_out(row)})
    _evict(db, bus, story_id)
    return {"status": "created", "memory": memory_out(row)}


def _attach_vector(db: Session, row: Memory, vec: list[float], model: str) -> None:
    dim = len(vec)
    state = ensure_index(db, dim, model)
    row.embedding = vec
    row.embedding_dim = dim
    row.embedding_model = model
    db.commit()
    db.refresh(row)
    if state != "unavailable":
        try:
            _index_write(db, row.id, row.story_id, vec)
        except Exception as exc:
            log.warning("memory index write failed for %s: %s", row.id, exc)


def _evict(db: Session, bus: Any, story_id: int) -> int:
    """Keep the store bounded; never evict a pin."""
    rows = list(
        db.execute(select(Memory).where(Memory.story_id == story_id)).scalars().all()
    )
    if len(rows) <= rules.MAX_MEMORIES:
        return 0
    doomed = rules.eviction_order(rows)[: len(rows) - rules.MAX_MEMORIES]
    ids = {c.id for c in doomed}
    for row in rows:
        if row.id in ids:
            _index_drop(db, row.id)
            db.delete(row)
    db.commit()
    if ids and bus is not None:
        _publish(db, bus, "memory.evicted", {"story_id": story_id, "ids": sorted(ids)})
    return len(ids)


def list_memories(
    db: Session,
    story_id: int,
    *,
    kind: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Memory]:
    stmt = select(Memory).where(Memory.story_id == story_id)
    if kind:
        stmt = stmt.where(Memory.kind == kind)
    if q:
        stmt = stmt.where(Memory.text.ilike(f"%{q}%"))
    stmt = stmt.order_by(Memory.pinned.desc(), Memory.id.desc())
    return list(db.execute(stmt.limit(max(1, min(limit, 200))).offset(max(0, offset))).scalars())


def count_memories(db: Session, story_id: int) -> int:
    return int(
        db.execute(
            select(func.count()).select_from(Memory).where(Memory.story_id == story_id)
        ).scalar_one()
    )


def get_memory(db: Session, story_id: int, memory_id: int) -> Memory | None:
    row = db.get(Memory, memory_id)
    return row if row is not None and row.story_id == story_id else None


async def update_memory(
    db: Session,
    bus: Any,
    story_id: int,
    memory_id: int,
    *,
    text: str | None = None,
    kind: str | None = None,
    importance: int | None = None,
    pinned: bool | None = None,
    gateway: Any = None,
    publish: bool = True,
) -> dict[str, Any]:
    row = get_memory(db, story_id, memory_id)
    if row is None:
        return {"status": "missing", "memory": None}

    if text is not None:
        cleaned = rules.clean_memory({"text": text, "kind": kind or row.kind, "importance": importance if importance is not None else row.importance})
        if cleaned is None:
            return {"status": "rejected", "reason": "invalid_memory", "memory": None}
        row.text = cleaned["text"]
        row.kind = cleaned["kind"]
        row.importance = cleaned["importance"]
        row.dedupe_key = rules.identity(cleaned["text"])
        row.embedding = None  # stale vector for old words
        row.embedding_dim = None
        row.embedding_model = None
        _index_drop(db, memory_id)
    else:
        if kind is not None and kind in rules.MEMORY_KINDS:
            row.kind = kind
        if importance is not None:
            row.importance = max(rules.MIN_IMPORTANCE, min(rules.MAX_IMPORTANCE, int(importance)))
    if pinned is not None:
        row.pinned = bool(pinned)

    db.commit()
    db.refresh(row)

    if row.embedding is None:
        vectors, model = await _embed(gateway, db, [row.text])
        if vectors:
            _attach_vector(db, row, vectors[0], model)
    if publish:
        _publish(db, bus, "memory.updated", {"story_id": story_id, "memory": memory_out(row)})
    return {"status": "updated", "memory": memory_out(row)}


def delete_memory(db: Session, bus: Any, story_id: int, memory_id: int, *, publish: bool = True) -> bool:
    row = get_memory(db, story_id, memory_id)
    if row is None:
        return False
    _index_drop(db, memory_id)
    db.delete(row)
    db.commit()
    if publish:
        _publish(db, bus, "memory.deleted", {"story_id": story_id, "memory_id": memory_id})
    return True


# ------------------------------------------------------------------ retrieval


def _rows_for_scan(db: Session, story_id: int, ids: list[int] | None) -> list[Memory]:
    stmt = select(Memory).where(Memory.story_id == story_id)
    if ids is not None:
        if not ids:
            return []
        stmt = stmt.where(Memory.id.in_(ids))
    return list(
        db.execute(stmt.limit(rules.MAX_BRUTE_VECTORS + 200)).scalars()
    )


async def retrieve(
    db: Session,
    story_id: int,
    query: str,
    *,
    gateway: Any = None,
    budget: int = rules.DEFAULT_BUDGET,
) -> tuple[str, dict[str, Any]]:
    """The memory block for one prompt, plus how it was produced.

    ANN narrows the field, the rules rank it, and pinned rows join regardless
    of what the index thought was relevant — a pin is not a search result.
    """
    total = count_memories(db, story_id)
    meta: dict[str, Any] = {
        "store": total,
        "used": 0,
        "approx_tokens": 0,
        "index": "none",
        "embedded": False,
    }
    if total == 0:
        return "", meta

    query_vec: list[float] | None = None
    candidates: list[rules.Candidate] = []
    dim = _setting(db, DIM_KEY)

    if gateway is not None and dim and query.strip():
        vectors, _model = await _embed(gateway, db, [query])
        if vectors:
            query_vec = vectors[0]
            meta["embedded"] = True
            try:
                hits = _index_search(db, story_id, query_vec, ANN_K)
                meta["index"] = "vec"
            except Exception as exc:
                log.warning("ann search failed, scanning: %s", exc)
                hits = None
                meta["index"] = "brute"
            pinned_ids = [
                r.id
                for r in db.execute(
                    select(Memory.id).where(Memory.story_id == story_id, Memory.pinned.is_(True))
                )
            ]
            candidates = _rows_for_scan(db, story_id, sorted(set(hits) | set(pinned_ids)))
    if not candidates:
        # No embedder, no index, or the search came up empty: rank everything
        # the story knows. Small stores make this cheap, and forgetting
        # because an optional model is missing is the worse failure.
        meta["index"] = "none"
        candidates = _rows_for_scan(db, story_id, None)

    scored = rules.select(
        [rules.Candidate.of(r) for r in candidates],
        query=query,
        query_vec=query_vec,
        budget=budget,
    )
    block = rules.render_block(scored)
    meta["used"] = len(scored)
    meta["approx_tokens"] = rules.approx_tokens(block) if block else 0
    return block, meta


# ------------------------------------------------------------- after-turn jobs


def _transcript(turns: list[StoryTurn], *, limit_chars: int = 4000) -> str:
    lines: list[str] = []
    for t in turns:
        if t.user_input:
            lines.append(f"Player: {t.user_input[:400]}")
        if t.narrative:
            lines.append(f"GM: {t.narrative[:700]}")
    text = "\n".join(lines)
    return text[-limit_chars:]


EXTRACT_SYSTEM = """You read turns from an interactive story and record what should be remembered later.

Reply with JSON only: {"memories": [{"kind": "fact|event|goal|trait", "text": "...", "importance": 1-10}]}
- One sentence each, third person, concrete.
- Record what is now true or now wanted: promises, injuries, items taken or lost, places revealed, promises broken, relationship shifts.
- Skip atmosphere, prose quality, and anything that only restates the last sentence.
- If nothing durable happened, reply {"memories": []}."""

SUMMARIZE_SYSTEM = """Summarize what has happened so far in this story, for a GM who must continue it faithfully.

Reply with JSON only: {"summary": "..."} — 4 to 6 sentences, third person, events and decisions only, no interpretation."""


async def _ask(gateway: Any, task: str, system: str, user: str, story_id: int) -> str:
    from app.ai.types import ChatMessage

    result = await gateway.generate(
        task,
        [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
        story_id=story_id,
        json_contract=True,
    )
    return getattr(result, "text", "") or ""


async def extract(db: Session, bus: Any, story_id: int, gateway: Any, *, turn_ids: list[int]) -> int:
    """Pull durable facts out of the recent window. Returns how many landed."""
    if not turn_ids:
        return 0
    turns = list(
        db.execute(
            select(StoryTurn).where(StoryTurn.id.in_(turn_ids)).order_by(StoryTurn.seq.asc())
        ).scalars()
    )
    if not turns:
        return 0
    reply = await _ask(gateway, "extraction", EXTRACT_SYSTEM, _transcript(turns), story_id)
    proposals = rules.parse_extraction(reply)
    last_turn = turns[-1].id
    created = 0
    for proposal in proposals:
        out = await remember(
            db,
            bus,
            story_id,
            text=proposal["text"],
            kind=proposal["kind"],
            importance=proposal["importance"],
            source="model",
            turn_id=last_turn,
            gateway=gateway,
            publish=False,
        )
        if out["status"] == "created":
            created += 1
            _publish(db, bus, "memory.created", {"story_id": story_id, "memory": out["memory"]})
    return created


async def summarize(db: Session, bus: Any, story_id: int, gateway: Any, turn_ids: list[int]) -> bool:
    if not turn_ids:
        return False
    turns = list(
        db.execute(
            select(StoryTurn).where(StoryTurn.id.in_(turn_ids)).order_by(StoryTurn.seq.asc())
        ).scalars()
    )
    if not turns:
        return False
    reply = await _ask(gateway, "summarize", SUMMARIZE_SYSTEM, _transcript(turns), story_id)
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        obj = json.loads(reply[start : end + 1])
    except (ValueError, TypeError):
        return False
    summary = obj.get("summary") if isinstance(obj, dict) else None
    if not isinstance(summary, str) or len(summary.strip()) < 20:
        return False
    out = await remember(
        db,
        bus,
        story_id,
        text=summary.strip(),
        kind="summary",
        importance=8,
        source="system",
        turn_id=turns[-1].id,
        gateway=gateway,
        publish=False,
    )
    if out["status"] not in {"created", "updated"}:
        return False
    _publish(db, bus, "memory.summary", {"story_id": story_id, "memory": out["memory"]})
    return True


async def run_after_turn(app: Any, story_id: int) -> dict[str, Any]:
    """The job that runs after a committed turn: extract, occasionally summarize.

    Best-effort by design. This runs after the player already has their
    narrative, so the only acceptable failure mode is a quiet one: log it,
    publish one event, and leave the story alone.
    """
    session_factory = app.state.session_factory
    bus = getattr(app.state, "event_bus", None)
    gateway = getattr(app.state, "gateway", None)
    result: dict[str, Any] = {"extracted": 0, "summarized": False}
    if gateway is None:
        return result

    try:
        with session_factory() as db:
            state = cursor(db, story_id)
            total = int(
                db.execute(
                    select(func.count(StoryTurn.id)).where(StoryTurn.story_id == story_id)
                ).scalar_one()
            )
            last_extract = int(state.get("extract", 0))
            last_summary = int(state.get("summarize", 0))
            due_extract = total - last_extract >= EXTRACT_EVERY_TURNS
            due_summary = total - last_summary >= SUMMARIZE_EVERY_TURNS
            window = [
                r[0]
                for r in db.execute(
                    select(StoryTurn.id)
                    .where(StoryTurn.story_id == story_id, StoryTurn.seq > last_extract)
                    .order_by(StoryTurn.seq.asc())
                    .limit(EXTRACT_WINDOW_TURNS)
                )
            ]
            summary_window = [
                r[0]
                for r in db.execute(
                    select(StoryTurn.id)
                    .where(StoryTurn.story_id == story_id, StoryTurn.seq > last_summary)
                    .order_by(StoryTurn.seq.asc())
                    .limit(SUMMARIZE_EVERY_TURNS)
                )
            ]
            max_seq = int(
                db.execute(
                    select(func.max(StoryTurn.seq)).where(StoryTurn.story_id == story_id)
                ).scalar_one()
                or 0
            )

        if due_extract and window:
            with session_factory() as db:
                result["extracted"] = await extract(db, bus, story_id, gateway, turn_ids=window)
                _set_cursor(db, story_id, extract=max_seq)
        if due_summary and summary_window:
            with session_factory() as db:
                result["summarized"] = await summarize(db, bus, story_id, gateway, turn_ids=summary_window)
                _set_cursor(db, story_id, summarize=max_seq)
    except Exception as exc:  # a broken memory job must never surface as a broken turn
        code = getattr(exc, "code", "memory_job_failed")
        log.warning("memory job failed for story %s: %s", story_id, exc)
        with session_factory() as db:
            _publish(
                db,
                bus,
                "memory.error",
                {"story_id": story_id, "stage": "after_turn", "code": str(code), "message": str(exc)[:300]},
            )
        result["error"] = str(code)
    return result


async def reindex(db: Session, story_id: int, gateway: Any) -> dict[str, Any]:
    """Re-embed every memory of a story with the current embedder."""
    rows = list(db.execute(select(Memory).where(Memory.story_id == story_id)).scalars())
    if not rows:
        return {"total": 0, "embedded": 0, "index": index_status(db)}
    vectors, model = await _embed(gateway, db, [r.text for r in rows])
    if not vectors:
        return {"total": len(rows), "embedded": 0, "index": index_status(db)}
    ensure_index(db, len(vectors[0]), model)
    done = 0
    for row, vec in zip(rows, vectors, strict=False):
        row.embedding = vec
        row.embedding_dim = len(vec)
        row.embedding_model = model
        db.commit()
        try:
            _index_write(db, row.id, row.story_id, vec)
            done += 1
        except Exception as exc:
            log.warning("reindex write failed for %s: %s", row.id, exc)
    return {
        "total": len(rows),
        "embedded": done,
        "index": index_status(db),
    }


def events_of(db: Session, type_: str, limit: int = 50) -> list[ServerEvent]:
    """Diagnostics helper: recent memory events, newest first."""
    return list(
        db.execute(
            select(ServerEvent)
            .where(ServerEvent.type == type_)
            .order_by(ServerEvent.seq.desc())
            .limit(limit)
        ).scalars()
    )
