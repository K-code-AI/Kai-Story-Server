"""Memory rules: what may be remembered, and exactly what the model is told.

Pure functions only — no database, no async, no embeddings call. Retrieval
policy lives here because it is the part worth arguing about, and it should
be arguable in 40 ms with no fixtures.

Two rules shape everything below. A memory is *evidence, not transcript*: the
prompt gets a short list of durable statements under a hard budget, never a
dump of the database. And a pinned memory is a user instruction: it is shown
before anything the ranking liked better, and nothing evicts it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

MEMORY_KINDS: tuple[str, ...] = ("fact", "event", "goal", "trait", "summary")
SOURCES: tuple[str, ...] = ("model", "player", "system")

MAX_TEXT = 600
MIN_IMPORTANCE = 1
MAX_IMPORTANCE = 10
MAX_MEMORIES = 400  # per story; over this the weakest non-pinned rows go
MAX_BRUTE_VECTORS = 2000  # ceiling for the no-sqlite-vec fallback scan
DEFAULT_BUDGET = 900  # ~tokens of memory one prompt may carry
MAX_BLOCK_LINES = 40
CHARS_PER_TOKEN = 4
RECENCY_HALF_LIFE_DAYS = 21.0
_IMPORTANCE_WEIGHT = 0.12
_RECENCY_WEIGHT = 0.25

HEADER = "Memory (established; do not contradict, do not restate verbatim):"


def approx_tokens(text: str) -> int:
    """Rough token count. Deliberately crude: it only has to bound a block,
    and a tokenizer dependency here would cost more than it saves."""
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def normalize_key(text: str) -> str:
    """Identity of a memory: case-, punctuation- and whitespace-insensitive.

    Extraction models repeat themselves; without a shared key every rerun
    would add a near-duplicate and retrieval would fill up with echoes.
    """
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return " ".join(s.split())[:MAX_TEXT]


def identity(text: str) -> str:
    """Storage key for a memory: a readable prefix plus a digest of the whole.

    The prefix keeps the column legible in a sqlite shell; the digest keeps
    two long memories that share an opening from overwriting each other.
    """
    key = normalize_key(text)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return f"{key[:120]}-{digest}"


def _terms(text: str) -> frozenset[str]:
    return frozenset(w for w in re.split(r"[^\w]+", normalize_key(text)) if len(w) > 2)


def cosine(a: Any, b: Any) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


def _age_days(created_at: Any, now: float | None) -> float:
    """Age in days, tolerant of every shape a timestamp arrives in."""
    if created_at is None:
        return 0.0
    if isinstance(created_at, (int, float)):
        ref = created_at if now is None else now
        return max(0.0, (ref - created_at) / 86400.0)
    try:
        stamp = created_at if created_at.tzinfo else created_at.replace(tzinfo=dt.timezone.utc)
        ref = (
            dt.datetime.now(tz=dt.timezone.utc)
            if now is None
            else dt.datetime.fromtimestamp(now, tz=dt.timezone.utc)
        )
        return max(0.0, (ref - stamp).total_seconds() / 86400.0)
    except Exception:  # a bad timestamp must never break retrieval
        return 0.0


@dataclass(frozen=True)
class Candidate:
    """A memory reduced to what ranking needs (an ORM row, or a fixture)."""

    id: int
    kind: str
    text: str
    importance: int = 5
    pinned: bool = False
    vec: tuple[float, ...] | None = None
    age_days: float = 0.0
    source: str = "model"

    @classmethod
    def of(cls, row: Any, *, now: float | None = None) -> "Candidate":
        if isinstance(row, Candidate):
            return row
        get = row.get if isinstance(row, dict) else (lambda k: getattr(row, k, None))
        vec = get("embedding")
        return cls(
            id=get("id"),
            kind=get("kind") or "fact",
            text=get("text") or "",
            importance=int(get("importance") or 5),
            pinned=bool(get("pinned")),
            vec=tuple(vec) if isinstance(vec, (list, tuple)) and vec else None,
            age_days=_age_days(get("created_at"), now),
            source=get("source") or "model",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "importance": self.importance,
            "pinned": self.pinned,
            "source": self.source,
        }


@dataclass(frozen=True)
class Scored:
    candidate: Candidate
    score: float
    why: str  # semantic | keyword | recent

    def as_dict(self) -> dict[str, Any]:
        out = self.candidate.as_dict()
        out["score"] = round(self.score, 4)
        out["why"] = self.why
        return out


def score(c: Candidate, *, query_vec: Any = None, query_terms: frozenset[str] = frozenset()) -> Scored:
    """One number per memory, from whatever signals exist.

    Semantic similarity leads when vectors are present. When they are not —
    no embedder configured, or a memory stored before one existed — keyword
    overlap stands in, so a story still remembers its own facts instead of
    quietly forgetting them because an optional model is missing.
    """
    semantic = cosine(c.vec, query_vec) if query_vec else 0.0
    if semantic > 0:
        base, why = semantic, "semantic"
    elif query_terms:
        mine = _terms(c.text)
        overlap = len(mine & query_terms) / max(1, min(len(query_terms), 6))
        base, why = min(1.0, overlap), "keyword"
    else:
        base, why = 0.0, "recent"
    importance = _IMPORTANCE_WEIGHT * ((c.importance - 5) / 5.0)
    recency = _RECENCY_WEIGHT * (0.5 ** (c.age_days / RECENCY_HALF_LIFE_DAYS))
    return Scored(c, base + importance + recency, why)


def _line(s: Scored) -> str:
    c = s.candidate
    tag = f"pinned {c.kind}" if c.pinned else c.kind
    return f"- [{tag}] {c.text}"


def select(
    candidates: list[Candidate],
    *,
    query: str = "",
    query_vec: Any = None,
    budget: int = DEFAULT_BUDGET,
    max_lines: int = MAX_BLOCK_LINES,
) -> list[Scored]:
    """Pinned first (their own order), then by score, until the budget is spent.

    The budget counts the rendered lines, so a block that is returned is a
    block that really fits in the prompt.
    """
    query_terms = frozenset() if query_vec else _terms(query)
    scored = [score(c, query_vec=query_vec, query_terms=query_terms) for c in candidates]
    scored.sort(key=lambda s: s.score, reverse=True)

    pinned = sorted(
        (s for s in scored if s.candidate.pinned),
        key=lambda s: (-s.candidate.importance, s.candidate.age_days),
    )
    rest = [s for s in scored if not s.candidate.pinned]

    out: list[Scored] = []
    used = approx_tokens(HEADER)
    for s in (*pinned, *rest):
        if len(out) >= max_lines:
            break
        cost = approx_tokens(_line(s)) + 1
        if out and used + cost > budget:
            continue  # a shorter line further down may still fit
        out.append(s)
        used += cost
    return out


def render_block(chosen: list[Scored]) -> str:
    """Render already-selected memories — what the model is actually shown."""
    if not chosen:
        return ""
    return "\n".join([HEADER, *(_line(s) for s in chosen)])


def memory_block(
    candidates: list[Candidate],
    *,
    query: str = "",
    query_vec: Any = None,
    budget: int = DEFAULT_BUDGET,
) -> str:
    """The exact text a model is shown. Empty string when there is nothing."""
    return render_block(select(candidates, query=query, query_vec=query_vec, budget=budget))


def clean_memory(raw: Any) -> dict[str, Any] | None:
    """Validate one proposed memory into storage shape, or drop it."""
    if not isinstance(raw, dict):
        return None
    text = raw.get("text")
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())[:MAX_TEXT]
    if len(text) < 8:  # "she is nice" is noise, not a memory
        return None
    kind = str(raw.get("kind") or "fact").strip().lower()
    if kind not in MEMORY_KINDS:
        kind = "fact"
    try:
        importance = int(raw.get("importance", 5))
    except (TypeError, ValueError):
        importance = 5
    importance = max(MIN_IMPORTANCE, min(MAX_IMPORTANCE, importance))
    return {"kind": kind, "text": text, "importance": importance}


def parse_extraction(raw: str) -> list[dict[str, Any]]:
    """Read an extraction reply: {"memories": [...]} → cleaned proposals.

    Strict on purpose. A half-parsed extraction invents facts, which is worse
    than extracting nothing from this window; the next window still covers
    the same turns.
    """
    if not raw:
        return []
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        obj = json.loads(raw[start : end + 1])
    except (ValueError, TypeError):
        return []
    if not isinstance(obj, dict):
        return []
    items = obj.get("memories")
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items[:20]:
        cleaned = clean_memory(item)
        if cleaned is None:
            continue
        key = normalize_key(cleaned["text"])
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def eviction_order(rows: list[Any]) -> list[Any]:
    """Rows to delete first when a story is over its memory cap.

    Never pinned: the user pinned them, so they stay even if the story has to
    sit at the cap. Otherwise low importance first, then oldest.
    """
    items = [Candidate.of(r) for r in rows]
    movable = [c for c in items if not c.pinned]
    movable.sort(key=lambda c: (c.importance, -c.age_days))
    return movable
