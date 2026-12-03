"""Memory rules: ranking, budgeting and the extraction contract.

These run in milliseconds with no database, which is the point — every
argument about what the model should be told gets settled here first.
"""

from __future__ import annotations

import datetime as dt

from app.story import memory as m


def cand(id_=1, text="The lighthouse keeper vanished on the 3rd night.", **kw):
    fields = {
        "id": id_,
        "kind": "fact",
        "text": text,
        "importance": 5,
        "pinned": False,
        "vec": None,
        "age_days": 0.0,
        "source": "model",
    }
    fields.update(kw)
    return m.Candidate(**fields)


# ------------------------------------------------------------------ primitives


def test_token_estimate_is_crude_but_never_zero():
    assert m.approx_tokens("") == 1
    assert m.approx_tokens("abcd") == 1
    assert m.approx_tokens("abcde") == 2
    assert m.approx_tokens("x" * 400) == 100


def test_identity_ignores_case_punctuation_and_spacing():
    a = m.normalize_key("  The Lamp is LIT, captain! ")
    b = m.normalize_key("the lamp is lit captain")
    assert a == b
    assert m.normalize_key("x" * 900) == m.normalize_key("x" * 800)  # capped, not unbounded


def test_identity_is_stable_for_the_same_memory_and_distinct_otherwise():
    assert m.identity("The Lamp is LIT!") == m.identity("the lamp is lit")
    a = "The bridge fell at dawn, and the garrison " + "x" * 200
    b = "The bridge fell at dawn, and the garrison " + "y" * 200
    assert m.identity(a) != m.identity(b)  # same 120-char prefix, different memory
    assert len(m.identity(a)) <= 131


def test_cosine_basics():
    assert m.cosine([1, 0], [1, 0]) == 1.0
    assert m.cosine([1, 0], [0, 1]) == 0.0
    assert m.cosine([1, 2], [1, 2, 3]) == 0.0  # dimension mismatch is not similarity
    assert m.cosine([], [1, 2]) == 0.0
    assert m.cosine([0, 0], [1, 1]) == 0.0
    assert m.cosine([3, 4], [6, 8]) == 1.0  # magnitude does not matter


def test_candidate_accepts_a_row_or_a_dict():
    class Row:
        id = 7
        kind = "goal"
        text = "Find the tide chart."
        importance = 8
        pinned = 1
        embedding = [0.5, 0.5]
        created_at = None
        source = "player"

    c = m.Candidate.of(Row())
    assert (c.id, c.kind, c.importance, c.pinned) == (7, "goal", 8, True)
    assert c.vec == (0.5, 0.5)

    d = m.Candidate.of({"id": 2, "text": "x", "embedding": None, "pinned": False})
    assert (d.kind, d.importance, d.vec, d.source) == ("fact", 5, None, "model")
    assert m.Candidate.of(c) is c  # idempotent


def test_a_bad_timestamp_cannot_break_retrieval():
    class Broken:
        tzinfo = None

        def replace(self, **_kw):
            raise RuntimeError("nope")

    assert m._age_days(Broken(), None) == 0.0
    assert m._age_days(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), None) >= 0
    assert m._age_days(1_000_000, 1_086_400) == 1.0


# ---------------------------------------------------------------------- scoring


def test_semantic_similarity_leads():
    near = cand(1, text="a", vec=[1.0, 0.0])
    far = cand(2, text="b", vec=[0.0, 1.0])
    assert m.score(near, query_vec=[1.0, 0.0]).score > m.score(far, query_vec=[1.0, 0.0]).score
    assert m.score(near, query_vec=[1.0, 0.0]).why == "semantic"


def test_keywords_stand_in_when_there_is_no_embedder():
    """No vectors must not mean no memory — the story still remembers."""
    hits = cand(1, text="The harbourmaster demands the ledger back.")
    misses = cand(2, text="Gulls argued over a fish head all morning.")
    query = "give the ledger to the harbourmaster"
    s_hit = m.score(hits, query_terms=m._terms(query))
    s_miss = m.score(misses, query_terms=m._terms(query))
    assert s_hit.why == "keyword"
    assert s_hit.score > s_miss.score


def test_importance_and_recency_nudge_without_overwhelming():
    old_boring = cand(1, text="same words here", importance=1, age_days=400)
    fresh_important = cand(2, text="same words here", importance=10, age_days=0)
    spread = m.score(fresh_important).score - m.score(old_boring).score
    assert 0 < spread < 0.8  # weight, not a veto: similarity still dominates


def test_select_prefers_pinned_over_a_better_scoring_memory():
    pinned = cand(1, text="Mira is the real harbourmaster.", importance=1, age_days=900, pinned=True)
    better = cand(2, text="A gull landed.", vec=[1.0, 0.0])
    chosen = m.select([better, pinned], query_vec=[1.0, 0.0])
    assert chosen[0].candidate.id == 1  # a pin is a user instruction, not a hint
    assert {c.candidate.id for c in chosen} == {1, 2}


def test_select_never_drops_a_pin_even_when_it_fills_the_budget():
    pins = [cand(i, text="Pinned fact number " + "x" * 40, pinned=True) for i in (1, 2, 3)]
    filler = [cand(10 + i, text="Filler " + "y" * 200) for i in range(5)]
    chosen = m.select([*pins, *filler], budget=90)
    assert {c.candidate.id for c in chosen} >= {1, 2, 3}


def test_select_respects_the_budget_and_line_cap():
    rows = [cand(i, text=f"Memory number {i}: " + "z" * 120) for i in range(40)]
    chosen = m.select(rows, budget=200)
    rendered = m.memory_block(rows, budget=200)
    assert 0 < len(chosen) < len(rows)
    assert m.approx_tokens(rendered) <= 200 + 40  # header + rounding, still bounded
    assert len(m.select(rows, max_lines=3)) == 3


def test_nothing_selected_from_an_empty_story():
    assert m.select([]) == []
    assert m.memory_block([]) == ""


# --------------------------------------------------------------- the prompt block


def test_block_reads_as_evidence_with_kind_labels():
    rows = [
        cand(1, text="Mira owes the harbourmaster.", kind="fact"),
        cand(2, text="Escape the island before dawn.", kind="goal", importance=9),
        cand(3, text="Mira burns bridges.", kind="trait", pinned=True),
    ]
    lines = m.memory_block(rows).splitlines()
    assert lines[0] == m.HEADER
    assert "- [pinned trait] Mira burns bridges." in lines
    assert "- [fact] Mira owes the harbourmaster." in lines
    assert len(lines) == 4


def test_a_tiny_budget_still_emits_one_whole_line_never_half_a_fact():
    rows = [cand(i, text="w" * 500) for i in range(3)]
    block = m.memory_block(rows, budget=10)
    assert block.startswith(m.HEADER)
    assert block.count("\n") == 1


# --------------------------------------------------------- extraction contract


def test_clean_memory_shapes_a_proposal():
    out = m.clean_memory({"text": "  The  bridge  fell. ", "kind": "EVENT", "importance": "8"})
    assert out == {"kind": "event", "text": "The bridge fell.", "importance": 8}


def test_clean_memory_drops_junk_and_clamps_numbers():
    assert m.clean_memory(None) is None
    assert m.clean_memory("a string") is None
    assert m.clean_memory({"kind": "fact"}) is None
    assert m.clean_memory({"text": "ok"}) is None  # a shrug is not a memory
    # but a player typing something short means it, so the floor stays low
    assert m.clean_memory({"text": "Mira lies."})["text"] == "Mira lies."
    assert m.clean_memory({"text": "x" * 900})["text"] == "x" * 600
    assert m.clean_memory({"text": "The gate is sealed.", "kind": "spell"})["kind"] == "fact"
    assert m.clean_memory({"text": "The gate is sealed.", "importance": 99})["importance"] == 10
    assert m.clean_memory({"text": "The gate is sealed.", "importance": "lots"})["importance"] == 5


def test_parse_extraction_reads_a_clean_reply():
    raw = (
        '{"memories":[{"kind":"fact","text":"The tide gate is sealed.","importance":7},'
        '{"kind":"goal","text":"Reach the mainland by dawn.","importance":9}]}'
    )
    out = m.parse_extraction(raw)
    assert [o["kind"] for o in out] == ["fact", "goal"]
    assert out[0]["text"] == "The tide gate is sealed."


def test_parse_extraction_tolerates_a_preamble_but_nothing_worse():
    assert len(m.parse_extraction('Sure!\n{"memories":[{"text":"The gate is sealed."}]}')) == 1
    assert m.parse_extraction("The characters remember the gate.") == []
    assert m.parse_extraction('{"memories": [{"text": broken') == []
    assert m.parse_extraction("[1,2,3]") == []
    assert m.parse_extraction('{"notes": "nothing here"}') == []
    assert m.parse_extraction("") == []


def test_parse_extraction_dedupes_and_caps():
    import json

    items = [{"text": f"A distinct remembered thing number {i}."} for i in range(40)]
    items += [{"text": "a distinct remembered thing number 1"}]  # same identity, new case
    out = m.parse_extraction(json.dumps({"memories": items}))
    assert len(out) == 20  # a runaway reply cannot flood the store
    keys = [m.normalize_key(o["text"]) for o in out]
    assert len(set(keys)) == len(keys)


# -------------------------------------------------------------------- eviction


def test_eviction_never_touches_a_pin():
    class R:
        def __init__(self, id_, importance, pinned=False):
            self.id, self.importance, self.pinned = id_, importance, pinned
            self.text, self.kind, self.source = "x", "fact", "model"
            self.embedding, self.created_at = None, None

    rows = [R(1, 1, pinned=True), R(2, 1), R(3, 9), R(4, 2)]
    assert [c.id for c in m.eviction_order(rows)] == [2, 4, 3]  # weakest first, pin stays
