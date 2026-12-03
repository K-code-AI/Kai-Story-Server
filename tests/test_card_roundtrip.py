"""Rules for character cards: PNG chunks, spec versions, lossless round-trip.

The PNG oracle here is a file we build ourselves with real CRCs, plus cards
hand-written from the V1/V2/V3 specs. Anything a real card can contain that we
do not model has to come back out unchanged — that promise is the whole point
of these tests, so most of them assert on equality of the data dict rather
than on fields Kai happens to use.
"""

from __future__ import annotations

import base64
import json
import zlib
from types import SimpleNamespace

import pytest

from app.io_adapters import cards, png


# ------------------------------------------------------------------ fixtures


def v1_card() -> dict:
    return {
        "name": "Mira",
        "description": "A lighthouse keeper who counts ships.",
        "personality": "Patient, literal.",
        "scenario": "A fog-bound island.",
        "first_mes": "You came on the last boat.",
        "mes_example": "<START>\n{{user}}: Hello\n{{char}}: Hello.",
    }


def v2_card() -> dict:
    return {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            **v1_card(),
            "name": "Sable",
            "creator_notes": "Say hi to the cat.",
            "system_prompt": "{{original}} Be terse.",
            "post_history_instructions": "Stay in scene.",
            "alternate_greetings": ["Second opener.", "Third opener."],
            "tags": ["cat", "noir"],
            "creator": "K",
            "character_version": "1.2",
            "extensions": {"kai_test": {"keep": True}},
            "character_book": {
                "name": "Sable lore",
                "entries": [
                    {"keys": ["alley"], "content": "The alley smells of rain.",
                     "extensions": {}, "enabled": True, "insertion_order": 10}
                ],
                "extensions": {},
            },
        },
    }


def v3_card() -> dict:
    data = {
        **v2_card()["data"],
        "name": "Vesper",
        "nickname": "Ves",
        "assets": [{"type": "icon", "uri": "embeded://icon.png", "name": "icon", "ext": "png"}],
        "source": ["https://example.test/vesper"],
        "group_only_greetings": ["Group opener."],
        "creation_date": 1700000000,
        "modification_date": 1700000001,
        "creator_notes_multilingual": {"ja": "こんにちは"},
    }
    return {"spec": "chara_card_v3", "spec_version": "3.0", "data": data}


def b64(obj: dict) -> bytes:
    return base64.b64encode(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def base_png() -> bytes:
    return png.blank_png("base", size=8)


# ---------------------------------------------------------------- png layer


def test_a_generated_png_walks_and_ends_at_iend():
    found = png.chunks(base_png())
    assert [c.type for c in found] == ["IHDR", "IDAT", "IEND"]


def test_text_round_trips_through_a_real_chunk():
    wrote = png.set_text(base_png(), "chara", b"hello")
    assert png.find_text(wrote, "chara") == b"hello"
    # The picture itself is untouched: same IDAT bytes, no re-encoding.
    assert [c.data for c in png.chunks(base_png()) if c.type == "IDAT"] == [
        c.data for c in png.chunks(wrote) if c.type == "IDAT"
    ]


def test_writing_twice_leaves_one_copy_not_two():
    once = png.set_text(base_png(), "chara", b"one")
    twice = png.set_text(once, "chara", b"two")
    keys = [key for key, _ in png.data_chunks_text(twice)]
    assert keys.count("chara") == 1
    assert png.find_text(twice, "chara") == b"two"


def test_removing_a_keyword_clears_it_without_touching_others():
    both = png.set_text(png.set_text(base_png(), "chara", b"a"), "ccv3", b"b")
    cleared = png.set_text(both, "chara", None)
    assert png.find_text(cleared, "chara") is None
    assert png.find_text(cleared, "ccv3") == b"b"


def test_a_new_text_chunk_sits_after_the_image_and_before_iend():
    wrote = png.set_text(base_png(), "chara", b"x")
    order = [c.type for c in png.chunks(wrote)]
    assert order == ["IHDR", "IDAT", "tEXt", "IEND"]


def test_chunks_we_never_heard_of_survive_the_rewrite():
    iend = png.encode_chunk("IEND", b"")
    weird = png.encode_chunk("prIv", b"private data")  # lowercase 'r' = ancillary
    staged = base_png()[: -len(iend)] + weird + iend
    assert [c.type for c in png.chunks(staged)] == ["IHDR", "IDAT", "prIv", "IEND"]

    rewrote = png.set_text(staged, "chara", b"card")
    types = [c.type for c in png.chunks(rewrote)]
    assert "prIv" in types
    assert png.chunks(rewrote)[types.index("prIv")].data == b"private data"


def test_not_a_png_is_refused_rather_than_repaired():
    with pytest.raises(png.PngError) as err:
        png.chunks(b"GIF89a" + b"\x00" * 40)
    assert err.value.code == "not_a_png"


def test_a_cut_file_is_reported_as_truncated():
    good = png.set_text(base_png(), "chara", b"x" * 200)
    with pytest.raises(png.PngError) as err:
        png.chunks(good[: len(good) - 50])
    assert err.value.code == "truncated_png"


def test_a_bad_crc_stops_the_read():
    good = png.set_text(base_png(), "chara", b"payload")
    broken = bytearray(good)
    broken[-1] ^= 0xFF  # IEND's CRC
    with pytest.raises(png.PngError) as err:
        png.chunks(bytes(broken))
    assert err.value.code == "bad_crc"


def test_an_absurd_chunk_length_is_refused_before_allocating():
    forged = png.SIGNATURE + (999 * 1024 * 1024).to_bytes(4, "big") + b"IEND" + b"\x00" * 4
    with pytest.raises(png.PngError) as err:
        png.chunks(forged)
    assert err.value.code == "chunk_too_large"


def test_a_junk_text_chunk_does_not_hide_a_valid_card():
    junk = png.encode_chunk("tEXt", b"no-null-separator")
    staged = base_png()[: -len(png.encode_chunk("IEND", b""))] + junk + png.encode_chunk("IEND", b"")
    with_card = png.set_text(staged, "chara", b"found me")
    assert png.find_text(with_card, "chara") == b"found me"


# ----------------------------------------------------------- json / versions


def test_a_bare_v1_card_is_recognised_and_flagged():
    doc = cards.decode_payload(v1_card())
    assert doc.spec == cards.SPEC_V1
    assert doc.data["name"] == "Mira"
    assert "v1_card_no_metadata" in doc.warnings


def test_v2_and_v3_are_told_apart_by_the_envelope():
    assert cards.decode_payload(v2_card()).spec == cards.SPEC_V2
    assert cards.decode_payload(v3_card()).spec == cards.SPEC_V3


def test_base64_json_and_a_dict_all_decode_to_the_same_card():
    from_json = cards.decode_payload(v3_card())
    from_b64 = cards.decode_payload(b64(v3_card()))
    assert from_b64.data == from_json.data
    assert from_b64.spec == from_json.spec


def test_a_non_ascii_name_survives_the_utf8_base64_trip():
    card = v3_card()
    card["data"]["name"] = "vesper 夜"
    doc = cards.decode_payload(b64(card))
    assert doc.data["name"] == "vesper 夜"


def test_a_newer_spec_version_is_read_with_a_warning_not_rejected():
    card = v3_card()
    card["spec_version"] = "4.0"
    doc = cards.decode_payload(card)
    assert doc.data["name"] == "Vesper"
    assert "spec_newer_than_supported" in doc.warnings


def test_garbage_is_refused_with_a_code():
    for raw, code in ((b"", "empty_card"), (b"not json", "undecodable_card"),
                      (b'{"name": [', "invalid_json"), (b"[1,2]", "invalid_card")):
        with pytest.raises(cards.CardError) as err:
            cards.decode_payload(raw)
        assert err.value.code == code


# ------------------------------------------------------------- png <-> card


def test_a_v2_card_is_read_from_the_chara_chunk():
    in_png = png.set_text(base_png(), cards.CHUNK_V2, b64(v2_card()))
    doc = cards.card_from_png(in_png)
    assert doc.spec == cards.SPEC_V2
    assert doc.data["name"] == "Sable"
    assert doc.source_chunk == cards.CHUNK_V2


def test_a_v3_card_is_read_from_the_ccv3_chunk():
    in_png = png.set_text(base_png(), cards.CHUNK_V3, b64(v3_card()))
    doc = cards.card_from_png(in_png)
    assert doc.spec == cards.SPEC_V3
    assert doc.data["nickname"] == "Ves"


def test_ccv3_wins_when_a_file_carries_both_chunks():
    both = png.set_text(png.set_text(base_png(), cards.CHUNK_V2, b64(v2_card())), cards.CHUNK_V3, b64(v3_card()))
    doc = cards.card_from_png(both)
    assert doc.data["name"] == "Vesper"


def test_a_broken_ccv3_falls_back_to_chara_and_says_so():
    both = png.set_text(png.set_text(base_png(), cards.CHUNK_V2, b64(v2_card())), cards.CHUNK_V3, b"%%%")
    doc = cards.card_from_png(both)
    assert doc.data["name"] == "Sable"
    assert any(w.startswith("ccv3_unreadable") for w in doc.warnings)


def test_a_png_without_a_card_is_not_a_card():
    with pytest.raises(cards.CardError) as err:
        cards.card_from_png(base_png())
    assert err.value.code == "no_card_in_png"


# --------------------------------------------------------------- round trip


def test_a_v3_card_written_then_read_back_is_the_same_card():
    original = cards.decode_payload(v3_card())
    wrote = cards.png_with_card(base_png(), original, cards.SPEC_V3)
    again = cards.card_from_png(wrote)
    assert again.spec == cards.SPEC_V3
    assert again.data == original.data


def test_a_v2_card_survives_a_v3_export_and_back():
    original = cards.decode_payload(v2_card())
    wrote = cards.png_with_card(base_png(), original, cards.SPEC_V3)
    again = cards.card_from_png(wrote)
    assert again.data == original.data
    # Backfill means a V2-only reader can still open the file.
    assert png.find_text(wrote, cards.CHUNK_V2) is not None


def test_exporting_v3_as_v2_carries_the_warning_the_spec_asks_for():
    original = cards.decode_payload(v3_card())
    wrote = cards.png_with_card(base_png(), original, cards.SPEC_V2)
    chunk = png.find_text(wrote, cards.CHUNK_V2)
    payload = json.loads(base64.b64decode(chunk))
    assert payload["spec"] == "chara_card_v2"
    assert cards.BACKFILL_WARNING in payload["data"]["creator_notes"]
    # The stale V3 copy is gone, or a reader would ignore our downgrade.
    assert png.find_text(wrote, cards.CHUNK_V3) is None


def test_fields_kai_has_no_column_for_come_back_unchanged():
    card = v3_card()
    card["data"]["x_mystery"] = {"nested": [1, 2, {"deep": "value"}]}
    card["data"]["extensions"]["foreign_tool"] = {"setting": 3}
    original = cards.decode_payload(card)
    wrote = cards.png_with_card(base_png(), original, cards.SPEC_V3)
    again = cards.card_from_png(wrote)
    assert again.data["x_mystery"] == {"nested": [1, 2, {"deep": "value"}]}
    assert again.data["extensions"]["foreign_tool"] == {"setting": 3}


def test_a_card_book_is_carried_not_consumed():
    doc = cards.decode_payload(v2_card())
    assert "character_book" in doc.unacted
    wrote = cards.png_with_card(base_png(), doc, cards.SPEC_V3)
    again = cards.card_from_png(wrote)
    assert again.data["character_book"]["entries"][0]["content"] == "The alley smells of rain."


# ------------------------------------------------------------ our own columns


def test_card_fields_land_in_the_right_columns():
    fields = cards.character_fields(cards.decode_payload(v3_card()))
    assert fields["name"] == "Vesper"
    assert fields["summary"] == v2_card()["data"]["description"]
    assert fields["greeting"] == "You came on the last boat."
    assert fields["tags"] == ["cat", "noir"]
    assert fields["source"] == "card_v3"
    assert fields["example_dialogs"].startswith("<START>")


def test_a_name_longer_than_the_column_is_trimmed_not_rejected():
    card = v3_card()
    card["data"]["name"] = "n" * 500
    fields = cards.character_fields(cards.decode_payload(card))
    assert len(fields["name"]) == cards.MAX_NAME


def test_non_string_tags_are_dropped_rather_than_stringified_weirdly():
    card = v3_card()
    card["data"]["tags"] = ["fine", {"no": 1}, None, 3]
    fields = cards.character_fields(cards.decode_payload(card))
    assert fields["tags"] == ["fine", "3"]


def test_an_edit_in_kai_reaches_the_export_without_losing_the_rest():
    doc = cards.decode_payload(v3_card())
    meta = cards.source_meta_for(doc, portrait="cards/vesper.png")
    character = SimpleNamespace(
        name="Vesper Renamed", summary="Rewritten.", personality=None,
        greeting=None, example_dialogs=None, tags=["edited"], source_meta=meta,
    )
    exported = cards.build_doc(character, cards.SPEC_V3)
    wrote = cards.png_with_card(cards.placeholder_png("Vesper"), exported, cards.SPEC_V3)
    again = cards.card_from_png(wrote)
    assert again.data["name"] == "Vesper Renamed"
    assert again.data["description"] == "Rewritten."
    assert again.data["first_mes"] == ""
    assert again.data["tags"] == ["edited"]
    # Fields Kai never shows are still there.
    assert again.data["assets"][0]["uri"] == "embeded://icon.png"
    assert again.data["creation_date"] == 1700000000


def test_exporting_a_manual_character_still_makes_a_valid_card():
    character = SimpleNamespace(
        name="Nobody", summary=None, personality=None, greeting=None,
        example_dialogs=None, tags=[], source_meta={},
    )
    doc = cards.build_doc(character, cards.SPEC_V2)
    payload = json.loads(cards.encode_payload(doc))
    assert payload["spec"] == "chara_card_v2"
    assert payload["data"]["name"] == "Nobody"
    assert payload["data"]["extensions"] == {}


def test_a_placeholder_png_is_a_real_png():
    data = cards.placeholder_png("Vesper")
    assert png.is_png(data)
    assert png.chunks(data)[-1].type == "IEND"
    idat = [c.data for c in png.chunks(data) if c.type == "IDAT"][0]
    assert zlib.decompress(idat)  # the picture is real deflate data


def test_crc_constant_matches_zlib():
    assert png.encode_chunk("IEND", b"")[-4:] == zlib.crc32(b"IEND").to_bytes(4, "big")
