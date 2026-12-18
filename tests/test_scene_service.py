"""The scene grouping (app/story/scenes.py) against a real session.

No HTTP here: chapters and scenes are a data-shape problem, and the things I
most want to catch are shape bugs — a second Chapter 1, a turn filed under a
scene that already ended, a numbering that collides inside one chapter. Those
are cheaper and clearer to prove by calling the module directly.
"""

from __future__ import annotations

import pytest

from app.db.engine import session_scope
from app.db.models import Chapter, Scene, Story, StoryTurn, User
from app.story import scenes


@pytest.fixture()
def db(app_obj):
    with session_scope(app_obj.state.session_factory) as session:
        owner = User(username="keeper", password_hash="x", role="admin")
        session.add(owner)
        session.flush()
        session.add(Story(owner_id=owner.id, title="Harbour Lights"))
        session.commit()
        yield session


def story(db) -> Story:
    return db.query(Story).order_by(Story.id).first()


def turn(db, story_id: int, seq: int) -> StoryTurn:
    t = StoryTurn(story_id=story_id, seq=seq, narrative="ok", raw="")
    db.add(t)
    db.flush()
    return t


# ------------------------------------------------------------------- starting


def test_a_story_gets_one_chapter_and_one_scene_however_often_we_ask(db):
    s = story(db)
    first_chapter, first_scene = scenes.ensure_outline(db, s)
    scenes.ensure_outline(db, s)
    scenes.ensure_outline(db, s)
    assert scenes.ensure_outline(db, s)[0].id == first_chapter.id
    assert scenes.ensure_outline(db, s)[1].id == first_scene.id
    assert db.query(Chapter).count() == 1
    assert db.query(Scene).count() == 1
    assert first_chapter.title == "Chapter 1"


def test_progress_on_an_untouched_story_is_zero_not_an_error(db):
    assert scenes.progress(db, story(db).id) == {
        "chapter": 0,
        "chapter_title": None,
        "scene": 0,
        "scene_id": None,
        "scene_title": None,
        "scene_location": None,
        "scene_background_ref": None,
        "latest_art_ref": None,
        "latest_art_slot": None,
        "turns": 0,
    }


def test_the_first_turn_lands_in_the_scene_that_was_just_opened(db):
    s = story(db)
    t = turn(db, s.id, 0)
    scenes.assign_turn(db, s, t)
    assert t.scene_id == scenes.current_scene(db, s.id).id


# ------------------------------------------------------------------- numbering


def test_scenes_number_within_their_chapter_not_across_the_story(db):
    s = story(db)
    scenes.ensure_outline(db, s)
    second = scenes.open_scene(db, s, title="The quay")
    third = scenes.open_scene(db, s, title="Back to the quay")
    assert [second.position, third.position] == [2, 3]
    chapter = scenes.current_chapter(db, s.id)
    assert {x.chapter_id for x in (second, third)} == {chapter.id}


def test_a_new_chapter_restarts_scene_numbering_and_closes_the_old_one(db):
    s = story(db)
    first_chapter, _ = scenes.ensure_outline(db, s)
    scenes.open_scene(db, s, title="The quay")
    second = scenes.next_chapter(db, s, title="Ash")

    assert second.position == 2 and second.title == "Ash"
    assert scenes.current_scene(db, s.id).position == 1
    assert scenes.current_scene(db, s.id).chapter_id == second.id
    db.refresh(first_chapter)
    assert first_chapter.status == "closed"
    for scene in db.query(Scene).filter_by(chapter_id=first_chapter.id):
        assert scene.status == "closed"


def test_titles_are_defaulted_from_position_not_left_blank(db):
    s = story(db)
    scenes.ensure_outline(db, s)
    assert scenes.next_chapter(db, s).title == "Chapter 2"
    assert scenes.next_chapter(db, s, title="  Salt  ").title == "Salt"


# --------------------------------------------------------------- between beats


def test_a_turn_after_the_last_scene_closed_opens_a_new_beat(db):
    """A closed scene is an ending, not a filing cabinet.

    The player closed the scene and kept playing; putting that prose inside
    the scene they ended would make the transcript lie about where it happened.
    """
    s = story(db)
    _, first = scenes.ensure_outline(db, s)
    scenes.close_scene(db, first)
    t = turn(db, s.id, 1)
    scenes.assign_turn(db, s, t)

    assert t.scene_id is not None and t.scene_id != first.id
    assert db.get(Scene, t.scene_id).status == "open"
    assert db.get(Scene, t.scene_id).position == 2


def test_nothing_is_open_between_a_close_and_the_next_scene(db):
    s = story(db)
    _, first = scenes.ensure_outline(db, s)
    scenes.close_scene(db, first)
    assert scenes.current_scene(db, s.id) is None
    assert scenes.progress(db, s.id)["scene"] == 0


def test_closing_twice_is_not_a_second_ending(db):
    s = story(db)
    _, first = scenes.ensure_outline(db, s)
    scenes.close_scene(db, first)
    again = scenes.close_scene(db, first)
    assert again is first and again.status == "closed"


# ----------------------------------------------------------------------- reads


def test_the_outline_nests_scenes_under_chapters_in_order(db):
    s = story(db)
    scenes.ensure_outline(db, s)
    scenes.open_scene(db, s, title="The quay")
    scenes.next_chapter(db, s, title="Ash")
    outline = scenes.outline(db, s.id)

    assert [c["position"] for c in outline] == [1, 2]
    assert [sc["title"] for sc in outline[0]["scenes"]] == [None, "The quay"]
    assert len(outline[1]["scenes"]) == 1


def test_prompt_hint_says_where_we_are_and_nothing_more(db):
    s = story(db)
    chapter, scene = scenes.ensure_outline(db, s)
    scene.location = "Docking bay 7"
    hint = scenes.prompt_hint(chapter, scene)
    assert hint == {"chapter": 1, "position": 1, "title": None, "location": "Docking bay 7"}


def test_a_scene_cannot_be_opened_inside_another_stories_chapter(db):
    other = Story(owner_id=story(db).owner_id, title="Elsewhere")
    db.add(other)
    db.flush()
    foreign_chapter, _ = scenes.ensure_outline(db, other)

    with pytest.raises(ValueError):
        scenes.open_scene(db, story(db), chapter_id=foreign_chapter.id)


# ------------------------------------------------------------------ the shelf


def _extra_story(db, title):
    s = Story(owner_id=story(db).owner_id, title=title)
    db.add(s)
    db.flush()
    return s


def test_the_shelf_says_what_one_story_would_say(db):
    untouched = story(db)

    playing = _extra_story(db, "Playing")
    scenes.ensure_outline(db, playing)
    scenes.assign_turn(db, playing, turn(db, playing.id, 1))
    scenes.assign_turn(db, playing, turn(db, playing.id, 2))

    between = _extra_story(db, "Between")
    scenes.ensure_outline(db, between)
    scenes.open_scene(db, between, title="The quay", location="Dockside")
    scenes.close_scene(db, scenes.current_scene(db, between.id))

    onward = _extra_story(db, "Onward")
    scenes.ensure_outline(db, onward)
    scenes.next_chapter(db, onward, title="Ash")

    ids = [untouched.id, playing.id, between.id, onward.id]
    batched = scenes.progress_many(db, ids)

    assert batched == {i: scenes.progress(db, i) for i in ids}
    assert batched[untouched.id]["chapter"] == 0
    assert batched[playing.id]["scene"] == 1 and batched[playing.id]["turns"] == 2
    assert batched[between.id]["chapter"] == 1 and batched[between.id]["scene"] == 0
    assert batched[onward.id]["chapter_title"] == "Ash"
    assert batched[onward.id]["scene"] == 1


def test_an_empty_shelf_costs_nothing(db):
    assert scenes.progress_many(db, []) == {}
    blank = {
        "chapter": 0,
        "chapter_title": None,
        "scene": 0,
        "scene_id": None,
        "scene_title": None,
        "scene_location": None,
        "scene_background_ref": None,
        "latest_art_ref": None,
        "latest_art_slot": None,
        "turns": 0,
    }
    assert scenes.progress_many(db, [4241, 4242]) == {4241: blank, 4242: blank}


def test_closing_the_wrong_kind_of_thing_is_refused_not_filed_quietly(db):
    s = story(db)
    scenes.ensure_outline(db, s)

    with pytest.raises(TypeError):
        scenes.close_scene(db, s)
    with pytest.raises(TypeError):
        scenes.close_chapter(db, scenes.current_scene(db, s.id))

    assert s.status == "open"
    assert scenes.current_scene(db, s.id).status == "open"
