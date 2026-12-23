"""Tests for the tagging app's data layer."""

import pandas as pd
import pytest

from src.database.schema import init_db
from src.database.store import TrackStore
from src.tagging import data


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.db")
    init_db(path).close()
    return path


def add_track(db, name, artist=None, title=None):
    return TrackStore(db).insert_track(f"data/tracks/{name}", name, "mp3", 300.0, artist, title)


FULL = {"genre": "Minimal", "texture": ["Acid", "Dub & Deep"],
        "bass": ["Rolling"], "energy": "E2_Warmup",
        "role": ["Tool"], "context": "Ctx_Clubbing"}


def test_save_and_load_round_trip(db):
    tid = add_track(db, "a.mp3")
    data.save_tags(db, tid, FULL)
    assert data.load_tags(db)[tid] == FULL
    assert data.is_complete(data.load_tags(db)[tid])


def test_partial_tags_are_kept_but_not_complete(db):
    tid = add_track(db, "a.mp3")
    data.save_tags(db, tid, {"genre": "House"})
    saved = data.load_tags(db)[tid]
    assert saved["genre"] == "House" and saved["texture"] == []
    assert not data.is_complete(saved)


def test_clearing_every_field_removes_the_row(db):
    tid = add_track(db, "a.mp3")
    data.save_tags(db, tid, FULL)
    data.save_tags(db, tid, {})
    assert data.load_tags(db) == {}


def test_unknown_tag_is_rejected(db):
    tid = add_track(db, "a.mp3")
    with pytest.raises(ValueError, match="Unknown genre"):
        data.save_tags(db, tid, {"genre": "Trance"})


def test_beatport_join_and_name_fallbacks(db, tmp_path):
    for name in ("a.mp3", "b.mp3", "c.mp3"):
        add_track(db, name)
    sheet = tmp_path / "bp.xlsx"
    pd.DataFrame([
        {"artists": "Verified", "title": "One", "local_path_review": None,
         "local_path": f"{data.ROOT / 'data/tracks/a.mp3'}; {data.ROOT / 'data/tracks/x.mp3'}"},
        {"artists": "Guess", "title": "Two", "local_path": None,
         "local_path_review": str(data.ROOT / "data/tracks/b.mp3")},
    ]).to_excel(sheet, index=False)

    tracks = {t["file_name"]: t for t in data.load_library(db, data.load_beatport(str(sheet)))}

    assert tracks["a.mp3"]["artist"] == "Verified" and tracks["a.mp3"]["beatport_verified"]
    # An unconfirmed match is shown but never used to name the track.
    assert tracks["b.mp3"]["title"] == "b" and not tracks["b.mp3"]["beatport_verified"]
    assert tracks["b.mp3"]["beatport"]["artists"] == "Guess"
    assert tracks["c.mp3"]["beatport"] is None


def test_override_is_saved_replaced_and_reset(db):
    tid = add_track(db, "a.mp3")
    data.save_override(db, tid, "happy", 0.2)
    data.save_override(db, tid, "happy", 0.7)
    assert data.load_overrides(db) == {tid: {"happy": 0.7}}
    data.save_override(db, tid, "happy", None)
    assert data.load_overrides(db) == {}


@pytest.mark.parametrize("field, value", [("beat_confidence", 1.0), ("happy", 1.5)])
def test_invalid_override_is_rejected(db, field, value):
    tid = add_track(db, "a.mp3")
    with pytest.raises(ValueError):
        data.save_override(db, tid, field, value)


def test_export_includes_corrections_for_untagged_tracks(db):
    tid = add_track(db, "a.mp3", "A", "T")
    data.save_override(db, tid, "essentia_bpm", 126.0)
    frame = data.export_frame(
        data.load_library(db, {}), data.load_tags(db), data.load_overrides(db), {}
    )
    assert frame.loc[0, "adjusted_essentia_bpm"] == 126.0


def test_comment_survives_tag_changes_and_blank_removes_it(db):
    tid = add_track(db, "a.mp3")
    data.save_comment(db, tid, "  great intro, mix out at 5:00  ")
    data.save_tags(db, tid, FULL)
    assert data.load_comments(db) == {tid: "great intro, mix out at 5:00"}
    data.save_comment(db, tid, "   ")
    assert data.load_comments(db) == {}


def test_rename_keeps_the_original_and_can_be_undone(db):
    tid = add_track(db, "a.mp3", "Gaisr", "Pullpush")
    data.save_name(db, tid, "artist", " Gaiser ")
    tracks = data.load_library(db, {})
    data.apply_names(tracks, data.load_names(db))
    assert (tracks[0]["artist"], tracks[0]["original_artist"]) == ("Gaiser", "Gaisr")
    frame = data.export_frame(tracks, {}, {}, {})
    assert frame.loc[0, "artist"] == "Gaiser" and frame.loc[0, "original_artist"] == "Gaisr"

    data.save_name(db, tid, "artist", "")
    assert data.load_names(db) == {}


def test_only_artist_and_title_can_be_renamed(db):
    tid = add_track(db, "a.mp3")
    with pytest.raises(ValueError):
        data.save_name(db, tid, "album", "x")


def test_bass_column_is_added_to_an_existing_tag_table(db):
    tid = add_track(db, "a.mp3")
    conn = init_db(db)
    conn.execute("ALTER TABLE track_tags DROP COLUMN bass")
    conn.execute("INSERT INTO track_tags (track_id, genre) VALUES (?, 'House')", (tid,))
    conn.commit()
    conn.close()

    init_db(db).close()

    saved = data.load_tags(db)[tid]
    assert saved["genre"] == "House" and saved["bass"] == []
