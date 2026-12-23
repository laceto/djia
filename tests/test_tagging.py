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


FULL = {"genre": "Minimal", "texture": ["Acid", "Dub & Deep"], "energy": "E2_Warmup",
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
