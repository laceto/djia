"""Tests for the one-pick-per-need recommender."""

import sqlite3

import numpy as np
import pytest

from src.cli import main
from src.matching.recommend import NEEDS, STABLE, TrackRecommender

from .test_anchored_playlist import _make_db


@pytest.fixture
def lib(tmp_path):
    return _make_db(tmp_path)


def test_one_pick_per_need(lib):
    db, ids = lib
    rec, query = TrackRecommender(db), ids["A"][0]
    picks = {p["need"]: p["id"] for p in rec.recommend(query)}
    assert list(picks) == list(NEEDS)
    # The fixture's bassline columns barely differ between groups, so the pure bassline pick is
    # checked against a direct cosine instead of the group.
    bass = rec.blocks["bass"]
    cos = bass @ bass[0] / (np.linalg.norm(bass, axis=1) * np.linalg.norm(bass[0]))
    assert picks.pop("bassline") == rec.ids[1 + int(np.argmax(cos[1:]))]
    assert set(picks.values()) <= set(ids["A"]) - {query}


def test_overall_is_the_best_score_among_stable_tracks(lib):
    db, _ = lib
    rec = TrackRecommender(db)
    for query in rec.ids:
        pick = next(p for p in rec.recommend(query) if p["need"] == "overall")
        others = [p for p in rec.recommend(query) if p["stability"] >= STABLE and p["id"] != query]
        assert pick["stability"] >= STABLE
        assert all(pick["overall"] >= p["overall"] for p in others)


def test_deterministic(lib):
    db, ids = lib
    assert TrackRecommender(db).recommend(ids["B"][0]) == TrackRecommender(db).recommend(ids["B"][0])


def test_bassline_pick_ignores_key_but_overall_does_not(lib):
    db, ids = lib
    query, group = ids["A"][0], ids["A"]
    first = TrackRecommender(db).recommend(query)[0]["id"]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE features SET camelot_key = '2B' WHERE track_id = ?", (first,))
    picks = {p["need"]: p for p in TrackRecommender(db).recommend(query)}
    assert picks["bassline"]["id"] == first
    assert picks["overall"]["id"] != first and picks["overall"]["id"] in group


def test_same_audio_saved_twice_is_never_picked(lib):
    db, ids = lib
    query, copy = ids["A"][0], ids["A"][1]
    with sqlite3.connect(db) as conn:
        for table in ("features", "essentia_mood", "essentia_voice", "essentia_rhythm"):
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] not in ("id", "track_id")]
            conn.execute(f"UPDATE {table} SET ({','.join(cols)}) = (SELECT {','.join(cols)} FROM {table} "
                         f"WHERE track_id = ?) WHERE track_id = ?", (query, copy))
    assert copy not in [p["id"] for p in TrackRecommender(db).recommend(query)]


def test_other_copy_of_the_same_song_is_never_picked(lib):
    db, ids = lib
    query = ids["A"][0]
    copy = next(p["id"] for p in TrackRecommender(db).recommend(query) if p["need"] == "overall")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tracks SET artist = 'X', title = 'Song' WHERE id = ?", (query,))
        conn.execute("UPDATE tracks SET artist = 'x', title = 'Song (Original Mix)' WHERE id = ?", (copy,))
    assert copy not in [p["id"] for p in TrackRecommender(db).recommend(query)]


def test_works_without_essentia(tmp_path):
    db, ids = _make_db(tmp_path, with_essentia=False)
    assert "bassline_mood" not in [p["need"] for p in TrackRecommender(db).recommend(ids["A"][0])]


def test_find_by_id_and_corrected_name(lib):
    db, ids = lib
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO name_override (track_id, field, value) VALUES (?, 'artist', 'Andomat 3000')",
                     (ids["A"][0],))
    rec = TrackRecommender(db)
    assert rec.find(str(ids["B"][0])) == [ids["B"][0]]
    assert rec.find("andomat a0") == [ids["A"][0]]
    assert rec.find("nobody") == [] and rec.find("99999") == []


def test_cli(lib, capsys, monkeypatch):
    db, _ = lib
    monkeypatch.setattr("sys.argv", ["djia", "recommend", "A0", "--db", db])
    assert main() in (0, None)
    out = capsys.readouterr().out
    assert "Cosa cerchi" in out and all(label in out for label in NEEDS.values())
