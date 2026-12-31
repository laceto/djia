"""Tests for the tool score and the bridge search."""

import sqlite3

import pytest

from src.cli import main
from src.matching.bridge import find_bridges
from src.matching.recommend import TrackRecommender
from src.matching.tool_score import ELEMENTS, score_tools

from .test_anchored_playlist import _make_db


@pytest.fixture
def lib(tmp_path):
    return _make_db(tmp_path)


def test_ideal_tool_wins_and_a_vocal_ruins_it(lib):
    db, ids = lib
    tool = ids["C"][0]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE features SET percussive_ratio = 0.95, perc_rate = 9, hat_rate = 9, harmonic_ratio = 0.05, "
                     "chroma_entropy = 9, chroma_variance = 0, bass_ratio = 0, sub_presence = 0, bassline_rolling = 0, "
                     "rms_mean = 0.05, crest_factor = 9, spectral_flux_mean = 0, "
                     "onset_strength_mean = 9, vocal_presence = 0, bassline_deep_sub = 0, bassline_drone = 0 WHERE track_id = ?", (tool,))
        conn.execute("UPDATE essentia_voice SET voice_prob = 0 WHERE track_id = ?", (tool,))
    before = score_tools(db)
    assert max(before, key=lambda i: before[i]["score"]) == tool
    assert set(before[tool]["elements"]) == set(ELEMENTS)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE essentia_voice SET voice_prob = 1 WHERE track_id = ?", (tool,))
    after = score_tools(db)[tool]
    assert after["weakest"] == "no_voice" and after["score"] < before[tool]["score"]


def test_essentia_character_counts(lib):
    db, ids = lib
    track = ids["B"][0]
    before = score_tools(db)[track]["elements"]["neutral"]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE essentia_mood SET happy = 1, sad = 1, approachability = 1, engagement = 1.1 "
                     "WHERE track_id = ?", (track,))
    assert score_tools(db)[track]["elements"]["neutral"] < before


def test_tool_ignores_tags_and_works_without_essentia(tmp_path):
    db, ids = _make_db(tmp_path, with_essentia=False)
    before = score_tools(db)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO track_tags (track_id, role) VALUES (?, 'Tool')", (ids["A"][0],))
    assert score_tools(db) == before and len(before) == 24


def test_bridge_ranked_by_weaker_link(lib):
    db, ids = lib
    a, c = ids["A"][0], ids["B"][0]
    result = find_bridges(TrackRecommender(db), a, c, top_n=5)
    scores = [b["score"] for b in result["bridges"]]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert not {a, c} & {b["id"] for b in result["bridges"]}
    assert all(b["score"] == min(b["link_start"], b["link_end"]) for b in result["bridges"])


def test_bridge_is_symmetric(lib):
    db, ids = lib
    rec = TrackRecommender(db)
    there, back = (find_bridges(rec, *p)["bridges"] for p in ((ids["A"][0], ids["B"][0]), (ids["B"][0], ids["A"][0])))
    assert [b["id"] for b in there] == [b["id"] for b in back]
    assert there[0]["from_start"] == back[0]["from_end"]


def test_bridge_rejects_bad_input(lib):
    db, ids = lib
    rec = TrackRecommender(db)
    with pytest.raises(ValueError):
        find_bridges(rec, ids["A"][0], ids["A"][0])
    with pytest.raises(ValueError):
        find_bridges(rec, ids["A"][0], 9999)


def test_bridge_cli(lib, capsys, monkeypatch):
    db, _ = lib
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "A0", "B0", "--db", db])
    assert main() in (0, None)
    assert "Passaggio diretto" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "wav", "B0", "--db", db])
    main()
    assert "matches 24 tracks" in capsys.readouterr().out
