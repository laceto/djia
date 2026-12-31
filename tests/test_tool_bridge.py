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
        conn.execute("UPDATE features SET percussive_ratio = 0.95, perc_rate = 9, hat_rate = 9, chroma_variance = 0, "
                     "mfcc_delta_mean = 0, bass_ratio = 0, sub_ratio = 0, bassline_rolling = 0, "
                     "rms_mean = 0.05, crest_factor = 9, spectral_flux_mean = 0, "
                     "onset_strength_mean = 9, vocal_presence = 0, bassline_drone = 0 WHERE track_id = ?", (tool,))
        conn.execute("UPDATE essentia_voice SET voice_prob = 0 WHERE track_id = ?", (tool,))
    before = score_tools(db)
    assert max(before, key=lambda i: before[i]["score"]) == tool
    assert set(before[tool]["elements"]) == set(ELEMENTS)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE essentia_voice SET voice_prob = 1 WHERE track_id = ?", (tool,))
    after = score_tools(db)[tool]
    assert after["weakest"] == "no_voice" and after["score"] < before[tool]["score"]


def _elements(db, track, **features):
    with sqlite3.connect(db) as conn:
        conn.execute(f"UPDATE features SET {', '.join(f'{k} = ?' for k in features)} WHERE track_id = ?",
                     (*features.values(), track))
    return score_tools(db)[track]["elements"]


def test_dry_bass_is_fine_but_a_filling_one_is_not(lib):
    db, ids = lib
    track, heavy = ids["B"][0], {"sub_ratio": 0.5, "bass_ratio": 0.5}
    dry = _elements(db, track, **heavy, bassline_staccato=1.0, bassline_rolling=0.0, bassline_drone=0.0)["bass"]
    filling = _elements(db, track, **heavy, bassline_staccato=0.0, bassline_rolling=1.0, bassline_drone=1.0)["bass"]
    assert dry > 0.9 and filling < 0.1


def test_repeated_chord_costs_less_than_a_melody(lib):
    db, ids = lib
    track = ids["B"][0]
    chord = _elements(db, track, vocal_presence=0.9, chroma_variance=0.0, mfcc_delta_mean=0.0)["melody"]
    melody = _elements(db, track, vocal_presence=0.9, chroma_variance=9.0, mfcc_delta_mean=9.0)["melody"]
    assert melody < chord < 0.6


def test_track_length_does_not_matter(lib):
    db, ids = lib
    before = score_tools(db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE features SET chroma_entropy = 99 WHERE track_id = ?", (ids["A"][0],))
    assert score_tools(db) == before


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


def test_bridge_between_blocks(lib):
    db, ids = lib
    rec = TrackRecommender(db)
    a, c = ids["A"][:3], ids["B"][:2]
    result = find_bridges(rec, a, c, top_n=50)
    assert not set(a + c) & {b["id"] for b in result["bridges"]}
    single = {(i, side): {b["id"]: b for b in find_bridges(rec, *((i, c[0]) if side else (a[0], i)), 50)["bridges"]}
              for side, group in ((1, a), (0, c)) for i in group}
    track = ids["C"][0]
    found = next(b for b in result["bridges"] if b["id"] == track)
    assert found["link_start"] == pytest.approx(sum(single[i, 1][track]["link_start"] for i in a) / 3)
    assert found["link_end"] == pytest.approx(sum(single[i, 0][track]["link_end"] for i in c) / 2)
    assert find_bridges(rec, [a[0], a[0]], [c[0]]) == find_bridges(rec, a[0], c[0])
    for bad in (([], c), (a, [a[0]])):
        with pytest.raises(ValueError):
            find_bridges(rec, *bad)


def test_bridge_cli(lib, capsys, monkeypatch):
    db, _ = lib
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "A0", "B0", "--db", db])
    assert main() in (0, None)
    assert "Passaggio diretto" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "wav", "B0", "--db", db])
    main()
    assert "matches 24 tracks" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "--from", "A0", "A1", "--to", "B0", "--db", db])
    assert main() in (0, None)
    out = capsys.readouterr().out
    assert out.count("\nA: ") == 2 and out.count("\nC: ") == 1
    monkeypatch.setattr("sys.argv", ["djia", "bridge", "A0", "--to", "B0", "--db", db])
    main()
    assert "Error: give two tracks" in capsys.readouterr().out
