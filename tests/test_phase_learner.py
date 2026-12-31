"""Tests for the set phase learned from energy tags."""

import sqlite3

from src.ai.phase_learner import learn_phases

from .test_anchored_playlist import _make_db

ENERGY = {"A": "E2_Warmup", "B": "E4_Peak_Time", "C": "E3_Mid_Groove"}


def _tag(db, tags):
    with sqlite3.connect(db) as conn:
        conn.executemany("INSERT OR REPLACE INTO track_tags (track_id, energy) VALUES (?, ?)", tags)


def test_needs_enough_tags(tmp_path):
    db, ids = _make_db(tmp_path)
    assert learn_phases(db) is None
    _tag(db, [(i, ENERGY[g]) for g in ids for i in ids[g][:5]])
    assert learn_phases(db) is None


def test_learns_groups_and_predicts_untagged_tracks(tmp_path):
    db, ids = _make_db(tmp_path, per_group=15)
    _tag(db, [(i, ENERGY[g]) for g in ids for i in ids[g][:12]])
    result = learn_phases(db)
    assert result["n_tags"] == 36 and result["accuracy"] > 0.9
    for group, phase in (("A", "warmup"), ("B", "peak"), ("C", "build")):
        assert {result["tracks"][i]["phase"] for i in ids[group]} == {phase}
    assert learn_phases(db) == result


def test_tagged_track_is_predicted_without_its_own_tag(tmp_path):
    db, ids = _make_db(tmp_path, per_group=15)
    tags = {i: ENERGY[g] for g in ids for i in ids[g]}
    tags[ids["A"][0]] = "E4_Peak_Time"  # a tag that contradicts the audio
    _tag(db, tags.items())
    assert learn_phases(db)["tracks"][ids["A"][0]]["phase"] == "warmup"


def test_without_essentia(tmp_path):
    db, ids = _make_db(tmp_path, with_essentia=False)
    _tag(db, [(ids["A"][0], "E2_Warmup")])
    assert learn_phases(db) is None
