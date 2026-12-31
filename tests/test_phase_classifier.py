"""Tests for the set-phase classifier and the Excel export."""

import sqlite3

import openpyxl
import pytest

from src.ai.phase_classifier import PHASES, classify_phases
from src.cli import main

from .test_anchored_playlist import _make_db

LOUD = {"dark": 0.0, "hypnotic": 0.0, "euphoric": 0.9, "aggressive": 0.9, "industrial": 0.3, "minimal": 0.0}
SOFT = {"dark": 0.3, "hypnotic": 0.9, "euphoric": 0.0, "aggressive": 0.0, "industrial": 0.0, "minimal": 0.8}


@pytest.fixture
def lib(tmp_path):
    db, ids = _make_db(tmp_path)
    with sqlite3.connect(db) as conn:
        for group, mood, rms in (("A", SOFT, 0.05), ("B", LOUD, 0.35)):
            for i in ids[group]:
                conn.execute(f"INSERT INTO mood (track_id, {', '.join(mood)}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (i, *mood.values()))
                conn.execute("UPDATE features SET rms_mean = ? WHERE track_id = ?", (rms, i))
    return db, ids


def test_loud_tracks_peak_and_soft_ones_do_not(lib):
    db, ids = lib
    result = classify_phases(db)
    assert {result[i]["phase"] for i in ids["B"]} == {"peak"}
    assert "peak" not in {result[i]["phase"] for i in ids["A"]}
    assert all(0 <= s <= 1 for r in result.values() for s in r["scores"].values())


def test_manual_tags_and_corrections_are_ignored(lib):
    db, ids = lib
    before = classify_phases(db)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO track_tags (track_id, energy) VALUES (?, 'E1_Aperitivo_Lounge')", (ids["B"][0],))
        conn.execute("INSERT INTO essentia_override (track_id, field, value) VALUES (?, 'essentia_bpm', 60)",
                     (ids["B"][0],))
    assert classify_phases(db) == before


def test_wrong_stored_bpm_is_not_used(lib):
    db, ids = lib
    before = classify_phases(db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE features SET bpm = 60 WHERE track_id = ?", (ids["A"][0],))
    assert classify_phases(db) == before


def test_export_all(lib, tmp_path, monkeypatch):
    db, ids = lib
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tracks SET artist = NULL, title = '=1+1' WHERE id = 1")
        conn.execute("INSERT INTO track_tags (track_id, energy) VALUES (?, 'E4_Peak_Time')", (ids["B"][0],))
    out = tmp_path / "new" / "x.xlsx"
    monkeypatch.setattr("sys.argv", ["djia", "recommend", "--all", "--output", str(out), "--db", db])
    assert main() in (0, None)
    book = openpyxl.load_workbook(out)
    assert book.sheetnames == ["Sintesi", "Dettaglio", "Fasi", "Tool", "Confronto tag", "Leggimi"]
    rows = list(book["Sintesi"].iter_rows(min_row=2, values_only=True))
    assert len(rows) == 24 and {r[4] for r in rows} <= set(PHASES.values())
    assert [r[9] for r in book["Confronto tag"].iter_rows(min_row=2, values_only=True)] == ["Uguale"]
    assert not [c for ws in book for row in ws for c in row if c.data_type == "f"]
