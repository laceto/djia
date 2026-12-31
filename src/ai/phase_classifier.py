"""Set phase (warm up, build, peak, breakdown) of every track, from measured data only.

Uses the phase scores of the setlist generator (mood, loudness, brightness, BPM). A raw score is not
comparable between phases, so each one becomes a library percentile: "fits this phase better than x% of
the library". The highest percentile wins. Manual tags and corrections (track_tags, *_override) are
never read.
"""

import sqlite3
from typing import Any

import numpy as np

from .setlist_generator import load_library, score_phases

PHASES = {"warmup": "Warm up", "build": "Build", "peak": "Peak", "breakdown": "Breakdown"}
CLEAR_MARGIN = 0.10  # below this lead over the second phase the call is flagged as uncertain


def _essentia_bpm(db_path: str) -> dict[int, float]:
    """Essentia tempo per track; empty when the table is missing."""
    conn = sqlite3.connect(db_path)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'essentia_rhythm'").fetchone():
            return {}
        return dict(conn.execute("SELECT track_id, bpm FROM essentia_rhythm WHERE bpm IS NOT NULL"))
    finally:
        conn.close()


def _percentiles(values: np.ndarray) -> np.ndarray:
    """Share of the library strictly below each value, ties counted half (0-1)."""
    ordered = np.sort(values)
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (2 * len(values))


def classify_phases(db_path: str = "db/djia.db") -> dict[int, dict[str, Any]]:
    """Per track ID: ``phase``, ``second`` (keys of PHASES), ``margin``, ``clear`` and ``scores`` (0-1 per phase)."""
    # The stored BPM has octave errors (e.g. 83 for a 126 BPM track), so Essentia's comes first.
    essentia = _essentia_bpm(db_path)
    tracks = [{**t, "bpm": essentia.get(t["id"], t["bpm"])} for t in load_library(db_path)]
    if not tracks:
        return {}
    raw = score_phases(tracks)
    ids = list(raw)
    table = {p: _percentiles(np.array([raw[i][p] for i in ids])) for p in PHASES}
    result = {}
    for k, track_id in enumerate(ids):
        scores = {p: float(table[p][k]) for p in PHASES}
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        margin = scores[first] - scores[second]
        result[track_id] = {"phase": first, "second": second, "margin": margin,
                            "clear": margin >= CLEAR_MARGIN, "scores": scores}
    return result
