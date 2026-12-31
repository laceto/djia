"""One pick per need for a given track: same bassline, same bassline and mood, overall match, compromise.

Six equal-weight feature blocks are compared by cosine similarity. The overall score is multiplied by
the Camelot key and BPM penalties; the two bassline scores are not. "Overall" takes the best score among
the tracks that stay in the top 10 when the block weights are varied, so a pick does not hinge on the
exact weights.
Read-only: nothing is written to the database.
"""

from __future__ import annotations

import re
import sqlite3

import numpy as np

from .anchored_playlist import (
    BASS_COLUMNS,
    DUPLICATE_THRESHOLD,
    ESSENTIA_COLUMNS,
    _load,
    _std_block,
    _table_exists,
)
from .similarity import bpm_penalty, camelot_penalty

TIMBRE_COLUMNS = [
    "spectral_centroid_mean", "spectral_centroid_std", "spectral_rolloff_mean", "spectral_flux_mean",
    "harmonic_ratio", "percussive_ratio", "mfcc_mean", "mfcc_std", "mfcc_delta_mean", "chroma_variance",
    "spectral_flatness", "zero_crossing_rate", "roughness", "vocal_presence",
]
RHYTHM_COLUMNS = [
    "swing_score", "onset_strength_mean", "onset_strength_std", "beat_strength", "kick_rate", "perc_rate",
    "hat_rate", "rms_mean", "rms_std", "crest_factor", "sub_ratio", "bass_ratio",
]
MOOD_COLUMNS = ["dark", "hypnotic", "euphoric", "aggressive", "industrial", "minimal"]
SEGMENT_TYPES = ["intro", "drop", "breakdown", "outro"]

N_WEIGHTINGS = 500
WEIGHT_RANGE = (0.5, 1.5)
TOP_N = 10
STABLE = 0.9  # share of weightings from which a track counts as stable; above it only the score matters

NEEDS = {
    "bassline": "Stessa bassline",
    "bassline_mood": "Stessa bassline e stesso clima",
    "overall": "Simile nel complesso",
    "compromise": "Compromesso bassline / complesso",
}


def _column(rows: dict[int, dict], ids: list[int], name: str) -> np.ndarray:
    values = (rows.get(i, {}).get(name) for i in ids)
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _song_key(label: str) -> str:
    """Label without case, punctuation, file extension and "Original Mix", to spot two copies of a song."""
    text = re.sub(r"original mix|\.(mp3|wav|flac|aiff?|m4a)$", "", label.lower().strip())
    return re.sub(r"[\W_]+", "", text)


class TrackRecommender:
    """Load the library once, then call :meth:`recommend` for as many tracks as needed."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.ids, feats, cols, self.labels = _load(db_path)
        self._pos = {tid: k for k, tid in enumerate(self.ids)}
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            tracks = {r["id"]: dict(r) for r in conn.execute("SELECT id, artist, title, file_name, duration FROM tracks")}
            mood = {r["track_id"]: dict(r) for r in conn.execute("SELECT * FROM mood")}
            structure: dict[int, dict] = {i: {"duration": tracks[i]["duration"]} for i in self.ids}
            for r in conn.execute("SELECT track_id, segment_type, SUM(end_time - start_time) AS s FROM segments "
                                  "WHERE method = 'spectral' GROUP BY track_id, segment_type"):
                row = structure.get(r["track_id"])
                if row and row["duration"]:
                    # a track with segments but no breakdown has a 0 share, not a missing one
                    for kind in SEGMENT_TYPES:
                        row.setdefault(kind, 0.0)
                    row[r["segment_type"]] = r["s"] / row["duration"]
            # Hand corrections from the tagging app win over the model scores and the file tags.
            if _table_exists(conn, "essentia_override"):
                for r in conn.execute("SELECT track_id, field, value FROM essentia_override"):
                    if r["field"] in cols and r["track_id"] in self._pos:
                        cols[r["field"]][self._pos[r["track_id"]]] = r["value"]
            if _table_exists(conn, "name_override"):
                for r in conn.execute("SELECT track_id, field, value FROM name_override"):
                    if r["track_id"] in tracks:
                        tracks[r["track_id"]][r["field"]] = r["value"]
        finally:
            conn.close()

        self._search = {}
        for i in self.ids:
            t = tracks[i]
            if t["artist"] and t["title"]:
                self.labels[i] = f"{t['artist']} - {t['title']}"
            self._search[i] = f"{self.labels[i]} {t['file_name']}".lower()

        self._songs = [_song_key(self.labels[i]) for i in self.ids]
        self.keys = [feats[i].get("camelot_key") for i in self.ids]
        self.bpm = np.where(np.isfinite(cols["essentia_bpm"]), cols["essentia_bpm"], cols["stored_bpm"])
        blocks = {
            "bass": _std_block({c: cols[c] for c in BASS_COLUMNS}),
            "essentia": _std_block({c: cols[c] for c in ESSENTIA_COLUMNS}),
            "timbre": _std_block({c: _column(feats, self.ids, c) for c in TIMBRE_COLUMNS}),
            "rhythm": _std_block({c: _column(feats, self.ids, c) for c in RHYTHM_COLUMNS}),
            "mood": _std_block({c: _column(mood, self.ids, c) for c in MOOD_COLUMNS}),
            "structure": _std_block({c: _column(structure, self.ids, c) for c in ["duration", *SEGMENT_TYPES]}),
        }
        self.blocks = {name: b for name, b in blocks.items() if b is not None}
        if "bass" not in self.blocks:
            raise ValueError("No bassline data in the DB - run `python -m src.cli bassline` first")

    def find(self, query: str) -> list[int]:
        """Track IDs for a numeric ID, or for a text whose words all occur in artist, title or file name."""
        query = query.strip()
        if query.isdigit():
            return [int(query)] if int(query) in self._pos else []
        words = query.lower().split()
        return [i for i in self.ids if words and all(w in self._search[i] for w in words)]

    def recommend(self, track_id: int) -> list[dict]:
        """Best track per need, as dicts: need, id, label, bpm, key, bassline, overall, stability."""
        if track_id not in self._pos:
            raise ValueError(f"Track {track_id} not found or not analyzed")
        q = self._pos[track_id]
        names = list(self.blocks)
        dots = np.array([b @ b[q] for b in self.blocks.values()])
        squares = np.array([(b ** 2).sum(axis=1) for b in self.blocks.values()])

        def cosine(weights: np.ndarray) -> np.ndarray:
            """Cosine to the query per row of block weights: (n_weightings, n_tracks)."""
            w2 = np.atleast_2d(weights) ** 2
            norm2 = w2 @ squares
            return (w2 @ dots) / np.sqrt(np.maximum(norm2 * norm2[:, [q]], 1e-24))

        def only(*wanted: str) -> np.ndarray:
            return cosine(np.array([float(n in wanted) for n in names]))[0]

        sound = cosine(np.ones(len(names)))[0]
        penalty = np.array([
            camelot_penalty(self.keys[q], key) * bpm_penalty(self._bpm(q), self._bpm(k))
            for k, key in enumerate(self.keys)
        ])
        allowed = sound < DUPLICATE_THRESHOLD  # same audio saved twice, and the query itself
        song = self._songs[q]
        if song:  # another copy of the same song, e.g. a different rip
            allowed &= np.array([other != song for other in self._songs])
        allowed[q] = False
        candidates = np.flatnonzero(allowed)
        if not len(candidates):
            return []

        bass = only("bass")
        overall = np.clip(sound, 0.0, 1.0) * penalty
        weights = np.random.default_rng(0).uniform(*WEIGHT_RANGE, (N_WEIGHTINGS, len(names)))
        varied = (np.clip(cosine(weights), 0.0, 1.0) * penalty)[:, candidates]
        n_top = min(TOP_N, len(candidates))
        # Ties all count, so two copies of one song do not split each other's share.
        cutoff = np.partition(varied, -n_top, axis=1)[:, [-n_top]]
        stability = np.zeros(len(self.ids))
        stability[candidates] = ((varied >= cutoff) & (varied > 0)).mean(axis=0)

        def best(*scores: np.ndarray) -> int:
            """Candidate with the highest first score; later scores break ties."""
            return int(max(candidates, key=lambda k: tuple(float(s[k]) for s in scores)))

        picks = {"bassline": best(bass)}
        if "essentia" in self.blocks:
            picks["bassline_mood"] = best(only("bass", "essentia"))
        stable = stability >= min(STABLE, stability[candidates].max())  # none that stable: the most stable ones
        picks["overall"] = best(stable, overall)
        # The weaker of the two scores must be as high as possible: good on both, not great on one.
        picks["compromise"] = best(np.minimum(bass, overall))
        return [
            {
                "need": need, "id": self.ids[k], "label": self.labels[self.ids[k]], "bpm": self._bpm(k),
                "key": self.keys[k], "bassline": float(bass[k]), "overall": float(overall[k]),
                "stability": float(stability[k]),
            }
            for need, k in picks.items()
        ]

    def info(self, track_id: int) -> dict:
        k = self._pos[track_id]
        return {"id": track_id, "label": self.labels[track_id], "bpm": self._bpm(k), "key": self.keys[k]}

    def _bpm(self, k: int) -> float | None:
        return float(self.bpm[k]) if np.isfinite(self.bpm[k]) else None
