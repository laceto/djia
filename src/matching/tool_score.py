"""How well each track works as a DJ tool: something to layer over another track. Measured data only.

A tool is rhythm-led, has no lead melody or voice, a bass that is light or dry, a neutral character, a
constant structure and leaves room. Each of the seven elements gets a 0-1 value. They are combined with a
geometric mean, so one clear fault (a lead vocal, a bass that fills every gap) cannot be offset by the
others. Manual tags and corrections are never read.

Columns left out on purpose: ``chroma_entropy`` follows track length (rank correlation 0.99), and
``harmonic_ratio`` mirrors ``percussive_ratio`` and follows the low end rather than the melody.
"""

import sqlite3

import numpy as np

from .anchored_playlist import _load, _table_exists

# element -> (column, +1 if more of it is tool-like, -1 if less is), averaged as library percentiles
PERCENTILE_ELEMENTS = {
    "rhythm": (("percussive_ratio", 1), ("perc_rate", 1), ("hat_rate", 1), ("onset_strength_mean", 1),
               ("onset_rate", 1), ("beat_confidence", 1)),
    "neutral": (("happy", -1), ("sad", -1), ("approachability", -1), ("engagement", -1), ("euphoric", -1)),
    "space": (("rms_mean", -1), ("crest_factor", 1), ("spectral_flux_mean", -1)),
}
ELEMENTS = {
    "rhythm": "Ritmo", "melody": "Melodia minima o ripetuta", "no_voice": "Poca voce", "bass": "Basso leggero o secco",
    "neutral": "Carattere neutro", "constant": "Struttura costante", "space": "Spazio",
}
EXTRA_COLUMNS = {"happy", "sad", "approachability", "engagement", "euphoric", "onset_rate", "beat_confidence"}
FLOOR = 0.05  # keeps one extreme element from zeroing the score


def _percentile(values: np.ndarray) -> np.ndarray:
    """Library percentile 0-1, ties sharing the middle; missing values are neutral (0.5)."""
    out = np.full(len(values), 0.5)
    known = np.isfinite(values)
    if known.any():
        v, ordered = values[known], np.sort(values[known])
        out[known] = (np.searchsorted(ordered, v, "left") + np.searchsorted(ordered, v, "right")) / (2 * len(v))
    return out


def score_tools(db_path: str = "db/djia.db") -> dict[int, dict]:
    """Per track ID: ``score`` (library percentile 0-1), ``elements`` (0-1 each) and ``weakest``."""
    ids, feats, cols, _ = _load(db_path)
    if not ids:
        return {}

    conn = sqlite3.connect(db_path)
    try:
        breakdown = dict(conn.execute(
            "SELECT s.track_id, SUM(s.end_time - s.start_time) / t.duration FROM segments s "
            "JOIN tracks t ON t.id = s.track_id WHERE s.method = 'spectral' AND s.segment_type = 'breakdown' "
            "AND t.duration > 0 GROUP BY s.track_id"))
        sections = dict(conn.execute(
            "SELECT track_id, COUNT(*) FROM segments WHERE method = 'spectral' GROUP BY track_id"))
        # Essentia and rule-based mood values join the DSP features; names do not overlap for the ones used.
        for table in ("mood", "essentia_mood", "essentia_voice", "essentia_rhythm"):
            if not _table_exists(conn, table):
                continue
            cursor = conn.execute(f"SELECT * FROM {table}")
            names = [d[0] for d in cursor.description]
            for row in cursor:
                values = dict(zip(names, row, strict=True))
                if values["track_id"] in feats:
                    for name in EXTRA_COLUMNS & values.keys():
                        feats[values["track_id"]][name] = values[name]
    finally:
        conn.close()

    def column(name: str) -> np.ndarray:
        return np.array([np.nan if feats[i].get(name) is None else feats[i][name] for i in ids], dtype=float)

    parts = {
        name: np.mean([_percentile(sign * column(c)) for c, sign in columns], axis=0)
        for name, columns in PERCENTILE_ELEMENTS.items()
    }
    # Harmonic content in the 200-3500 Hz band stands for melody. It counts less when the harmony and the
    # timbre barely change over time, as with one repeated dub chord.
    plain = _percentile(-column("vocal_presence"))
    static = (_percentile(-column("chroma_variance")) + _percentile(-column("mfcc_delta_mean"))) / 2
    parts["melody"] = np.maximum(plain, (plain + static) / 2)
    # A bass is out of the way when there is little of it, or when it is short notes with silence between.
    rolling, drone = column("bassline_rolling"), column("bassline_drone")
    light = (_percentile(-(column("sub_ratio") + column("bass_ratio")))
             + _percentile(-rolling) + _percentile(-drone)) / 3
    dry = _percentile(column("bassline_staccato") * (1.0 - np.maximum(rolling, drone)))
    parts["bass"] = np.maximum(light, dry)
    # Absolute values: a 1% and a 4% chance of voice both mean "no voice", whatever their percentiles.
    voice = cols["voice_prob"]
    parts["no_voice"] = np.where(np.isfinite(voice), 1.0 - np.nan_to_num(voice), 0.5)
    no_breakdown = 1.0 - np.clip([breakdown.get(i, 0.0) for i in ids], 0.0, 1.0)
    few_sections = _percentile(-np.array([sections.get(i, np.nan) for i in ids], dtype=float))
    parts["constant"] = (no_breakdown + few_sections) / 2

    table = np.array([np.clip(parts[name], FLOOR, 1.0) for name in ELEMENTS])
    score = _percentile(np.exp(np.log(table).mean(axis=0)))
    names = list(ELEMENTS)
    return {
        i: {"score": float(score[k]), "elements": {n: float(table[j, k]) for j, n in enumerate(names)},
            "weakest": names[int(table[:, k].argmin())]}
        for k, i in enumerate(ids)
    }
