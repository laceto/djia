"""Tracks that connect two others: from A to C through B.

A bridge is only as good as its weaker side, so candidates are ranked by the lower of their two links.
A link is sound similarity over all feature blocks (0-1) times the Camelot key and BPM penalties.
"""

import sqlite3

import numpy as np

from .anchored_playlist import DUPLICATE_THRESHOLD, ESSENTIA_COLUMNS, _std_block, _table_exists
from .recommend import TrackRecommender
from .similarity import bpm_penalty, camelot_penalty

TRAITS = {"bass": "basso", "essentia": "clima", "timbre": "timbro", "rhythm": "ritmo", "mood": "mood",
          "structure": "struttura"}
SHARED = 0.3  # block similarity from which a trait counts as in common


# Essentia outputs the recommender leaves out, added here so that a bridge uses all of them.
EXTRA_ESSENTIA = (("essentia_mood", "danceability"), ("essentia_mood", "engagement"),
                  ("essentia_rhythm", "beat_confidence"), ("essentia_voice", "female_prob"))


def _all_blocks(rec: TrackRecommender) -> dict[str, np.ndarray]:
    """The recommender's blocks, with every Essentia output in the Essentia one."""
    if "essentia" not in rec.blocks:
        return rec.blocks
    columns = {}
    conn = sqlite3.connect(rec.db_path)
    try:
        for table, name in EXTRA_ESSENTIA:
            if _table_exists(conn, table):
                values = dict(conn.execute(f"SELECT track_id, {name} FROM {table}"))
                columns[name] = np.array([np.nan if values.get(i) is None else values[i] for i in rec.ids], dtype=float)
    finally:
        conn.close()
    extra = _std_block(columns) if columns else None
    if extra is None:
        return rec.blocks
    share = len(ESSENTIA_COLUMNS) / (len(ESSENTIA_COLUMNS) + extra.shape[1])
    essentia = np.hstack([rec.blocks["essentia"] * np.sqrt(share), extra * np.sqrt(1 - share)])
    return {**rec.blocks, "essentia": essentia}


def _similarities(blocks: dict[str, np.ndarray], q: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Cosine of every track to track ``q``: over all blocks, and per block."""
    def cosine(m: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(m, axis=1)
        return m @ m[q] / np.maximum(norm * norm[q], 1e-12)

    return cosine(np.hstack(list(blocks.values()))), {n: cosine(b) for n, b in blocks.items()}


def find_bridges(rec: TrackRecommender, start_id: int, end_id: int, top_n: int = 10) -> dict:
    """
    Best bridges from ``start_id`` to ``end_id``.

    Returns ``direct`` (the link without a bridge) and ``bridges``: dicts with ``id``, ``label``, ``bpm``,
    ``key``, ``score``, ``link_start``, ``link_end`` and the traits ``from_start``, ``from_end``, ``both``.
    """
    for track_id in (start_id, end_id):
        if track_id not in rec._pos:
            raise ValueError(f"Track {track_id} not found or not analyzed")
    if start_id == end_id:
        raise ValueError("Start and end are the same track")

    ends = [rec._pos[start_id], rec._pos[end_id]]
    allowed = np.ones(len(rec.ids), dtype=bool)
    all_blocks = _all_blocks(rec)
    links, traits = [], []
    for q in ends:
        sound, blocks = _similarities(all_blocks, q)
        penalty = np.array([camelot_penalty(rec.keys[q], key) * bpm_penalty(rec._bpm(q), rec._bpm(k))
                            for k, key in enumerate(rec.keys)])
        # (cos + 1) / 2 and not a clip at 0: two contrasting ends would leave every candidate at 0.
        links.append((sound + 1) / 2 * penalty)
        traits.append(blocks)
        allowed &= sound < DUPLICATE_THRESHOLD
        if rec._songs[q]:
            allowed &= np.array([song != rec._songs[q] for song in rec._songs])
    allowed[ends] = False

    weaker, stronger = np.minimum(*links), np.maximum(*links)
    result, songs = [], set()
    for k in sorted(np.flatnonzero(allowed), key=lambda k: (-weaker[k], -stronger[k])):
        if len(result) == top_n:
            break
        if rec._songs[k] and rec._songs[k] in songs:
            continue
        songs.add(rec._songs[k])
        has = {t: (traits[0][t][k] >= SHARED, traits[1][t][k] >= SHARED) for t in TRAITS if t in all_blocks}
        result.append({
            **rec.info(rec.ids[k]), "score": float(weaker[k]),
            "link_start": float(links[0][k]), "link_end": float(links[1][k]),
            "from_start": [t for t, h in has.items() if h == (True, False)],
            "from_end": [t for t, h in has.items() if h == (False, True)],
            "both": [t for t, h in has.items() if h == (True, True)],
        })
    return {"direct": float(links[0][ends[1]]), "bridges": result}
