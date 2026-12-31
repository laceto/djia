"""Tracks that connect two others, or two blocks of a set: from A to C through B.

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


def _group_link(rec: TrackRecommender, blocks: dict[str, np.ndarray], group: list[int]) -> dict:
    """Mean link and mean trait similarity of every track to a group, and which tracks copy one of its songs."""
    links, traits, copies = [], [], np.zeros(len(rec.ids), dtype=bool)
    for q in group:
        sound, per_block = _similarities(blocks, q)
        penalty = np.array([camelot_penalty(rec.keys[q], key) * bpm_penalty(rec._bpm(q), rec._bpm(k))
                            for k, key in enumerate(rec.keys)])
        # (cos + 1) / 2 and not a clip at 0: two contrasting ends would leave every candidate at 0.
        links.append((sound + 1) / 2 * penalty)
        traits.append(per_block)
        copies |= sound >= DUPLICATE_THRESHOLD
        if rec._songs[q]:
            copies |= np.array([song == rec._songs[q] for song in rec._songs])
    return {"link": np.mean(links, axis=0), "copies": copies,
            "traits": {t: np.mean([p[t] for p in traits], axis=0) for t in blocks}}


def find_bridges(rec: TrackRecommender, start: int | list[int], end: int | list[int], top_n: int = 10) -> dict:
    """
    Best bridges from ``start`` to ``end``, each one track ID or a list of IDs (a block of the set).

    For a block the link is the mean over its tracks, so a bridge has to fit the block as a whole.
    Returns ``direct`` (the link without a bridge) and ``bridges``: dicts with ``id``, ``label``, ``bpm``,
    ``key``, ``score``, ``link_start``, ``link_end`` and the traits ``from_start``, ``from_end``, ``both``.
    """
    groups = [list(dict.fromkeys([g] if isinstance(g, int) else g)) for g in (start, end)]
    if not all(groups):
        raise ValueError("Both ends need at least one track")
    for track_id in groups[0] + groups[1]:
        if track_id not in rec._pos:
            raise ValueError(f"Track {track_id} not found or not analyzed")
    if set(groups[0]) & set(groups[1]):
        raise ValueError("The same track is in both the start and the end")

    blocks = _all_blocks(rec)
    positions = [[rec._pos[i] for i in g] for g in groups]
    a, c = (_group_link(rec, blocks, p) for p in positions)
    allowed = ~(a["copies"] | c["copies"])
    allowed[positions[0] + positions[1]] = False

    weaker, stronger = np.minimum(a["link"], c["link"]), np.maximum(a["link"], c["link"])
    result, songs = [], set()
    for k in sorted(np.flatnonzero(allowed), key=lambda k: (-weaker[k], -stronger[k])):
        if len(result) == top_n:
            break
        if rec._songs[k] and rec._songs[k] in songs:
            continue
        songs.add(rec._songs[k])
        has = {t: (a["traits"][t][k] >= SHARED, c["traits"][t][k] >= SHARED) for t in TRAITS if t in blocks}
        result.append({
            **rec.info(rec.ids[k]), "score": float(weaker[k]),
            "link_start": float(a["link"][k]), "link_end": float(c["link"][k]),
            "from_start": [t for t, h in has.items() if h == (True, False)],
            "from_end": [t for t, h in has.items() if h == (False, True)],
            "both": [t for t, h in has.items() if h == (True, True)],
        })
    return {"direct": float(a["link"][positions[1]].mean()), "bridges": result}
