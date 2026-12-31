"""Anchored playlist generation over the whole library.

Given a few fixed tracks (anchors), build an ordered playlist of ``n_tracks``
in which the anchors stay in place and every other slot is filled from the
library so the sum of adjacent-track similarity is as high as possible.

Similarity (``build_similarity_matrix``) combines three equal-weight blocks —
the project's SIMILARITY_FEATURES (without BPM), the bassline/sub columns and
the Essentia mood/voice/onset scores — as a cosine, multiplied by the Camelot
key penalty and a BPM penalty that prefers Essentia's tempo over the stored
one (the stored BPM is quantized and has octave errors). Blocks whose data is
absent are skipped, so DBs without the Essentia tables still work.

Path search (``build_anchored_playlist``): candidate pool -> beam search per gap
between consecutive anchors -> local-search polish with anchors held fixed.
Everything is deterministic (no random restarts).
"""

from __future__ import annotations

import itertools
import json
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .similarity import SIMILARITY_FEATURES, bpm_penalty, camelot_penalty, fit_scaler, transform_one

logger = logging.getLogger(__name__)

BASS_COLUMNS = [
    "sub_presence", "sub_f0_hz", "sub_flatness", "rumble_score", "pump_depth",
    "sub_gap_ratio", "bassline_rolling", "bassline_deep_sub", "bassline_offbeat",
    "bassline_staccato", "bassline_drone",
]
ESSENTIA_COLUMNS = ["happy", "sad", "relaxed", "aggressive", "approachability", "voice_prob", "onset_rate"]
DEFAULT_WEIGHTS = {"base": 1.0, "bass": 1.0, "essentia": 1.0}
MIN_COVERAGE = 0.5
CLIP_SIGMA = 5.0
DUPLICATE_THRESHOLD = 0.98  # S >= this means the same audio under another file (22 such pairs in the real library)
VIOLATION_PENALTY = 1.0  # subtracted from an edge that breaks min_link / max_bpm_step
CACHE_NAME = "similarity_cache.npz"


# --------------------------------------------------------------------------- A1


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _std_block(columns: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Impute (median), drop sparse/constant columns, standardize, clip, scale by 1/sqrt(k)."""
    kept = []
    for values in columns.values():
        v = np.asarray(values, dtype=float)
        if np.isfinite(v).mean() < MIN_COVERAGE:
            continue
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        sd = v.std()
        if sd < 1e-12:
            continue
        kept.append(np.clip((v - v.mean()) / sd, -CLIP_SIGMA, CLIP_SIGMA))
    if not kept:
        return None
    return np.column_stack(kept) / np.sqrt(len(kept))


def _load(db_path: str) -> Tuple[List[int], Dict[int, dict], Dict[str, np.ndarray], Dict[int, str]]:
    """Return (ids, feature rows, per-id column arrays, labels) for tracks that have features."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        feats = {r["track_id"]: dict(r) for r in conn.execute("SELECT * FROM features")}
        labels = {}
        for r in conn.execute("SELECT id, artist, title, file_name FROM tracks"):
            labels[r["id"]] = (
                f"{r['artist']} - {r['title']}" if r["artist"] and r["title"] else (r["title"] or r["file_name"])
            )
        ess: Dict[int, dict] = {}
        if _table_exists(conn, "essentia_mood"):
            for r in conn.execute("SELECT * FROM essentia_mood"):
                ess.setdefault(r["track_id"], {}).update(
                    happy=r["happy"], sad=r["sad"], relaxed=r["relaxed"],
                    aggressive=r["aggressive"], approachability=r["approachability"])
        if _table_exists(conn, "essentia_voice"):
            for r in conn.execute("SELECT track_id, voice_prob FROM essentia_voice"):
                ess.setdefault(r["track_id"], {})["voice_prob"] = r["voice_prob"]
        if _table_exists(conn, "essentia_rhythm"):
            for r in conn.execute("SELECT track_id, bpm, onset_rate FROM essentia_rhythm"):
                ess.setdefault(r["track_id"], {}).update(essentia_bpm=r["bpm"], onset_rate=r["onset_rate"])
    finally:
        conn.close()
    ids = sorted(i for i in feats if i in labels)
    cols: Dict[str, np.ndarray] = {}
    for c in BASS_COLUMNS:
        cols[c] = np.array([feats[i].get(c) if feats[i].get(c) is not None else np.nan for i in ids], dtype=float)
    for c in ESSENTIA_COLUMNS + ["essentia_bpm"]:
        cols[c] = np.array([ess.get(i, {}).get(c) if ess.get(i, {}).get(c) is not None else np.nan for i in ids], dtype=float)
    cols["stored_bpm"] = np.array([feats[i].get("bpm") if feats[i].get("bpm") is not None else np.nan for i in ids], dtype=float)
    return ids, {i: feats[i] for i in ids}, cols, labels


def _key_penalty_matrix(keys: Sequence[Optional[str]]) -> np.ndarray:
    uniq = sorted({k or "" for k in keys})
    pos = {k: i for i, k in enumerate(uniq)}
    table = np.array([[camelot_penalty(a or None, b or None) for b in uniq] for a in uniq])
    idx = np.array([pos[k or ""] for k in keys])
    return table[np.ix_(idx, idx)]


def _bpm_penalty_matrix(bpm: np.ndarray) -> np.ndarray:
    """Vectorized twin of similarity.bpm_penalty (missing/zero BPM -> 0.5)."""
    a, b = bpm[:, None], bpm[None, :]
    missing = ~(np.nan_to_num(a) > 0) | ~(np.nan_to_num(b) > 0)
    diff = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = diff / np.maximum(a, b)
    out = np.select(
        [diff < 0.5, pct < 0.02, pct < 0.05, pct < 0.10, pct < 0.20],
        [1.0, 0.95, 0.85, 0.65, 0.40], default=0.15)
    return np.where(missing, 0.5, out)


def build_similarity_matrix(
    db_path: str,
    weights: Optional[Dict[str, float]] = None,
    use_cache: bool = True,
) -> Tuple[List[int], np.ndarray, dict]:
    """Full n x n similarity matrix (diagonal 1.0) over every track that has features.

    Returns ``(ids, S, info)``; ``info`` has ``blocks`` (blocks actually used),
    ``bpm`` (BPM per track used for the penalty, Essentia first), ``keys``,
    ``labels`` (id -> "artist - title") and ``cached`` (bool).
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    unknown = set(w) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"Unknown block weight(s): {sorted(unknown)}; expected {sorted(DEFAULT_WEIGHTS)}")
    stat = Path(db_path).stat()
    # The columns are part of the signature so that a cache from an older feature set is rebuilt.
    signature = json.dumps([stat.st_size, stat.st_mtime_ns, sorted(w.items()),
                            SIMILARITY_FEATURES, BASS_COLUMNS, ESSENTIA_COLUMNS])
    cache_path = Path(db_path).parent / CACHE_NAME
    ids, feats, cols, labels = _load(db_path)

    keys = [feats[i].get("camelot_key") for i in ids]
    bpm = np.where(np.isfinite(cols["essentia_bpm"]), cols["essentia_bpm"], cols["stored_bpm"])

    if use_cache and cache_path.exists():
        try:
            z = np.load(cache_path, allow_pickle=False)
            if str(z["signature"]) == signature and list(z["ids"]) == ids:
                return ids, z["S"], {"blocks": str(z["blocks"]).split(","), "bpm": bpm, "keys": keys,
                                     "labels": labels, "cached": True}
        except Exception as exc:  # corrupt cache: rebuild
            logger.warning("Ignoring unreadable similarity cache: %s", exc)

    blocks: Dict[str, np.ndarray] = {}
    rows = []
    for i in ids:
        d = dict(feats[i])
        d["id"] = i
        rows.append(d)
    scaler, means = fit_scaler(rows)
    base = np.array([transform_one(scaler, r, means) for r in rows])
    base = np.delete(base, SIMILARITY_FEATURES.index("bpm"), axis=1)
    base = np.clip(base, -CLIP_SIGMA, CLIP_SIGMA)
    blocks["base"] = base / np.sqrt(base.shape[1])
    bass = _std_block({c: cols[c] for c in BASS_COLUMNS})
    if bass is not None:
        blocks["bass"] = bass
    ess = _std_block({c: cols[c] for c in ESSENTIA_COLUMNS})
    if ess is not None:
        blocks["essentia"] = ess

    used = [b for b in blocks if w.get(b, 0) > 0]
    if not used:
        raise ValueError("No similarity block has usable data (check weights and DB contents)")
    V = np.hstack([blocks[b] * w[b] for b in used])
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.where(norms < 1e-12, 1.0, norms)
    S = np.clip(V @ V.T, 0.0, 1.0) * _key_penalty_matrix(keys) * _bpm_penalty_matrix(bpm)
    np.fill_diagonal(S, 1.0)

    if use_cache:
        try:
            np.savez_compressed(cache_path, ids=np.array(ids), S=S.astype(np.float32),
                                signature=signature, blocks=",".join(used))
        except OSError as exc:
            logger.warning("Could not write similarity cache: %s", exc)
    return ids, S, {"blocks": used, "bpm": bpm, "keys": keys, "labels": labels, "cached": False}


# --------------------------------------------------------------------------- A2


def _edge_weights(S: np.ndarray, bpm: np.ndarray, min_link: float, max_bpm_step: Optional[float]) -> np.ndarray:
    """Edge score = similarity, minus VIOLATION_PENALTY where min_link / max_bpm_step is broken."""
    W = S.copy()
    if min_link > 0:
        W = np.where(S < min_link, W - VIOLATION_PENALTY, W)
    if max_bpm_step is not None:
        diff = np.abs(bpm[:, None] - bpm[None, :])
        W = np.where(np.nan_to_num(diff, nan=np.inf) > max_bpm_step, W - VIOLATION_PENALTY, W)
    return W


def _path_score(W: np.ndarray, p: Sequence[int]) -> float:
    return float(sum(W[p[k], p[k + 1]] for k in range(len(p) - 1)))


def _order_anchors(W: np.ndarray, anchors: List[int]) -> List[int]:
    """Best open ordering of the anchors by direct similarity (brute force up to 7, else greedy+2-opt)."""
    if len(anchors) <= 2:
        return anchors
    if len(anchors) <= 7:
        return list(max(itertools.permutations(anchors), key=lambda q: _path_score(W, q)))
    p = [anchors[0]]
    rest = set(anchors[1:])
    while rest:
        nxt = max(rest, key=lambda j: W[p[-1], j])
        p.append(nxt)
        rest.remove(nxt)
    improved = True
    while improved:
        improved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                q = p[:i] + p[i:j + 1][::-1] + p[j + 1:]
                if _path_score(W, q) > _path_score(W, p) + 1e-12:
                    p, improved = q, True
    return p


def _gap_sizes(W: np.ndarray, anchor_order: List[int], n_fillers: int) -> List[int]:
    """Fillers per gap: even split, extras go to the gaps whose anchors are least similar."""
    gaps = len(anchor_order) - 1
    if gaps == 0:
        return [n_fillers]  # single anchor: all fillers follow it
    base, extra = divmod(n_fillers, gaps)
    sizes = [base] * gaps
    order = sorted(range(gaps), key=lambda g: W[anchor_order[g], anchor_order[g + 1]])
    for g in order[:extra]:
        sizes[g] += 1
    return sizes


def _candidate_pool(W: np.ndarray, anchor_order: List[int], pool_size: int, excluded: set) -> np.ndarray:
    pool = set()
    for a in anchor_order:
        pool.update(np.argsort(-W[a])[: pool_size + 1].tolist())
    for a, b in zip(anchor_order, anchor_order[1:]):
        bridge = np.minimum(W[a], W[b])
        pool.update(np.argsort(-bridge)[: pool_size + 1].tolist())
    pool -= set(anchor_order) | excluded
    return np.array(sorted(pool), dtype=int)


def _dup_map(S: np.ndarray, threshold: Optional[float]) -> Dict[int, set]:
    """index -> indices that are duplicates of it (same audio), empty when threshold is None."""
    if threshold is None:
        return {}
    d = S >= threshold
    np.fill_diagonal(d, False)
    return {int(i): set(np.nonzero(d[i])[0].tolist()) for i in np.nonzero(d.any(axis=1))[0]}


def _block(members: Sequence[int], dups: Dict[int, set]) -> set:
    out = set(members)
    for m in members:
        out |= dups.get(int(m), set())
    return out


def _beam_gap(W: np.ndarray, a: int, b: Optional[int], m: int, pool: np.ndarray,
              used: set, beam: int, dups: Dict[int, set]) -> List[int]:
    """Best ``m`` distinct fillers between anchor ``a`` and ``b`` (``b`` None = open end)."""
    if m == 0:
        return []
    beams: List[Tuple[float, List[int]]] = [(0.0, [])]
    for _ in range(m):
        cand: List[Tuple[float, float, List[int]]] = []
        for score, path in beams:
            last = path[-1] if path else a
            blocked = used | _block(path, dups)
            gains = W[last, pool]
            heur = 0.5 * W[pool, b] if b is not None else 0.0
            order = np.argsort(-(gains + heur))
            taken = 0
            for k in order:
                c = int(pool[k])
                if c in blocked:
                    continue
                cand.append((score + float(gains[k]) + float(heur[k] if b is not None else 0.0),
                             score + float(gains[k]), path + [c]))
                taken += 1
                if taken >= beam:
                    break
        if not cand:
            raise ValueError("Candidate pool exhausted - raise pool_size or lower n_tracks")
        cand.sort(key=lambda t: -t[0])
        beams = [(s, p) for _, s, p in cand[:beam]]
    best = max(beams, key=lambda sp: sp[0] + (W[sp[1][-1], b] if b is not None else 0.0))
    return best[1]


def _polish(W: np.ndarray, seq: List[int], fixed: set, pool: np.ndarray,
            dups: Dict[int, set], max_rounds: int = 50) -> List[int]:
    """Local search with fixed positions: replace / swap / reverse / move a filler."""
    seq = seq[:]
    n = len(seq)
    free = [i for i in range(n) if seq[i] not in fixed]
    best = _path_score(W, seq)
    for _ in range(max_rounds):
        improved = False
        # replace a filler by an unused pool track
        for i in free:
            in_use = _block([t for k, t in enumerate(seq) if k != i], dups)
            left = seq[i - 1] if i > 0 else None
            right = seq[i + 1] if i < n - 1 else None
            gain = np.zeros(len(pool))
            if left is not None:
                gain += W[left, pool]
            if right is not None:
                gain += W[pool, right]
            cur = (W[left, seq[i]] if left is not None else 0.0) + (W[seq[i], right] if right is not None else 0.0)
            mask = np.array([int(c) in in_use for c in pool])
            gain[mask] = -np.inf
            k = int(np.argmax(gain))
            if gain[k] > cur + 1e-12:
                seq[i] = int(pool[k])
                improved = True
        best = _path_score(W, seq)
        # swap two fillers
        for x in range(len(free)):
            for y in range(x + 1, len(free)):
                i, j = free[x], free[y]
                q = seq[:]
                q[i], q[j] = q[j], q[i]
                s = _path_score(W, q)
                if s > best + 1e-12:
                    seq, best, improved = q, s, True
        # reverse a run of fillers (no anchor inside)
        for i in range(n):
            for j in range(i + 1, n):
                if seq[i] in fixed or seq[j] in fixed or any(seq[t] in fixed for t in range(i, j + 1)):
                    continue
                q = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                s = _path_score(W, q)
                if s > best + 1e-12:
                    seq, best, improved = q, s, True
        # move a filler to another slot (anchors keep their relative order)
        for i in [t for t in range(n) if seq[t] not in fixed]:
            item = seq[i]
            rest = seq[:i] + seq[i + 1:]
            for k in range(len(rest) + 1):
                if k == i:
                    continue
                q = rest[:k] + [item] + rest[k:]
                s = _path_score(W, q)
                if s > best + 1e-12:
                    seq, best, improved = q, s, True
                    break
            else:
                continue
            break
        if not improved:
            break
    return seq


def build_anchored_playlist(
    db_path: str,
    anchors: Sequence[int],
    n_tracks: int,
    *,
    keep_anchor_order: bool = True,
    min_link: float = 0.0,
    max_bpm_step: Optional[float] = None,
    exclude: Sequence[int] = (),
    pool_size: int = 80,
    beam: int = 60,
    duplicate_threshold: Optional[float] = DUPLICATE_THRESHOLD,
    weights: Optional[Dict[str, float]] = None,
    use_cache: bool = True,
) -> dict:
    """Build an ordered playlist of ``n_tracks`` that contains every anchor.

    Anchors keep their relative order unless ``keep_anchor_order=False`` (then the
    best order is chosen). ``min_link`` and ``max_bpm_step`` are soft constraints:
    violating links are heavily penalised so the search avoids them, and any that
    remain are reported in ``weak_links``.

    Returns a dict: ``ids``, ``labels``, ``anchor_positions``, ``links`` (score of
    each adjacent pair), ``total``, ``mean_link``, ``weak_links`` (positions of links
    below ``min_link`` or above ``max_bpm_step``), ``bpm``, ``keys``, ``blocks``.

    Tracks whose similarity to an already-chosen track is at least
    ``duplicate_threshold`` are treated as the same audio saved twice and never
    both used (``None`` disables this). An anchor's duplicate is therefore excluded too.
    """
    anchors = list(anchors)
    if not anchors:
        raise ValueError("At least one anchor track id is required")
    if len(set(anchors)) != len(anchors):
        raise ValueError("Duplicate anchor ids")
    if n_tracks < len(anchors):
        raise ValueError(f"n_tracks ({n_tracks}) must be at least the number of anchors ({len(anchors)})")

    ids, S, info = build_similarity_matrix(db_path, weights=weights, use_cache=use_cache)
    index = {t: k for k, t in enumerate(ids)}
    missing = [a for a in anchors if a not in index]
    if missing:
        raise ValueError(f"Anchor track(s) not in library or without features: {missing}")
    bpm = info["bpm"]
    W = _edge_weights(S, bpm, min_link, max_bpm_step)
    anchor_idx = [index[a] for a in anchors]
    order = anchor_idx if keep_anchor_order else _order_anchors(W, anchor_idx)
    dups = _dup_map(S, duplicate_threshold)
    excluded = ({index[t] for t in exclude if t in index} | _block(order, dups)) - set(order)
    clash = [(a, b) for a in order for b in order if a < b and b in dups.get(a, set())]
    if clash:
        raise ValueError("Two anchors are duplicates of the same audio: "
                         + ", ".join(f"{ids[a]}/{ids[b]}" for a, b in clash))
    pool = _candidate_pool(W, order, pool_size, excluded)
    if len(pool) < n_tracks - len(order):
        raise ValueError(f"Only {len(pool)} candidate tracks for {n_tracks - len(order)} slots - raise pool_size")

    sizes = _gap_sizes(W, order, n_tracks - len(order))
    used: set = set(order)
    seq: List[int] = [order[0]]
    if len(order) == 1:
        fill = _beam_gap(W, order[0], None, sizes[0], pool, used, beam, dups)
        used |= _block(fill, dups)
        seq += fill
    else:
        for g, m in enumerate(sizes):
            a, b = order[g], order[g + 1]
            fill = _beam_gap(W, a, b, m, pool, used, beam, dups)
            used |= _block(fill, dups)
            seq += fill + [b]
    seq = _polish(W, seq, set(order), pool, dups)

    links = [float(S[seq[k], seq[k + 1]]) for k in range(len(seq) - 1)]
    weak = [k for k in range(len(seq) - 1)
            if (min_link > 0 and links[k] < min_link)
            or (max_bpm_step is not None and abs(bpm[seq[k]] - bpm[seq[k + 1]]) > max_bpm_step)]
    return {
        "ids": [ids[k] for k in seq],
        "labels": [info["labels"][ids[k]] for k in seq],
        "anchor_positions": [seq.index(a) for a in order],
        "links": links,
        "total": float(sum(links)),
        "mean_link": float(np.mean(links)) if links else 0.0,
        "weak_links": weak,
        "bpm": [float(bpm[k]) if np.isfinite(bpm[k]) else None for k in seq],
        "keys": [info["keys"][k] for k in seq],
        "blocks": info["blocks"],
    }
