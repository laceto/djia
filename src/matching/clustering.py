"""Multi-block clustering of the track library.

Tracks are embedded from several independent *blocks* of features, then clustered:

    timbre    spectral/energy/MFCC/chroma statistics from our DSP (``features``)
    lowend    sub-bass, bassline, kick/perc/hat split (``features``)
    mood      Essentia happy/sad/relaxed/aggressive/approachability (``essentia_mood``)
    voice     Essentia P(voice), voice-gated P(female), our ``vocal_presence``
    rhythm    tempo folded to one octave, onset rate, beat confidence (``essentia_rhythm``;
              falls back to our own ``features.bpm`` when no Essentia rhythm data exists)

Each block is standardized, PCA-reduced, rescaled to unit total variance and multiplied by its
weight, so a block with many correlated columns (e.g. timbre) does not outvote a small one. Blocks
that are missing or mostly empty are skipped, so old databases and small test DBs still cluster.

Key is deliberately NOT a block: it says what mixes harmonically, not what a track sounds like.
Our rule-based ``mood`` table is not a block either (it barely correlates with Essentia).

The embedding is then cut by one of three algorithms (``algorithm=``):

    kmeans (default)   most stable on this library (resampling ARI ~0.7 at k=6, ~0.5 at the default k=12)
    agglomerative      average-linkage over cosine distance; used when ``distance_threshold`` is given
    hdbscan            density-based, leaves odd tracks as label 0

The library is a continuum rather than a set of dense, separated styles: HDBSCAN returns one huge
cluster plus a handful of outliers, and silhouette scores are low (~0.07-0.1) for every method. The
clusters are therefore best read as *crates* (partitions of a continuum), not natural species.
"""

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

logger = logging.getLogger(__name__)

MOOD_DIMENSIONS = (
    "dark",
    "hypnotic",
    "euphoric",
    "aggressive",
    "industrial",
    "minimal",
)

DEFAULT_DISTANCE_THRESHOLD = 0.25
NOISE_LABEL = 0  # HDBSCAN "unclustered" tracks; real clusters are 1-based

# Feature columns per block (only those present and populated in the DB are used).
TIMBRE_COLUMNS = (
    "spectral_centroid_mean", "spectral_centroid_std", "spectral_rolloff_mean",
    "spectral_flux_mean", "harmonic_ratio", "percussive_ratio", "mfcc_mean", "mfcc_std",
    "mfcc_delta_mean", "chroma_variance", "chroma_entropy", "rms_mean", "rms_std", "rms_peak",
    "spectral_flatness", "crest_factor", "onset_strength_mean", "onset_strength_std",
    "beat_strength", "zero_crossing_rate", "roughness",
)
LOWEND_COLUMNS = (
    "sub_ratio", "bass_ratio", "kick_rate", "perc_rate", "hat_rate", "sub_presence",
    "sub_flatness", "sub_peak_share", "rumble_score", "pump_depth", "sub_gap_ratio",
    "bassline_rolling", "bassline_deep_sub", "bassline_offbeat", "bassline_staccato",
    "bassline_drone",
)
# Essentia danceability/engagement saturate near 1.0 on techno/house, so they are not used.
MOOD_COLUMNS = ("happy", "sad", "relaxed", "aggressive", "approachability")

BLOCK_NAMES = ("timbre", "lowend", "mood", "voice", "rhythm")

MIN_COLUMN_COVERAGE = 0.5  # a column needs at least this share of non-null values
CLIP_SIGMA = 5.0  # winsorize standardized values so outliers do not dominate a block
PCA_VARIANCE = 0.90
BPM_LOW, BPM_HIGH = 90.0, 180.0  # tempo octave that DJ-relevant house/techno folds into


# ---------------------------------------------------------------------------
# A2: loading blocks
# ---------------------------------------------------------------------------

def _tables(conn: sqlite3.Connection) -> set:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _fold_bpm_log2(bpm: np.ndarray) -> np.ndarray:
    """Fold tempo into [BPM_LOW, BPM_HIGH) by octaves (half/double time are the same groove)
    and return log2 of it. NaN stays NaN."""
    out = np.full(bpm.shape, np.nan)
    ok = np.isfinite(bpm) & (bpm > 0)
    folded = bpm[ok].astype(float)
    while True:
        low, high = folded < BPM_LOW, folded >= BPM_HIGH
        if not (low.any() or high.any()):
            break
        folded = np.where(low, folded * 2.0, folded)
        folded = np.where(high, folded / 2.0, folded)
    out[ok] = np.log2(folded)
    return out


def _load_blocks(
    conn: sqlite3.Connection, ids: Sequence[int]
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Return ``{block: (column_names, raw_matrix)}`` for ``ids`` (rows in ``ids`` order).

    Values may be NaN; preparation (imputation, dropping weak columns) happens in ``_prep_block``.
    """
    index = {tid: i for i, tid in enumerate(ids)}
    n = len(ids)
    have = _tables(conn)

    def fetch(sql: str) -> Dict[str, np.ndarray]:
        cur = conn.execute(sql)
        names = [d[0] for d in cur.description][1:]
        cols = {name: np.full(n, np.nan) for name in names}
        for row in cur:
            i = index.get(row[0])
            if i is None:
                continue
            for name, value in zip(names, row[1:]):
                if value is not None:
                    cols[name][i] = float(value)
        return cols

    feat_cols = {r[1] for r in conn.execute("PRAGMA table_info(features)")}

    def feat(columns: Sequence[str]) -> Dict[str, np.ndarray]:
        use = [c for c in columns if c in feat_cols]
        return fetch(f"SELECT track_id, {', '.join(use)} FROM features") if use else {}

    blocks: Dict[str, Tuple[List[str], np.ndarray]] = {}

    def add(name: str, cols: Dict[str, np.ndarray]) -> None:
        if cols:
            blocks[name] = (list(cols), np.column_stack(list(cols.values())))

    add("timbre", feat(TIMBRE_COLUMNS))
    add("lowend", feat(LOWEND_COLUMNS))

    if "essentia_mood" in have:
        add("mood", fetch(f"SELECT track_id, {', '.join(MOOD_COLUMNS)} FROM essentia_mood"))

    voice: Dict[str, np.ndarray] = {}
    if "essentia_voice" in have:
        ev = fetch("SELECT track_id, voice_prob, female_prob FROM essentia_voice")
        voice["voice_prob"] = ev["voice_prob"]
        # gender only means something where there is a voice: soft-gate it by P(voice)
        voice["female_gated"] = ev["voice_prob"] * ev["female_prob"]
    voice.update(feat(["vocal_presence"]))
    add("voice", voice)

    rhythm: Dict[str, np.ndarray] = {}
    er = (
        fetch("SELECT track_id, bpm, onset_rate, beat_confidence FROM essentia_rhythm")
        if "essentia_rhythm" in have else {}
    )
    if er and np.isfinite(er["bpm"]).mean() >= MIN_COLUMN_COVERAGE:
        rhythm["bpm_log2"] = _fold_bpm_log2(er["bpm"])
        rhythm["onset_rate"] = er["onset_rate"]
        rhythm["beat_confidence"] = er["beat_confidence"]
    elif "bpm" in feat_cols:  # old DBs: our own tempo (less reliable than Essentia's)
        rhythm["bpm_log2"] = _fold_bpm_log2(feat(["bpm"])["bpm"])
    add("rhythm", rhythm)

    return blocks


# ---------------------------------------------------------------------------
# A3: embedding
# ---------------------------------------------------------------------------

def _prep_block(raw: np.ndarray, weight: float) -> Optional[np.ndarray]:
    """Standardize, PCA-reduce and rescale one block. None if nothing usable is left."""
    coverage = np.isfinite(raw).mean(axis=0)
    X = raw[:, coverage >= MIN_COLUMN_COVERAGE].astype(float)
    if X.shape[1] == 0:
        return None
    medians = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, medians)
    std = X.std(axis=0)
    keep = std > 1e-12
    if not keep.any():
        return None
    X = X[:, keep]
    Z = np.clip((X - X.mean(axis=0)) / X.std(axis=0), -CLIP_SIGMA, CLIP_SIGMA)
    if Z.shape[0] > 1 and Z.shape[1] > 1:
        Z = PCA(n_components=PCA_VARIANCE, svd_solver="full").fit_transform(Z)
    total_var = float(Z.var(axis=0).sum())
    if total_var <= 1e-12:
        return None
    return Z * (weight / np.sqrt(total_var))  # unit total variance, times weight


def embed_library(
    db_path: str = "db/djia.db",
    blocks: Optional[Sequence[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[List[int], np.ndarray, Dict[str, int]]:
    """Embed every track that has a ``features`` row.

    Args:
        db_path: Path to the SQLite database.
        blocks: Block names to use (default: all of ``BLOCK_NAMES``). Unavailable blocks are skipped.
        weights: Per-block multiplier (default 1.0 each). A block's share of squared distance scales
            with weight**2.

    Returns:
        ``(track_ids, embedding, used)`` where ``used`` maps each block actually used to its number
        of embedding dimensions. With fewer than two tracks there is nothing to standardize
        against: ``used`` is empty and the embedding is all zeros.

    Raises:
        FileNotFoundError: if the database does not exist.
        ValueError: on an unknown block name or if no block has usable data.
    """
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    wanted = tuple(blocks) if blocks is not None else BLOCK_NAMES
    unknown = set(wanted) - set(BLOCK_NAMES)
    if unknown:
        raise ValueError(f"Unknown block(s) {sorted(unknown)}; choose from {list(BLOCK_NAMES)}")
    weights = weights or {}

    conn = sqlite3.connect(db_path)
    try:
        ids = [r[0] for r in conn.execute(
            "SELECT t.id FROM tracks t JOIN features f ON f.track_id = t.id ORDER BY t.id")]
        if len(ids) < 2:  # nothing to standardize against
            return ids, np.zeros((len(ids), 1)), {}
        raw_blocks = _load_blocks(conn, ids)
    finally:
        conn.close()

    parts, used = [], {}
    for name in wanted:
        if name not in raw_blocks:
            continue
        Z = _prep_block(raw_blocks[name][1], float(weights.get(name, 1.0)))
        if Z is None:
            continue
        parts.append(Z)
        used[name] = Z.shape[1]
    if not parts:
        raise ValueError("No feature block has usable data")
    logger.info("Embedding %d tracks from blocks %s", len(ids), used)
    return ids, np.hstack(parts), used


# ---------------------------------------------------------------------------
# A4: cutting
# ---------------------------------------------------------------------------

ALGORITHMS = ("kmeans", "agglomerative", "hdbscan")


def _default_min_cluster_size(n: int) -> int:
    return max(5, n // 100)


def _default_k(n: int) -> int:
    """Default number of crates: about sqrt(n)/3, between 2 and 12 (12 for the 1.3k-track library)."""
    return int(min(12, max(2, round(np.sqrt(n) / 3))))


def _cut_agglomerative(
    Z: np.ndarray, method: str, n_clusters: Optional[int], distance_threshold: Optional[float]
) -> np.ndarray:
    dists = pdist(Z, metric="cosine")
    # cosine distance is undefined for all-zero rows (nan) and float error gives tiny negatives
    dists = np.clip(np.nan_to_num(dists, nan=1.0, posinf=1.0, neginf=0.0), 0.0, None)
    tree = linkage(dists, method=method)
    if n_clusters is not None:
        return fcluster(tree, t=max(1, min(int(n_clusters), len(Z))), criterion="maxclust")
    return fcluster(tree, t=float(distance_threshold), criterion="distance")


def _cut(
    Z: np.ndarray,
    method: str,
    algorithm: Optional[str],
    n_clusters: Optional[int],
    distance_threshold: Optional[float],
    min_cluster_size: Optional[int],
    random_state: int = 0,
) -> np.ndarray:
    """Cluster embedding rows -> 1-based labels (``NOISE_LABEL`` for HDBSCAN noise)."""
    n = len(Z)
    if algorithm is None:
        algorithm = "agglomerative" if distance_threshold is not None else "kmeans"
    if algorithm == "agglomerative":
        if n_clusters is None and distance_threshold is None:
            distance_threshold = DEFAULT_DISTANCE_THRESHOLD
        return _cut_agglomerative(Z, method, n_clusters, distance_threshold)
    if algorithm == "kmeans":
        if distance_threshold is not None:
            raise ValueError("distance_threshold needs algorithm='agglomerative'")
        k = max(1, min(int(n_clusters) if n_clusters is not None else _default_k(n), n))
        return KMeans(k, n_init=10, random_state=random_state).fit_predict(Z) + 1
    if algorithm == "hdbscan":
        if n_clusters is not None or distance_threshold is not None:
            raise ValueError("hdbscan chooses the number of clusters itself")
        mcs = min_cluster_size or _default_min_cluster_size(n)
        if n < 2 * mcs:  # too small for density clustering to mean anything
            logger.info("Only %d tracks (< 2 x min_cluster_size=%d): using the distance-threshold cut", n, mcs)
            return _cut_agglomerative(Z, method, None, DEFAULT_DISTANCE_THRESHOLD)
        raw = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(Z)  # -1 = noise, clusters 0..k-1
        return np.where(raw < 0, NOISE_LABEL, raw + 1)
    raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {list(ALGORITHMS)}")


def cluster_library(
    db_path: str = "db/djia.db",
    method: str = "average",
    n_clusters: Optional[int] = None,
    distance_threshold: Optional[float] = None,
    algorithm: Optional[str] = None,
    min_cluster_size: Optional[int] = None,
    blocks: Optional[Sequence[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[int, int]:
    """Cluster every track from its multi-block embedding (see module docstring).

    Args:
        db_path: Path to the SQLite database.
        method: scipy linkage method for the agglomerative algorithm ('average' pairs best with
            cosine distance; 'ward' is not supported here).
        n_clusters: Number of clusters (kmeans, or the agglomerative tree cut with maxclust).
            Default for kmeans: about sqrt(n)/3, capped at 12.
        distance_threshold: Cut the agglomerative tree at this cosine distance (selects the
            agglomerative algorithm). Mutually exclusive with ``n_clusters``.
        algorithm: 'kmeans' (default), 'agglomerative' or 'hdbscan'. Defaults to agglomerative
            when ``distance_threshold`` is given.
        min_cluster_size: HDBSCAN minimum cluster size (default ``max(5, n // 100)``).
        blocks: Feature blocks to use (default all that have data).
        weights: Per-block weights, e.g. ``{"mood": 2.0}``.

    Returns:
        ``{track_id: label}``. Labels are 1-based. With ``algorithm='hdbscan'``, tracks that belong
        to no dense cluster get ``NOISE_LABEL`` (0). Empty dict if the library has no tracks.

    Raises:
        FileNotFoundError: if the database does not exist.
        ValueError: if both cut arguments are given, or an algorithm or block name is unknown.
    """
    if n_clusters is not None and distance_threshold is not None:
        raise ValueError("Pass either n_clusters or distance_threshold, not both")
    if method == "ward":
        raise ValueError("ward needs Euclidean observations; use 'average', 'complete' or 'single'")

    ids, Z, _ = embed_library(db_path, blocks=blocks, weights=weights)
    if not ids:
        return {}
    if len(ids) == 1:
        return {ids[0]: 1}
    labels = _cut(Z, method, algorithm, n_clusters, distance_threshold, min_cluster_size)
    return {tid: int(label) for tid, label in zip(ids, labels)}


# ---------------------------------------------------------------------------
# A5: quality and display
# ---------------------------------------------------------------------------

def cluster_stability(
    db_path: str = "db/djia.db",
    n_rounds: int = 10,
    fraction: float = 0.8,
    random_state: int = 0,
    **cluster_kwargs,
) -> Dict[str, float]:
    """How stable is the clustering under resampling?

    Embeds once, then repeatedly re-clusters a random ``fraction`` of the tracks and compares
    each result with the full clustering on the shared tracks using the adjusted Rand index
    (1 = identical groupings, ~0 = no better than chance). This tests the cutting step, not the
    embedding. ``cluster_kwargs`` are the cut arguments of ``cluster_library``
    (n_clusters, distance_threshold, algorithm, min_cluster_size, method, blocks, weights).
    """
    blocks = cluster_kwargs.pop("blocks", None)
    weights = cluster_kwargs.pop("weights", None)
    method = cluster_kwargs.pop("method", "average")
    n_clusters = cluster_kwargs.pop("n_clusters", None)
    distance_threshold = cluster_kwargs.pop("distance_threshold", None)
    min_cluster_size = cluster_kwargs.pop("min_cluster_size", None)
    algorithm = cluster_kwargs.pop("algorithm", None)
    if cluster_kwargs:
        raise TypeError(f"Unexpected arguments: {sorted(cluster_kwargs)}")

    ids, Z, _ = embed_library(db_path, blocks=blocks, weights=weights)
    n = len(ids)
    if n < 4:
        return {"mean_ari": float("nan"), "std_ari": float("nan"), "n_rounds": 0}
    full = _cut(Z, method, algorithm, n_clusters, distance_threshold, min_cluster_size)
    rng = np.random.default_rng(random_state)
    k = max(3, int(round(fraction * n)))
    scores = []
    for _ in range(n_rounds):
        pick = np.sort(rng.choice(n, size=k, replace=False))
        sub = _cut(Z[pick], method, algorithm, n_clusters, distance_threshold, min_cluster_size)
        scores.append(adjusted_rand_score(full[pick], sub))
    return {
        "mean_ari": float(np.mean(scores)),
        "std_ari": float(np.std(scores)),
        "n_rounds": n_rounds,
    }


def _mean(values) -> Optional[float]:
    """Mean of the non-None values, or None if there are none."""
    nums = [float(v) for v in values if v is not None]
    return sum(nums) / len(nums) if nums else None


def _std(values) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    return float(np.std(nums)) if nums else None


def _modal_key(values) -> Optional[str]:
    keys = [v for v in values if v]
    if not keys:
        return None
    counts: Dict[str, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return max(counts, key=counts.get)


def _dominant_mood(members: List[Dict]) -> Optional[str]:
    best_dim, best_val = None, None
    for dim in MOOD_DIMENSIONS:
        avg = _mean([m.get(dim) for m in members])
        if avg is not None and (best_val is None or avg > best_val):
            best_dim, best_val = dim, avg
    return best_dim


def describe_clusters(
    labels: Dict[int, int], db_path: str = "db/djia.db"
) -> List[Dict]:
    """Summarize each cluster for human display.

    Args:
        labels: ``track_id -> cluster_label`` mapping from ``cluster_library``.
        db_path: Path to the SQLite database.

    Returns:
        List of per-cluster summary dicts, sorted by cluster size descending: size, BPM
        mean/spread (our DSP), modal Camelot key, dominant rule-based mood, mean
        sub_ratio/vocal_presence, example track names, plus Essentia means when those tables exist
        (``essentia_bpm_mean``, ``happy_mean``, ``relaxed_mean``, ``aggressive_mean``,
        ``approachability_mean``, ``voice_prob_mean``; otherwise None).
    """
    if not labels:
        return []

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        have = _tables(conn)
        select = [
            "t.id", "t.file_name", "t.artist", "t.title",
            "f.bpm", "f.camelot_key", "f.sub_ratio", "f.bass_ratio",
            "f.kick_rate", "f.perc_rate", "f.hat_rate", "f.vocal_presence",
            "m.dark", "m.hypnotic", "m.euphoric", "m.aggressive",
            "m.industrial", "m.minimal",
        ]
        joins = ["LEFT JOIN features f ON t.id = f.track_id", "LEFT JOIN mood m ON t.id = m.track_id"]
        if "essentia_mood" in have:
            select += ["em.happy", "em.relaxed", "em.aggressive AS e_aggressive", "em.approachability"]
            joins.append("LEFT JOIN essentia_mood em ON t.id = em.track_id")
        if "essentia_voice" in have:
            select.append("ev.voice_prob")
            joins.append("LEFT JOIN essentia_voice ev ON t.id = ev.track_id")
        if "essentia_rhythm" in have:
            select.append("er.bpm AS essentia_bpm")
            joins.append("LEFT JOIN essentia_rhythm er ON t.id = er.track_id")
        rows = {
            row["id"]: dict(row)
            for row in conn.execute(f"SELECT {', '.join(select)} FROM tracks t {' '.join(joins)}")
        }
    finally:
        conn.close()

    grouped: Dict[int, List[int]] = {}
    for track_id, label in labels.items():
        grouped.setdefault(label, []).append(track_id)

    summaries = []
    for label, ids in grouped.items():
        members = [rows[i] for i in ids if i in rows]
        example_names = [
            (m.get("title") or m.get("file_name") or f"track {m['id']}")
            for m in members[:3]
        ]
        summaries.append(
            {
                "cluster": label,
                "size": len(ids),
                "bpm_mean": _mean([m.get("bpm") for m in members]),
                "bpm_std": _std([m.get("bpm") for m in members]),
                "camelot_key": _modal_key([m.get("camelot_key") for m in members]),
                "dominant_mood": _dominant_mood(members),
                "sub_ratio_mean": _mean([m.get("sub_ratio") for m in members]),
                "vocal_presence_mean": _mean([m.get("vocal_presence") for m in members]),
                "essentia_bpm_mean": _mean([m.get("essentia_bpm") for m in members]),
                "happy_mean": _mean([m.get("happy") for m in members]),
                "relaxed_mean": _mean([m.get("relaxed") for m in members]),
                "aggressive_mean": _mean([m.get("e_aggressive") for m in members]),
                "approachability_mean": _mean([m.get("approachability") for m in members]),
                "voice_prob_mean": _mean([m.get("voice_prob") for m in members]),
                "examples": example_names,
            }
        )

    summaries.sort(key=lambda s: s["size"], reverse=True)
    return summaries
