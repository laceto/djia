"""Tests for hierarchical clustering of the track library."""

import numpy as np
import pytest

from src.database.schema import init_db
from src.matching.clustering import cluster_library, describe_clusters
from src.matching.similarity import SIMILARITY_FEATURES


# Two well-separated archetypes across the full feature vector so average-linkage
# cosine clustering has an unambiguous 2-way cut.
_GROUP_A = {  # bright, vocal, minimal low-end
    "bpm": 128.0, "spectral_centroid_mean": 4000.0, "spectral_centroid_std": 200.0,
    "spectral_rolloff_mean": 9000.0, "spectral_flux_mean": 0.08, "harmonic_ratio": 0.7,
    "percussive_ratio": 0.3, "mfcc_mean": 60.0, "mfcc_std": 6.0, "mfcc_delta_mean": 1.5,
    "chroma_variance": 0.6, "chroma_entropy": 2.6, "rms_mean": 0.12, "rms_std": 0.03,
    "rms_peak": 0.4, "sub_ratio": 0.10, "bass_ratio": 0.25, "kick_rate": 2.0,
    "perc_rate": 5.0, "hat_rate": 8.0, "vocal_presence": 0.35,
}
_GROUP_B = {  # dark, sub-heavy, instrumental
    "bpm": 134.0, "spectral_centroid_mean": 1500.0, "spectral_centroid_std": 90.0,
    "spectral_rolloff_mean": 4000.0, "spectral_flux_mean": 0.03, "harmonic_ratio": 0.85,
    "percussive_ratio": 0.15, "mfcc_mean": 30.0, "mfcc_std": 3.0, "mfcc_delta_mean": 0.6,
    "chroma_variance": 0.3, "chroma_entropy": 2.0, "rms_mean": 0.2, "rms_std": 0.05,
    "rms_peak": 0.6, "sub_ratio": 0.45, "bass_ratio": 0.42, "kick_rate": 3.2,
    "perc_rate": 1.5, "hat_rate": 1.0, "vocal_presence": 0.02,
}

_COLUMNS = list(_GROUP_A.keys())


def _insert(conn, title, base, rng):
    conn.execute(
        "INSERT INTO tracks (file_path, file_name, format, duration, title) "
        "VALUES (?, ?, ?, ?, ?)",
        (f"{title}.wav", f"{title}.wav", "wav", 300.0, title),
    )
    track_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    # Small per-track jitter so members aren't identical but stay in-group.
    values = [track_id] + [
        base[col] * (1.0 + rng.standard_normal() * 0.02) for col in _COLUMNS
    ]
    placeholders = ", ".join(["?"] * (len(_COLUMNS) + 1))
    conn.execute(
        f"INSERT INTO features (track_id, {', '.join(_COLUMNS)}) "
        f"VALUES ({placeholders})",
        values,
    )
    return track_id


@pytest.fixture
def two_group_db(tmp_path):
    """DB with two clearly-separated groups of 3 tracks each."""
    db_path = tmp_path / "cluster_test.db"
    conn = init_db(str(db_path))
    rng = np.random.default_rng(42)
    ids = {"A": [], "B": []}
    for i in range(3):
        ids["A"].append(_insert(conn, f"A{i}", _GROUP_A, rng))
    for i in range(3):
        ids["B"].append(_insert(conn, f"B{i}", _GROUP_B, rng))
    conn.commit()
    conn.close()
    return str(db_path), ids


class TestClusterLibrary:
    def test_similarity_features_include_stem_proxies(self):
        for key in ("sub_ratio", "bass_ratio", "kick_rate", "perc_rate",
                    "hat_rate", "vocal_presence"):
            assert key in SIMILARITY_FEATURES

    def test_two_clusters_separate_the_groups(self, two_group_db):
        db_path, ids = two_group_db
        labels = cluster_library(db_path=db_path, n_clusters=2)

        assert len(labels) == 6
        a_labels = {labels[i] for i in ids["A"]}
        b_labels = {labels[i] for i in ids["B"]}
        # Each group internally consistent...
        assert len(a_labels) == 1
        assert len(b_labels) == 1
        # ...and distinct from the other group.
        assert a_labels != b_labels

    def test_n_clusters_respected(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path, n_clusters=3)
        assert len(set(labels.values())) == 3

    def test_distance_threshold_path(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path, distance_threshold=0.5)
        assert len(labels) == 6
        assert all(isinstance(v, int) for v in labels.values())

    def test_default_cut_when_no_args(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path)
        assert len(labels) == 6

    def test_mutually_exclusive_args_raise(self, two_group_db):
        db_path, _ = two_group_db
        with pytest.raises(ValueError):
            cluster_library(db_path=db_path, n_clusters=2, distance_threshold=0.3)

    def test_missing_db_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            cluster_library(db_path=str(tmp_path / "nope.db"))

    def test_empty_db_returns_empty(self, tmp_path):
        db_path = tmp_path / "empty.db"
        init_db(str(db_path)).close()
        assert cluster_library(db_path=str(db_path)) == {}

    def test_single_track(self, tmp_path):
        db_path = tmp_path / "one.db"
        conn = init_db(str(db_path))
        rng = np.random.default_rng(1)
        tid = _insert(conn, "solo", _GROUP_A, rng)
        conn.commit()
        conn.close()
        labels = cluster_library(db_path=str(db_path), n_clusters=2)
        assert labels == {tid: 1}


class TestDescribeClusters:
    def test_describe_returns_summaries(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path, n_clusters=2)
        summaries = describe_clusters(labels, db_path=db_path)

        assert len(summaries) == 2
        assert {s["size"] for s in summaries} == {3}
        # Sorted by size descending; each carries the display fields.
        for s in summaries:
            assert s["bpm_mean"] is not None
            assert "dominant_mood" in s
            assert "examples" in s and len(s["examples"]) <= 3

    def test_describe_empty_labels(self, two_group_db):
        db_path, _ = two_group_db
        assert describe_clusters({}, db_path=db_path) == []

    def test_sub_heavy_group_has_higher_sub_ratio(self, two_group_db):
        db_path, ids = two_group_db
        labels = cluster_library(db_path=db_path, n_clusters=2)
        summaries = describe_clusters(labels, db_path=db_path)
        by_label = {s["cluster"]: s for s in summaries}
        b_label = labels[ids["B"][0]]  # sub-heavy group
        a_label = labels[ids["A"][0]]  # bright group
        assert by_label[b_label]["sub_ratio_mean"] > by_label[a_label]["sub_ratio_mean"]


# --- multi-block clustering -------------------------------------------------

import sqlite3  # noqa: E402

from src.matching.clustering import (  # noqa: E402
    BPM_HIGH, BPM_LOW, _fold_bpm_log2, _load_blocks, cluster_stability, embed_library,
)


def _db_with_groups(tmp_path, per_group=3, name="blocks.db"):
    db_path = str(tmp_path / name)
    conn = init_db(db_path)
    rng = np.random.default_rng(7)
    ids = {"A": [], "B": []}
    for g, base in (("A", _GROUP_A), ("B", _GROUP_B)):
        for i in range(per_group):
            ids[g].append(_insert(conn, f"{g}{i}", base, rng))
    conn.commit()
    conn.close()
    return db_path, ids


def _add_essentia_mood(db_path, rows):
    """rows: {track_id: (happy, sad, relaxed, aggressive, approachability)}"""
    conn = sqlite3.connect(db_path)
    for tid, vals in rows.items():
        conn.execute(
            "INSERT INTO essentia_mood (track_id, happy, sad, relaxed, aggressive, approachability) "
            "VALUES (?,?,?,?,?,?)", (tid, *vals))
    conn.commit()
    conn.close()


class TestBlocks:
    def test_blocks_used_on_a_features_only_db(self, two_group_db):
        db_path, _ = two_group_db
        ids, Z, used = embed_library(db_path)
        assert len(ids) == 6 and Z.shape[0] == 6
        # no Essentia data -> only the blocks our own features can fill
        assert set(used) == {"timbre", "lowend", "voice", "rhythm"}

    def test_missing_essentia_tables_are_tolerated(self, two_group_db):
        db_path, ids = two_group_db
        conn = sqlite3.connect(db_path)
        for table in ("essentia_mood", "essentia_voice", "essentia_rhythm"):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
        conn.close()
        labels = cluster_library(db_path=db_path, n_clusters=2)
        assert len(set(labels.values())) == 2

    def test_essentia_mood_block_appears_and_separates(self, tmp_path):
        db_path, ids = _db_with_groups(tmp_path)
        _add_essentia_mood(db_path, {
            **{t: (0.8, 0.05, 0.1, 0.1, 0.5) for t in ids["A"]},
            **{t: (0.05, 0.05, 0.1, 0.8, 0.1) for t in ids["B"]},
        })
        _, _, used = embed_library(db_path)
        assert "mood" in used
        labels = cluster_library(db_path=db_path, n_clusters=2, blocks=["mood"])
        assert len({labels[t] for t in ids["A"]}) == 1
        assert {labels[t] for t in ids["A"]} != {labels[t] for t in ids["B"]}

    def test_block_weight_scales_that_block_only(self, tmp_path):
        db_path, ids = _db_with_groups(tmp_path)
        _add_essentia_mood(db_path, {
            **{t: (0.8, 0.05, 0.1, 0.1, 0.5) for t in ids["A"]},
            **{t: (0.05, 0.05, 0.1, 0.8, 0.1) for t in ids["B"]},
        })
        _, Z1, used = embed_library(db_path)
        _, Z3, _ = embed_library(db_path, weights={"mood": 3.0})
        names = list(used)
        start = sum(used[n] for n in names[: names.index("mood")])
        mood = slice(start, start + used["mood"])
        np.testing.assert_allclose(Z3[:, mood], 3.0 * Z1[:, mood], rtol=1e-9)
        rest = np.ones(Z1.shape[1], dtype=bool)
        rest[mood] = False
        np.testing.assert_allclose(Z3[:, rest], Z1[:, rest], rtol=1e-9)

    def test_blocks_have_comparable_total_variance(self, two_group_db):
        # a many-column block must not outvote a one-column block
        db_path, _ = two_group_db
        _, Z, used = embed_library(db_path)
        start = 0
        for _name, dims in used.items():
            total = Z[:, start:start + dims].var(axis=0).sum()
            assert total == pytest.approx(1.0, rel=1e-6)
            start += dims

    def test_unknown_block_raises(self, two_group_db):
        db_path, _ = two_group_db
        with pytest.raises(ValueError, match="Unknown block"):
            cluster_library(db_path=db_path, blocks=["nope"])

    def test_unknown_algorithm_raises(self, two_group_db):
        db_path, _ = two_group_db
        with pytest.raises(ValueError, match="Unknown algorithm"):
            cluster_library(db_path=db_path, algorithm="nope")

    def test_rhythm_block_prefers_essentia_over_our_bpm(self, two_group_db):
        db_path, ids = two_group_db
        conn = sqlite3.connect(db_path)
        for tid in ids["A"] + ids["B"]:
            # our features.bpm is 128/134; Essentia says half-time 63 -> folds to 126
            conn.execute(
                "INSERT INTO essentia_rhythm (track_id, bpm, beat_confidence, n_beats, onset_rate) "
                "VALUES (?, 63.0, 2.5, 500, 5.0)", (tid,))
        conn.commit()
        blocks = _load_blocks(conn, ids["A"] + ids["B"])
        conn.close()
        names, matrix = blocks["rhythm"]
        assert names == ["bpm_log2", "onset_rate", "beat_confidence"]
        np.testing.assert_allclose(matrix[:, 0], np.log2(126.0))

    def test_fold_bpm_log2_folds_octaves(self):
        out = _fold_bpm_log2(np.array([63.0, 126.0, 252.0, 83.35, np.nan, -1.0, 0.0]))
        assert out[0] == pytest.approx(out[1]) == pytest.approx(out[2])
        folded = np.exp2(out[:4])
        assert ((folded >= BPM_LOW) & (folded < BPM_HIGH)).all()
        assert np.isnan(out[4:]).all()


class TestAlgorithms:
    def test_default_is_kmeans_and_returns_one_based_labels(self, tmp_path):
        db_path, _ = _db_with_groups(tmp_path, per_group=15)
        labels = cluster_library(db_path=db_path)
        assert len(labels) == 30
        assert min(labels.values()) >= 1

    def test_kmeans_is_deterministic(self, tmp_path):
        db_path, _ = _db_with_groups(tmp_path, per_group=15)
        assert cluster_library(db_path=db_path, n_clusters=2) == cluster_library(
            db_path=db_path, n_clusters=2)

    def test_hdbscan_finds_the_two_groups(self, tmp_path):
        db_path, ids = _db_with_groups(tmp_path, per_group=15)
        labels = cluster_library(db_path=db_path, algorithm="hdbscan", min_cluster_size=5)
        a = {labels[t] for t in ids["A"]}
        b = {labels[t] for t in ids["B"]}
        assert len(a) == 1 and len(b) == 1 and a != b
        assert 0 not in a | b  # neither group is noise

    def test_hdbscan_rejects_a_fixed_cluster_count(self, tmp_path):
        db_path, _ = _db_with_groups(tmp_path, per_group=15)
        with pytest.raises(ValueError):
            cluster_library(db_path=db_path, algorithm="hdbscan", n_clusters=2)

    def test_hdbscan_on_a_tiny_library_falls_back(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path, algorithm="hdbscan")
        assert len(labels) == 6

    def test_distance_threshold_selects_agglomerative(self, tmp_path):
        db_path, ids = _db_with_groups(tmp_path, per_group=6)
        labels = cluster_library(db_path=db_path, distance_threshold=0.5)
        assert len(labels) == 12

    def test_kmeans_rejects_distance_threshold(self, two_group_db):
        db_path, _ = two_group_db
        with pytest.raises(ValueError):
            cluster_library(db_path=db_path, algorithm="kmeans", distance_threshold=0.3)


class TestStabilityAndDescribe:
    def test_well_separated_groups_are_stable(self, tmp_path):
        db_path, _ = _db_with_groups(tmp_path, per_group=15)
        stab = cluster_stability(db_path=db_path, n_rounds=5, n_clusters=2)
        assert stab["n_rounds"] == 5
        assert stab["mean_ari"] > 0.9

    def test_stability_on_tiny_library_is_nan(self, tmp_path):
        db_path = tmp_path / "one.db"
        conn = init_db(str(db_path))
        _insert(conn, "solo", _GROUP_A, np.random.default_rng(1))
        conn.commit()
        conn.close()
        assert np.isnan(cluster_stability(db_path=str(db_path))["mean_ari"])

    def test_stability_rejects_unknown_kwargs(self, two_group_db):
        db_path, _ = two_group_db
        with pytest.raises(TypeError):
            cluster_stability(db_path=db_path, bogus=1)

    def test_describe_includes_essentia_means_when_present(self, tmp_path):
        db_path, ids = _db_with_groups(tmp_path)
        _add_essentia_mood(db_path, {
            **{t: (0.8, 0.05, 0.1, 0.1, 0.5) for t in ids["A"]},
            **{t: (0.05, 0.05, 0.1, 0.8, 0.1) for t in ids["B"]},
        })
        labels = cluster_library(db_path=db_path, n_clusters=2)
        by_label = {s["cluster"]: s for s in describe_clusters(labels, db_path=db_path)}
        assert by_label[labels[ids["A"][0]]]["happy_mean"] == pytest.approx(0.8)
        assert by_label[labels[ids["B"][0]]]["aggressive_mean"] == pytest.approx(0.8)

    def test_describe_essentia_fields_are_none_without_data(self, two_group_db):
        db_path, _ = two_group_db
        labels = cluster_library(db_path=db_path, n_clusters=2)
        for s in describe_clusters(labels, db_path=db_path):
            assert s["happy_mean"] is None and s["essentia_bpm_mean"] is None
