"""Tests for the similarity matrix and anchored playlist search."""

import sqlite3

import numpy as np
import pytest

from src.database.schema import init_db
from src.matching.anchored_playlist import (
    _bpm_penalty_matrix,
    build_anchored_playlist,
    build_similarity_matrix,
)
from src.matching.similarity import bpm_penalty

# Three archetypes over the SIMILARITY_FEATURES + bassline + Essentia columns.
_ARCH = {
    "A": dict(sc=4000.0, rolloff=9000.0, flux=0.08, harm=0.7, mfcc=60.0, rms=0.12, sub=0.10, bass=0.25,
              kick=2.0, vocal=0.35, bl=0.2, happy=0.6, aggr=0.1, voice=0.5, key="8A", bpm=126.0),
    "B": dict(sc=1500.0, rolloff=4000.0, flux=0.03, harm=0.85, mfcc=30.0, rms=0.20, sub=0.45, bass=0.42,
              kick=3.2, vocal=0.02, bl=0.8, happy=0.05, aggr=0.5, voice=0.02, key="9A", bpm=126.0),
    "C": dict(sc=2500.0, rolloff=6500.0, flux=0.05, harm=0.6, mfcc=45.0, rms=0.16, sub=0.25, bass=0.33,
              kick=2.6, vocal=0.15, bl=0.5, happy=0.3, aggr=0.3, voice=0.2, key="1A", bpm=130.0),
}


def _insert(conn, name, arch, rng, with_essentia=True, jitter=0.03):
    a = _ARCH[arch]

    def j(x):
        return x * (1.0 + rng.standard_normal() * jitter)

    conn.execute("INSERT INTO tracks (file_path, file_name, format, duration, artist, title) "
                 "VALUES (?, ?, 'wav', 300.0, ?, ?)", (f"{name}.wav", f"{name}.wav", arch, name))
    tid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.execute(
        """INSERT INTO features (track_id, bpm, camelot_key, spectral_centroid_mean, spectral_centroid_std,
        spectral_rolloff_mean, spectral_flux_mean, harmonic_ratio, percussive_ratio, mfcc_mean, mfcc_std,
        mfcc_delta_mean, chroma_variance, chroma_entropy, rms_mean, rms_std, rms_peak, sub_ratio, bass_ratio,
        kick_rate, perc_rate, hat_rate, vocal_presence, sub_presence, sub_f0_hz, sub_flatness, rumble_score,
        pump_depth, sub_gap_ratio, bassline_rolling, bassline_deep_sub, bassline_offbeat, bassline_staccato,
        bassline_drone) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (tid, 100.0, a["key"], j(a["sc"]), j(a["sc"] / 20), j(a["rolloff"]), j(a["flux"]), j(a["harm"]),
         j(1 - a["harm"]), j(a["mfcc"]), j(a["mfcc"] / 10), j(1.0), j(0.5), j(2.3), j(a["rms"]), j(a["rms"] / 4),
         j(a["rms"] * 3), j(a["sub"]), j(a["bass"]), j(a["kick"]), j(3.0), j(4.0), j(a["vocal"]),
         j(a["sub"] * 2), j(50.0), j(0.1), j(a["bl"]), j(0.8), j(0.6), j(a["bl"]), j(a["bl"]),
         j(0.3), j(0.4), j(0.05)),
    )
    if with_essentia:
        conn.execute("INSERT INTO essentia_mood (track_id, danceability, happy, sad, relaxed, aggressive, "
                     "engagement, approachability) VALUES (?,?,?,?,?,?,?,?)",
                     (tid, 0.99, j(a["happy"]), 0.03, 0.2, j(a["aggr"]), 0.99, 0.1))
        conn.execute("INSERT INTO essentia_voice (track_id, voice_prob, female_prob) VALUES (?,?,?)",
                     (tid, j(a["voice"]), 0.9))
        conn.execute("INSERT INTO essentia_rhythm (track_id, bpm, beat_confidence, n_beats, onset_rate) "
                     "VALUES (?,?,?,?,?)", (tid, a["bpm"], 3.0, 800, j(5.0)))
    return tid


def _make_db(tmp_path, per_group=8, with_essentia=True, name="lib.db"):
    path = tmp_path / name
    conn = init_db(str(path))
    rng = np.random.default_rng(1)
    ids = {g: [_insert(conn, f"{g}{i}", g, rng, with_essentia) for i in range(per_group)] for g in _ARCH}
    conn.commit()
    conn.close()
    return str(path), ids


@pytest.fixture
def lib(tmp_path):
    return _make_db(tmp_path)


class TestSimilarityMatrix:
    def test_track_length_measure_is_ignored(self, lib):
        db, _ = lib
        _, before, _ = build_similarity_matrix(db, use_cache=False)
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE features SET chroma_entropy = track_id")
        assert np.array_equal(before, build_similarity_matrix(db, use_cache=False)[1])

    def test_cache_is_rebuilt_when_the_columns_change(self, lib, monkeypatch):
        db, _ = lib
        build_similarity_matrix(db)
        assert build_similarity_matrix(db)[2]["cached"]
        monkeypatch.setattr("src.matching.anchored_playlist.BASS_COLUMNS", ["sub_presence", "rumble_score"])
        assert not build_similarity_matrix(db)[2]["cached"]

    def test_shape_symmetry_range(self, lib):
        db, ids = lib
        order, S, info = build_similarity_matrix(db, use_cache=False)
        n = sum(len(v) for v in ids.values())
        assert S.shape == (n, n) and len(order) == n
        assert np.allclose(S, S.T, atol=1e-9)
        assert np.allclose(np.diag(S), 1.0)
        assert S.min() >= 0.0 and S.max() <= 1.0 + 1e-9
        assert info["blocks"] == ["base", "bass", "essentia"]

    def test_same_archetype_more_similar_than_different(self, lib):
        db, ids = lib
        order, S, _ = build_similarity_matrix(db, use_cache=False)
        pos = {t: k for k, t in enumerate(order)}
        a0, a1, b0 = ids["A"][0], ids["A"][1], ids["B"][0]
        assert S[pos[a0], pos[a1]] > S[pos[a0], pos[b0]]

    def test_works_without_essentia_data(self, tmp_path):
        db, _ = _make_db(tmp_path, with_essentia=False, name="noess.db")
        _, S, info = build_similarity_matrix(db, use_cache=False)
        assert "essentia" not in info["blocks"]
        assert np.isfinite(S).all()

    def test_essentia_bpm_overrides_stored_bpm(self, lib):
        db, _ = lib
        _, _, info = build_similarity_matrix(db, use_cache=False)
        assert set(np.round(info["bpm"])) <= {126.0, 130.0}  # stored 100.0 ignored

    def test_unknown_weight_rejected(self, lib):
        with pytest.raises(ValueError, match="Unknown block"):
            build_similarity_matrix(lib[0], weights={"nope": 1.0}, use_cache=False)

    def test_zero_weights_rejected(self, lib):
        with pytest.raises(ValueError, match="No similarity block"):
            build_similarity_matrix(lib[0], weights={"base": 0, "bass": 0, "essentia": 0}, use_cache=False)

    def test_vectorized_bpm_penalty_matches_scalar(self):
        vals = np.array([100.0, 100.3, 101.0, 103.0, 108.0, 118.0, 140.0, np.nan, 0.0])
        M = _bpm_penalty_matrix(vals)
        for i, a in enumerate(vals):
            for j, b in enumerate(vals):
                sa = None if (np.isnan(a) or a == 0) else a
                sb = None if (np.isnan(b) or b == 0) else b
                assert M[i, j] == pytest.approx(bpm_penalty(sa, sb)), (a, b)

    def test_cache_hit_and_invalidation(self, lib):
        db, _ = lib
        _, S1, i1 = build_similarity_matrix(db)
        assert i1["cached"] is False
        _, S2, i2 = build_similarity_matrix(db)
        assert i2["cached"] is True and np.allclose(S1, S2, atol=1e-4)
        import sqlite3
        conn = sqlite3.connect(db)
        _insert(conn, "extra", "A", np.random.default_rng(9))
        conn.commit()
        conn.close()
        order, S3, i3 = build_similarity_matrix(db)
        assert i3["cached"] is False and S3.shape[0] == S1.shape[0] + 1


class TestAnchoredPlaylist:
    def test_anchors_in_place_in_order_unique(self, lib):
        db, ids = lib
        anchors = [ids["A"][0], ids["B"][0], ids["C"][0]]
        r = build_anchored_playlist(db, anchors, 12, use_cache=False)
        assert len(r["ids"]) == 12 == len(set(r["ids"]))
        assert [r["ids"][p] for p in r["anchor_positions"]] == anchors
        assert r["anchor_positions"] == sorted(r["anchor_positions"])
        assert len(r["links"]) == 11 and r["total"] == pytest.approx(sum(r["links"]))

    def test_beats_naive_baseline(self, lib):
        db, ids = lib
        anchors = [ids["A"][0], ids["B"][0]]
        r = build_anchored_playlist(db, anchors, 8, use_cache=False)
        order, S, _ = build_similarity_matrix(db, use_cache=False)
        pos = {t: k for k, t in enumerate(order)}
        naive = anchors[:1] + [t for t in order if t not in anchors][:6] + anchors[1:]
        naive_total = sum(S[pos[naive[k]], pos[naive[k + 1]]] for k in range(7))
        assert r["total"] >= naive_total

    def test_single_anchor_starts_with_it(self, lib):
        db, ids = lib
        r = build_anchored_playlist(db, [ids["B"][2]], 6, use_cache=False)
        assert r["ids"][0] == ids["B"][2] and len(r["ids"]) == 6

    def test_free_order_not_worse(self, lib):
        db, ids = lib
        anchors = [ids["A"][0], ids["C"][0], ids["B"][0]]
        fixed = build_anchored_playlist(db, anchors, 10, use_cache=False)
        free = build_anchored_playlist(db, anchors, 10, keep_anchor_order=False, use_cache=False)
        assert set(anchors) <= set(free["ids"])
        assert free["total"] >= fixed["total"] - 1e-6

    def test_exclude_respected(self, lib):
        db, ids = lib
        banned = ids["A"][1:5]
        r = build_anchored_playlist(db, [ids["A"][0]], 6, exclude=banned, use_cache=False)
        assert not set(banned) & set(r["ids"])

    def test_min_link_reports_weak_links(self, lib):
        db, ids = lib
        r = build_anchored_playlist(db, [ids["A"][0], ids["B"][0]], 4, min_link=0.99, use_cache=False)
        assert r["weak_links"]  # unreachable threshold -> flagged, not an error
        assert all(r["links"][k] < 0.99 for k in r["weak_links"])

    def test_max_bpm_step_avoids_jumps_when_possible(self, lib):
        db, ids = lib
        r = build_anchored_playlist(db, [ids["A"][0]], 6, max_bpm_step=1.0, use_cache=False)
        bpms = r["bpm"]
        assert all(abs(bpms[k] - bpms[k + 1]) <= 1.0 for k in range(len(bpms) - 1))
        assert r["weak_links"] == []

    def test_duplicates_never_both_used(self, tmp_path):
        db, ids = _make_db(tmp_path, per_group=6, name="dup.db")
        import sqlite3
        conn = sqlite3.connect(db)
        src = ids["A"][1]
        conn.execute("INSERT INTO tracks (file_path, file_name, format, duration, artist, title) "
                     "VALUES ('copy.wav', 'copy.wav', 'wav', 300.0, 'A', 'copy')")
        new = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        for table in ("features", "essentia_mood", "essentia_voice", "essentia_rhythm"):
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({table})") if c[1] not in ("id", "track_id")]
            conn.execute(f"INSERT INTO {table} (track_id, {', '.join(cols)}) "
                         f"SELECT ?, {', '.join(cols)} FROM {table} WHERE track_id=?", (new, src))
        conn.commit()
        conn.close()
        r = build_anchored_playlist(db, [ids["A"][0]], 12, use_cache=False)
        assert not {src, new} <= set(r["ids"])
        off = build_anchored_playlist(db, [ids["A"][0]], 12, use_cache=False, duplicate_threshold=None)
        assert len(off["ids"]) == 12

    def test_anchor_duplicates_rejected(self, tmp_path):
        db, ids = _make_db(tmp_path, per_group=3, name="dup2.db")
        import sqlite3
        conn = sqlite3.connect(db)
        src = ids["A"][0]
        conn.execute("INSERT INTO tracks (file_path, file_name, format, duration, title) "
                     "VALUES ('c.wav','c.wav','wav',300.0,'c')")
        new = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        for table in ("features", "essentia_mood", "essentia_voice", "essentia_rhythm"):
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({table})") if c[1] not in ("id", "track_id")]
            conn.execute(f"INSERT INTO {table} (track_id, {', '.join(cols)}) "
                         f"SELECT ?, {', '.join(cols)} FROM {table} WHERE track_id=?", (new, src))
        conn.commit()
        conn.close()
        with pytest.raises(ValueError, match="duplicates"):
            build_anchored_playlist(db, [src, new], 5, use_cache=False)

    def test_deterministic(self, lib):
        db, ids = lib
        a = build_anchored_playlist(db, [ids["A"][0], ids["C"][0]], 9, use_cache=False)
        b = build_anchored_playlist(db, [ids["A"][0], ids["C"][0]], 9, use_cache=False)
        assert a["ids"] == b["ids"]

    @pytest.mark.parametrize("anchors,n,msg", [
        ([], 5, "At least one"),
        ([1, 1], 5, "Duplicate"),
        ([1, 2, 3], 2, "at least the number"),
        ([99999], 5, "not in library"),
    ])
    def test_input_validation(self, lib, anchors, n, msg):
        with pytest.raises(ValueError, match=msg):
            build_anchored_playlist(lib[0], anchors, n, use_cache=False)
