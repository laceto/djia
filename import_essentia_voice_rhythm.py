"""
Load the CSV written by score_essentia_voice_rhythm.py into `essentia_voice` and `essentia_rhythm`.

Usage (from repo root):
    python import_essentia_voice_rhythm.py OUT.csv [--db db/djia.db]

Idempotent: rows are upserted by track_id. Rows whose track_id is not in `tracks` are skipped.
Beat/onset time lists (JSON in the CSV) are stored as little-endian float32 BLOBs to keep the DB small.
Decode with numpy.frombuffer(blob, dtype="<f4").
"""
import argparse
import csv
import json

import numpy as np

from src.database.schema import init_db

csv.field_size_limit(2**31 - 1)  # onsets_json cells run to tens of thousands of characters (C long is 32-bit on Windows)


def _blob(json_list: str) -> bytes:
    return np.asarray(json.loads(json_list), dtype="<f4").tobytes()


def import_csv(csv_path: str, db_path: str = "db/djia.db") -> dict:
    conn = init_db(db_path)  # creates the tables if the DB predates them
    try:
        known = {r[0] for r in conn.execute("SELECT id FROM tracks")}
        stats = {"imported": 0, "skipped_unknown_track": 0}
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                tid = int(row["id"])
                if tid not in known:
                    stats["skipped_unknown_track"] += 1
                    continue
                conn.execute(
                    "INSERT INTO essentia_voice (track_id, voice_prob, female_prob) VALUES (?,?,?) "
                    "ON CONFLICT(track_id) DO UPDATE SET voice_prob=excluded.voice_prob, "
                    "female_prob=excluded.female_prob",
                    (tid, float(row["voice_prob"]), float(row["female_prob"])),
                )
                conn.execute(
                    "INSERT INTO essentia_rhythm (track_id, bpm, beat_confidence, n_beats, onset_rate, beats, onsets) "
                    "VALUES (?,?,?,?,?,?,?) ON CONFLICT(track_id) DO UPDATE SET bpm=excluded.bpm, "
                    "beat_confidence=excluded.beat_confidence, n_beats=excluded.n_beats, "
                    "onset_rate=excluded.onset_rate, beats=excluded.beats, onsets=excluded.onsets",
                    (tid, float(row["bpm"]), float(row["beat_confidence"]), int(row["n_beats"]),
                     float(row["onset_rate"]), _blob(row["beats_json"]), _blob(row["onsets_json"])),
                )
                stats["imported"] += 1
        conn.commit()
        return stats
    finally:
        conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--db", default="db/djia.db")
    args = ap.parse_args()
    print(import_csv(args.csv, args.db))
