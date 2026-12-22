"""
Load the CSV written by score_essentia_moods.py into the `essentia_mood` table.

Usage (from repo root):
    python import_essentia_moods.py OUT.csv [--db db/djia.db]

Idempotent: rows are upserted by track_id. Rows whose track_id is not in `tracks` are skipped.
"""
import argparse
import csv
import sqlite3
import sys

from src.database.schema import init_db

COLUMNS = ["danceability", "happy", "sad", "relaxed", "aggressive", "engagement", "approachability"]


def import_csv(csv_path: str, db_path: str = "db/djia.db") -> dict:
    conn = init_db(db_path)  # creates essentia_mood if the DB predates it
    try:
        known = {r[0] for r in conn.execute("SELECT id FROM tracks")}
        stats = {"imported": 0, "skipped_unknown_track": 0}
        sql = (
            f"INSERT INTO essentia_mood (track_id, {', '.join(COLUMNS)}) "
            f"VALUES (?, {', '.join('?' * len(COLUMNS))}) "
            "ON CONFLICT(track_id) DO UPDATE SET "
            + ", ".join(f"{c}=excluded.{c}" for c in COLUMNS)
        )
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                tid = int(row["id"])
                if tid not in known:
                    stats["skipped_unknown_track"] += 1
                    continue
                conn.execute(sql, [tid] + [float(row[c]) for c in COLUMNS])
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
