"""Read the library (tracks + Essentia + Beatport) and read/write the manual tags."""

import logging
import os
from pathlib import Path

import pandas as pd

from src.database.schema import get_connection
from src.tagging.vocab import FIELDS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SEP = "|"  # joins the values of a multi-select field


def _norm(path: str) -> str:
    """Comparable form of a path. Relative paths are relative to the repo root."""
    return os.path.normcase(os.path.normpath(ROOT / path.strip()))


def load_beatport(xlsx_path: str) -> dict:
    """
    Index the Beatport sheet by audio path.

    Returns {normalised path: (row dict, verified)}. `local_path` rows are verified matches,
    `local_path_review` rows are unconfirmed candidates and never override a verified one.
    Both columns can list several files separated by "; ".
    """
    df = pd.read_excel(xlsx_path)
    index: dict = {}
    for column, verified in (("local_path", True), ("local_path_review", False)):
        for row in df[df[column].notna()].to_dict("records"):
            for path in str(row[column]).split("; "):
                index.setdefault(_norm(path), (row, verified))
    return index


def load_library(db_path: str, beatport: dict) -> list:
    """All tracks, each with its Essentia values and Beatport row, sorted by artist and title."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("""
            SELECT t.id, t.file_path, t.file_name, t.artist, t.title, t.duration,
                   m.danceability, m.happy, m.sad, m.relaxed, m.aggressive,
                   m.engagement, m.approachability,
                   v.voice_prob, v.female_prob,
                   r.bpm AS essentia_bpm, r.beat_confidence, r.onset_rate
            FROM tracks t
            LEFT JOIN essentia_mood m ON m.track_id = t.id
            LEFT JOIN essentia_voice v ON v.track_id = t.id
            LEFT JOIN essentia_rhythm r ON r.track_id = t.id
        """).fetchall()
    finally:
        conn.close()

    tracks = []
    for row in rows:
        track = dict(row)
        bp, verified = beatport.get(_norm(track["file_path"]), (None, False))
        track["beatport"], track["beatport_verified"] = bp, verified
        # Fallback order for missing names: library tags, verified Beatport match, file name.
        trusted = bp if verified else None
        track["artist"] = track["artist"] or (trusted["artists"] if trusted else "")
        track["title"] = track["title"] or (
            trusted["title"] if trusted else Path(track["file_name"]).stem
        )
        track["path"] = str(ROOT / track["file_path"])
        tracks.append(track)
    return sorted(tracks, key=lambda t: (str(t["artist"]).lower(), str(t["title"]).lower()))


def load_tags(db_path: str) -> dict:
    """{track_id: {field: str | None, or list for multi-select fields}}."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM track_tags").fetchall()
    finally:
        conn.close()
    return {
        row["track_id"]: {
            f.name: (row[f.name].split(SEP) if row[f.name] else []) if f.multi else row[f.name]
            for f in FIELDS
        }
        for row in rows
    }


def save_tags(db_path: str, track_id: int, tags: dict) -> None:
    """Replace a track's tags. A track with every field empty is removed from the table."""
    values = []
    for field in FIELDS:
        value = tags.get(field.name)
        chosen = (value or []) if field.multi else ([value] if value else [])
        unknown = [v for v in chosen if v not in field.options]
        if unknown:
            raise ValueError(f"Unknown {field.name} tag(s): {unknown}")
        values.append(SEP.join(chosen) or None)

    conn = get_connection(db_path)
    try:
        with conn:
            if any(values):
                columns = ", ".join(f.name for f in FIELDS)
                marks = ", ".join("?" for _ in FIELDS)
                conn.execute(
                    f"INSERT OR REPLACE INTO track_tags (track_id, {columns}) "
                    f"VALUES (?, {marks})",
                    (track_id, *values),
                )
            else:
                conn.execute("DELETE FROM track_tags WHERE track_id = ?", (track_id,))
    finally:
        conn.close()


def is_complete(tags: dict) -> bool:
    """True when every field has at least one value."""
    return all(tags.get(f.name) for f in FIELDS)


def export_frame(tracks: list, tags: dict) -> pd.DataFrame:
    """One row per tagged track, for CSV download."""
    rows = []
    for track in tracks:
        if track["id"] not in tags:
            continue
        row = {k: track[k] for k in ("id", "artist", "title", "file_path")}
        for field in FIELDS:
            value = tags[track["id"]][field.name]
            row[field.name] = SEP.join(value) if field.multi else value
        rows.append(row)
    columns = ["id", "artist", "title", "file_path", *(f.name for f in FIELDS)]
    return pd.DataFrame(rows, columns=columns)
