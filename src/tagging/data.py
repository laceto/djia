"""Read the library (tracks + Essentia + Beatport) and read/write the manual tags."""

import logging
import os
from pathlib import Path

import pandas as pd

from src.database.schema import get_connection
from src.tagging.vocab import ADJUSTABLE, FIELDS, NAME_FIELDS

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
                   r.bpm AS essentia_bpm, r.beat_confidence, r.onset_rate,
                   f.bassline_rolling, f.bassline_deep_sub, f.bassline_offbeat,
                   f.bassline_staccato, f.bassline_drone
            FROM tracks t
            LEFT JOIN essentia_mood m ON m.track_id = t.id
            LEFT JOIN essentia_voice v ON v.track_id = t.id
            LEFT JOIN essentia_rhythm r ON r.track_id = t.id
            LEFT JOIN features f ON f.track_id = t.id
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


def load_overrides(db_path: str) -> dict:
    """{track_id: {essentia value name: the user's value}}."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT track_id, field, value FROM essentia_override").fetchall()
    finally:
        conn.close()
    overrides: dict = {}
    for row in rows:
        overrides.setdefault(row["track_id"], {})[row["field"]] = row["value"]
    return overrides


def save_override(db_path: str, track_id: int, field: str, value: float | None) -> None:
    """Store a corrected Essentia value. None goes back to the model's value."""
    if field not in ADJUSTABLE:
        raise ValueError(f"Essentia value {field!r} cannot be adjusted")
    low, high = ADJUSTABLE[field]
    if value is not None and not low <= value <= high:
        raise ValueError(f"{field} must be between {low} and {high}, got {value}")
    conn = get_connection(db_path)
    try:
        with conn:
            if value is None:
                conn.execute(
                    "DELETE FROM essentia_override WHERE track_id = ? AND field = ?",
                    (track_id, field),
                )
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO essentia_override (track_id, field, value) "
                    "VALUES (?, ?, ?)",
                    (track_id, field, value),
                )
    finally:
        conn.close()


def load_comments(db_path: str) -> dict:
    """{track_id: comment}."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT track_id, comment FROM track_comments").fetchall()
    finally:
        conn.close()
    return {row["track_id"]: row["comment"] for row in rows}


def save_comment(db_path: str, track_id: int, comment: str) -> None:
    """Replace a track's comment. A blank comment is removed."""
    text = comment.strip()
    conn = get_connection(db_path)
    try:
        with conn:
            if text:
                conn.execute(
                    "INSERT OR REPLACE INTO track_comments (track_id, comment) VALUES (?, ?)",
                    (track_id, text),
                )
            else:
                conn.execute("DELETE FROM track_comments WHERE track_id = ?", (track_id,))
    finally:
        conn.close()


def load_names(db_path: str) -> dict:
    """{track_id: {"artist" or "title": the user's correction}}."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT track_id, field, value FROM name_override").fetchall()
    finally:
        conn.close()
    names: dict = {}
    for row in rows:
        names.setdefault(row["track_id"], {})[row["field"]] = row["value"]
    return names


def save_name(db_path: str, track_id: int, field: str, value: str | None) -> None:
    """Store a corrected artist or title. None or blank goes back to the original."""
    if field not in NAME_FIELDS:
        raise ValueError(f"{field!r} is not a name field: {NAME_FIELDS}")
    text = (value or "").strip()
    conn = get_connection(db_path)
    try:
        with conn:
            if text:
                conn.execute(
                    "INSERT OR REPLACE INTO name_override (track_id, field, value) "
                    "VALUES (?, ?, ?)",
                    (track_id, field, text),
                )
            else:
                conn.execute(
                    "DELETE FROM name_override WHERE track_id = ? AND field = ?",
                    (track_id, field),
                )
    finally:
        conn.close()


def apply_names(tracks: list, names: dict) -> None:
    """Show corrected names, keeping the originals as original_artist / original_title."""
    for track in tracks:
        for field in NAME_FIELDS:
            track[f"original_{field}"] = track[field]
            track[field] = names.get(track["id"], {}).get(field, track[field])


def is_complete(tags: dict) -> bool:
    """True when every field has at least one value."""
    return all(tags.get(f.name) for f in FIELDS)


def export_frame(tracks: list, tags: dict, overrides: dict, comments: dict) -> pd.DataFrame:
    """One row per tagged, adjusted, commented or renamed track, for CSV download."""
    rows = []
    for track in tracks:
        tid = track["id"]
        renamed = any(track[f] != track.get(f"original_{f}", track[f]) for f in NAME_FIELDS)
        if tid not in tags and tid not in overrides and tid not in comments and not renamed:
            continue
        row = {k: track[k] for k in ("id", "artist", "title", "file_path")}
        for field in FIELDS:
            value = tags.get(tid, {}).get(field.name)
            row[field.name] = SEP.join(value) if field.multi and value is not None else value
        row["comment"] = comments.get(tid)
        for field in NAME_FIELDS:
            row[f"original_{field}"] = track.get(f"original_{field}", track[field])
        for name, value in overrides.get(tid, {}).items():
            row[f"adjusted_{name}"] = value
        rows.append(row)
    columns = ["id", "artist", "title", "file_path", *(f.name for f in FIELDS), "comment",
               *(f"original_{f}" for f in NAME_FIELDS),
               *(f"adjusted_{name}" for name in ADJUSTABLE)]
    return pd.DataFrame(rows, columns=columns)
