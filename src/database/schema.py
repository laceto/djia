"""SQLite database schema for DJIA."""

import sqlite3
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# SQL table definitions
SCHEMA = """
-- Tracks table: core track information
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE NOT NULL,
    file_name TEXT NOT NULL,
    format TEXT NOT NULL,
    artist TEXT,
    title TEXT,
    album TEXT,
    duration REAL NOT NULL,
    analysis_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Features table: audio analysis features
CREATE TABLE IF NOT EXISTS features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER UNIQUE NOT NULL,
    bpm REAL,
    spectral_centroid_mean REAL,
    spectral_centroid_std REAL,
    spectral_rolloff_mean REAL,
    spectral_flux_mean REAL,
    harmonic_ratio REAL,
    percussive_ratio REAL,
    mfcc_mean REAL,
    mfcc_std REAL,
    mfcc_delta_mean REAL,
    chroma_variance REAL,
    chroma_entropy REAL,
    rms_mean REAL,
    rms_std REAL,
    rms_peak REAL,
    key TEXT,
    camelot_key TEXT,
    key_confidence REAL,
    swing_score REAL,
    spectral_flatness REAL,
    crest_factor REAL,
    onset_strength_mean REAL,
    onset_strength_std REAL,
    beat_strength REAL,
    zero_crossing_rate REAL,
    roughness REAL,
    sub_ratio REAL,
    bass_ratio REAL,
    kick_rate REAL,
    perc_rate REAL,
    hat_rate REAL,
    vocal_presence REAL,
    sub_presence REAL,
    sub_f0_hz REAL,
    sub_note TEXT,
    sub_f0_jitter_cents REAL,
    sub_flatness REAL,
    sub_peak_share REAL,
    sub_peak_crest_db REAL,
    rumble_score REAL,
    pump_depth REAL,
    pump_phase REAL,
    sub_peak_phase REAL,
    sub_gap_ratio REAL,
    sub_character TEXT,
    bassline_rolling REAL,
    bassline_deep_sub REAL,
    bassline_offbeat REAL,
    bassline_staccato REAL,
    bassline_drone REAL,
    mfcc_vector TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Mood table: track mood classification with confidence scores
CREATE TABLE IF NOT EXISTS mood (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER UNIQUE NOT NULL,
    dark REAL DEFAULT 0.0,
    hypnotic REAL DEFAULT 0.0,
    euphoric REAL DEFAULT 0.0,
    aggressive REAL DEFAULT 0.0,
    industrial REAL DEFAULT 0.0,
    minimal REAL DEFAULT 0.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Essentia mood table: pretrained Essentia Discogs-EffNet heads, scored by
-- score_essentia_moods.py (WSL) and loaded by import_essentia_moods.py.
-- Model outputs averaged over the track: the five classifier heads are 0..1, the two
-- regression heads (engagement, approachability) are NOT clipped and can fall slightly
-- outside it (seen: -0.07..1.06). Danceability/engagement sit near 1.0 on techno/house.
-- Separate from `mood` (rule-based).
CREATE TABLE IF NOT EXISTS essentia_mood (
    track_id INTEGER PRIMARY KEY,
    danceability REAL,
    happy REAL,
    sad REAL,
    relaxed REAL,
    aggressive REAL,
    engagement REAL,
    approachability REAL,
    model TEXT NOT NULL DEFAULT 'discogs-effnet-bs64-1',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Essentia voice table: Discogs-EffNet voice/instrumental and gender heads, scored by
-- score_essentia_voice_rhythm.py (WSL) and loaded by import_essentia_voice_rhythm.py.
-- voice_prob is P(voice), so instrumental = 1 - voice_prob. female_prob is P(female) and is only
-- meaningful when voice_prob is high.
CREATE TABLE IF NOT EXISTS essentia_voice (
    track_id INTEGER PRIMARY KEY,
    voice_prob REAL,
    female_prob REAL,
    model TEXT NOT NULL DEFAULT 'discogs-effnet-bs64-1',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Essentia rhythm table: RhythmExtractor2013 (multifeature) beats and OnsetRate onsets at 44.1 kHz.
-- beats and onsets are little-endian float32 BLOBs of times in seconds, decode with
-- numpy.frombuffer(blob, dtype='<f4'). beat_confidence above about 1.5 is a reliable beat track.
CREATE TABLE IF NOT EXISTS essentia_rhythm (
    track_id INTEGER PRIMARY KEY,
    bpm REAL,
    beat_confidence REAL,
    n_beats INTEGER,
    onset_rate REAL,
    beats BLOB,
    onsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Track tags table: manual DJ tags entered in the tagging app (src/tagging/). Hand-made data that
-- no script can regenerate. texture, bass and role hold several values joined with '|'.
CREATE TABLE IF NOT EXISTS track_tags (
    track_id INTEGER PRIMARY KEY,
    genre TEXT,
    texture TEXT,
    energy TEXT,
    role TEXT,
    context TEXT,
    bass TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Essentia override table: values the user corrected in the tagging app (src/tagging/). The
-- essentia_* tables keep the model output, so re-importing scores never wipes a correction.
CREATE TABLE IF NOT EXISTS essentia_override (
    track_id INTEGER NOT NULL,
    field TEXT NOT NULL,
    value REAL NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (track_id, field),
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Track comments table: free text written in the tagging app (src/tagging/).
CREATE TABLE IF NOT EXISTS track_comments (
    track_id INTEGER PRIMARY KEY,
    comment TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Name override table: artist or title corrected in the tagging app (src/tagging/). The tracks
-- table and the audio file keep the original names.
CREATE TABLE IF NOT EXISTS name_override (
    track_id INTEGER NOT NULL,
    field TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (track_id, field),
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Segments table: track structure segments
-- method: how the segments were derived — 'spectral' (novelty detection)
-- or 'phrase<N>' (fixed N-bar phrase grid, e.g. 'phrase16')
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL,
    segment_type TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    confidence REAL DEFAULT 1.0,
    method TEXT NOT NULL DEFAULT 'spectral',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (track_id) REFERENCES tracks (id) ON DELETE CASCADE
);

-- Indices for performance
CREATE INDEX IF NOT EXISTS idx_tracks_file_path ON tracks (file_path);
CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks (artist);
CREATE INDEX IF NOT EXISTS idx_tracks_title ON tracks (title);
CREATE INDEX IF NOT EXISTS idx_features_track_id ON features (track_id);
CREATE INDEX IF NOT EXISTS idx_mood_track_id ON mood (track_id);
CREATE INDEX IF NOT EXISTS idx_segments_track_id ON segments (track_id);
CREATE INDEX IF NOT EXISTS idx_segments_type ON segments (segment_type);
"""


def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: dict) -> None:
    """Add any columns not already present on `table` (simple forward migration)."""
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, coltype in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {coltype}")
            logger.info(f"Migrated {table}: added column {name}")


def init_db(db_path: str = "db/djia.db") -> sqlite3.Connection:
    """
    Initialize database with schema.

    Args:
        db_path: Path to SQLite database file

    Returns:
        Database connection
    """
    try:
        db_file = Path(db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys = ON")  # Enable foreign keys

        # Create all tables
        for statement in SCHEMA.split(';'):
            statement = statement.strip()
            if statement:
                conn.execute(statement)

        # Lightweight migrations: add columns that older DBs are missing.
        # SQLite has no ADD COLUMN IF NOT EXISTS, so check pragma first.
        _add_missing_columns(conn, "track_tags", {"bass": "TEXT"})
        _add_missing_columns(conn, "features", {
            "key": "TEXT",
            "camelot_key": "TEXT",
            "key_confidence": "REAL",
            "swing_score": "REAL",
            "spectral_flatness": "REAL",
            "crest_factor": "REAL",
            "onset_strength_mean": "REAL",
            "onset_strength_std": "REAL",
            "beat_strength": "REAL",
            "zero_crossing_rate": "REAL",
            "roughness": "REAL",
            "sub_ratio": "REAL",
            "bass_ratio": "REAL",
            "kick_rate": "REAL",
            "perc_rate": "REAL",
            "hat_rate": "REAL",
            "vocal_presence": "REAL",
            "sub_presence": "REAL",
            "sub_f0_hz": "REAL",
            "sub_note": "TEXT",
            "sub_f0_jitter_cents": "REAL",
            "sub_flatness": "REAL",
            "sub_peak_share": "REAL",
            "sub_peak_crest_db": "REAL",
            "rumble_score": "REAL",
            "pump_depth": "REAL",
            "pump_phase": "REAL",
            "sub_peak_phase": "REAL",
            "sub_gap_ratio": "REAL",
            "sub_character": "TEXT",
            "bassline_rolling": "REAL",
            "bassline_deep_sub": "REAL",
            "bassline_offbeat": "REAL",
            "bassline_staccato": "REAL",
            "bassline_drone": "REAL",
        })
        _add_missing_columns(conn, "segments", {
            "method": "TEXT NOT NULL DEFAULT 'spectral'",
        })

        conn.commit()
        logger.info(f"Database initialized at {db_path}")
        return conn
    except Exception as e:
        logger.error(f"Error initializing database: {e}")
        raise


def get_connection(db_path: str = "db/djia.db") -> sqlite3.Connection:
    """
    Get or create database connection.

    Args:
        db_path: Path to SQLite database file

    Returns:
        Database connection
    """
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row  # Return rows as dictionaries
    return conn
