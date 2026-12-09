-- Weather Report database: songs, their scores, and human labels.
-- Create it with:  sqlite3 Database/weather_report.db < Database/schema.sql

-- One row per song: file info + librosa features
CREATE TABLE IF NOT EXISTS songs (
    song_id       INTEGER PRIMARY KEY,
    file_path     TEXT NOT NULL UNIQUE,
    title         TEXT,
    artist        TEXT,
    duration_sec  REAL,
   
    tempo_bpm     REAL,
    loudness_db   REAL,
    onset_rate    REAL,
    brightness_hz REAL,
    low_mid_ratio REAL,
    noisiness     REAL,
    mode          INTEGER,
    mode_strength REAL,
    tapped_bpm    REAL      -- hand-tapped tempo, for the tempo check
);

-- Warmth/happiness/energy scores, one row per song per scoring system
-- system: 'librosa' (your rules) or 'clap' (Brooklynn's zero-shot scores)
CREATE TABLE IF NOT EXISTS scores (
    song_id   INTEGER REFERENCES songs(song_id),
    system    TEXT,
    warmth    REAL,
    happiness REAL,
    energy    REAL,
    PRIMARY KEY (song_id, system)
);

-- Human labels: Low/Mid/High stored as 0 / 0.5 / 1
CREATE TABLE IF NOT EXISTS ratings (
    song_id   INTEGER REFERENCES songs(song_id),
    rater     TEXT,     -- e.g. 'Jaiya'
    warmth    REAL,
    happiness REAL,
    energy    REAL,
    PRIMARY KEY (song_id, rater)
);