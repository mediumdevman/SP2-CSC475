import sqlite3
import sys
from pathlib import Path

# Find the project folder, then make Librosa/ importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "Librosa"))
from extract_features import extract_features, AUDIO_EXTS

DB_PATH = ROOT / "Database" / "weather_report.db"

# Add a new song, or update it if the same file is already in the database
SAVE_SONG = """
INSERT INTO songs (file_path, title, artist, duration_sec,
                   tempo_bpm, loudness_db, onset_rate,
                   brightness_hz, low_mid_ratio, noisiness,
                   mode, mode_strength)
VALUES (:file_path, :title, :artist, :duration_sec,
        :tempo_bpm, :loudness_db, :onset_rate,
        :brightness_hz, :low_mid_ratio, :noisiness,
        :mode, :mode_strength)
ON CONFLICT (file_path) DO UPDATE SET
    title = :title, artist = :artist, duration_sec = :duration_sec,
    tempo_bpm = :tempo_bpm, loudness_db = :loudness_db, onset_rate = :onset_rate,
    brightness_hz = :brightness_hz, low_mid_ratio = :low_mid_ratio, noisiness = :noisiness,
    mode = :mode, mode_strength = :mode_strength
"""

def parse_name(path):
    """'Artist - Title.mp3' -> (title, artist). Otherwise the file name is the title."""
    if " - " in path.stem:
        artist, title = path.stem.split(" - ", 1)
        return title.strip(), artist.strip()
    return path.stem, None

def main():
    folder = Path(sys.argv[1])
    songs = sorted(f for f in folder.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    conn = sqlite3.connect(DB_PATH)

    for path in songs:
        try:
            features = extract_features(path)
        except Exception as e:                 # bad or silent file: skip it, keep going
            print(f"skipped {path.name}: {e}")
            continue

        title, artist = parse_name(path)
        conn.execute(SAVE_SONG, {**features,
                                 "file_path": str(path.resolve()),
                                 "title": title,
                                 "artist": artist})
        conn.commit()                          # save after each song
        print(f"loaded {artist} - {title} ({features['duration_sec'] / 60:.1f} min)")

    conn.close()


if __name__ == "__main__":
    main()