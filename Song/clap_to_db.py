"""
Score every song in the database with CLAP and save it as system 'clap'.

Run from the folder where song_scorer.py finds its checkpoint
(checkpoints/music_audioset_epoch_15_esc_90.14.pt):

    python clap_to_db.py
"""

import sqlite3
from pathlib import Path

from song_scorer import song_to_vector

DB_PATH = Path(__file__).resolve().parent.parent / "Database" / "weather_report.db"
SYSTEM = "clap"


def main():
    conn = sqlite3.connect(DB_PATH)
    songs = conn.execute("SELECT song_id, file_path, artist, title FROM songs").fetchall()
    done = {row[0] for row in conn.execute("SELECT song_id FROM scores WHERE system = ?", (SYSTEM,))}

    for song_id, path, artist, title in songs:
        if song_id in done:                       # already scored: skip, so reruns are quick
            continue
        try:
            v = song_to_vector(path)
        except Exception as e:                    # missing or broken file: keep going
            print(f"skipped {title}: {e}")
            continue
        conn.execute(
            "INSERT OR REPLACE INTO scores (song_id, system, warmth, happiness, energy) VALUES (?, ?, ?, ?, ?)",
            (song_id, SYSTEM, v["warmth"], v["happiness"], v["energy"]))
        conn.commit()                             # save after each song
        print(f"{artist} - {title}: " + ", ".join(f"{k} {v[k]:.2f}" for k in ("warmth", "happiness", "energy")))

    conn.close()


if __name__ == "__main__":
    main()
