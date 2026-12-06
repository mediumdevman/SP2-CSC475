import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "Database"))

import db

SYSTEM = "B_librosa"
VERSION = "rules_v1"


# Typical ranges for each feature
RANGES = {
    "tempo_bpm":     (60, 180),
    "loudness_db":   (-30, -8),
    "onset_rate":    (0.5, 5.0),
    "brightness_hz": (1000, 3500),
    "low_mid_ratio": (0.2, 0.8),
    "noisiness":     (0.0, 0.05),
    "mode_strength": (-0.3, 0.3),
}


def scale(features, name):
    #Map one feature onto 0-1 using its range
    lo, hi = RANGES[name]
    return min(max((features[name] - lo) / (hi - lo), 0.0), 1.0)


#Raw feature dict (from extract_features or the database) -> vibe vector.
def features_to_vector(features):
    
    s = {name: scale(features, name) for name in RANGES}

    # Warmth: lots of 100-800 Hz "body", not bright, not noisy
    warmth = 0.40 * s["low_mid_ratio"] + 0.35 * (1 - s["brightness_hz"]) + 0.25 * (1 - s["noisiness"])

    # Happiness: leans major, faster, brighter
    happiness = 0.45 * s["mode_strength"] + 0.35 * s["tempo_bpm"] + 0.20 * s["brightness_hz"]

    # Energy: loud, busy, fast (tempo weighted lowest because it can be wrong)
    energy = 0.40 * s["loudness_db"] + 0.35 * s["onset_rate"] + 0.25 * s["tempo_bpm"]

    return {"warmth": round(warmth, 3), "happiness": round(happiness, 3), "energy": round(energy, 3)}


def main():
    conn = db.connect()
    rows = conn.execute(
        "SELECT s.song_id, s.title, s.artist, f.* "
        "FROM songs s JOIN audio_features f USING (song_id)").fetchall()

    for row in rows:
        vector = features_to_vector(dict(row))
        db.add_scores(conn, row["song_id"], SYSTEM, vector, VERSION)
        print(f"{row['artist']} - {row['title']}: {vector}")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()