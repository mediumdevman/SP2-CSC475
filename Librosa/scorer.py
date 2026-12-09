import csv
import sqlite3
import sys
from pathlib import Path

SYSTEM = "librosa"     # label saved in the scores table

DB_PATH = Path(__file__).resolve().parent.parent / "Database" / "weather_report.db"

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


#Raw feature dict (from extract_features or the database)
#Uses hand selected starting weights
def features_to_vector(features):
    
    s = {name: scale(features, name) for name in RANGES}

    # Warmth: lots of 100-800 Hz "body", not bright, not noisy
    warmth = 0.40 * s["low_mid_ratio"] + 0.35 * (1 - s["brightness_hz"]) + 0.25 * (1 - s["noisiness"])

    # Happiness: leans major, faster, brighter
    happiness = 0.45 * s["mode_strength"] + 0.35 * s["tempo_bpm"] + 0.20 * s["brightness_hz"]

    # Energy: loud, busy, fast (tempo weighted lowest because it can be wrong)
    energy = 0.40 * s["loudness_db"] + 0.35 * s["onset_rate"] + 0.25 * s["tempo_bpm"]

    return {"warmth": round(warmth, 3), "happiness": round(happiness, 3), "energy": round(energy, 3)}

def score_csv(csv_path):
    """Score every song in a features.csv and save the results to scores.csv beside it."""
    csv_path = Path(csv_path)
    out_path = csv_path.with_name("scores.csv")

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        features = {name: float(row[name]) for name in RANGES}   # CSV values are text
        vector = features_to_vector(features)
        results.append({"file": row["file"], **vector})
        print(f"{row['file']}: {vector}")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "warmth", "happiness", "energy"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {out_path}")


def score_database():
    """Score every song in the database and save the results to the scores table."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # lets you use row["tempo_bpm"]
    rows = conn.execute("SELECT * FROM songs").fetchall()

    for row in rows:
        vector = features_to_vector(dict(row))
        conn.execute(
            "INSERT OR REPLACE INTO scores (song_id, system, warmth, happiness, energy) "
            "VALUES (?, ?, ?, ?, ?)",
            (row["song_id"], SYSTEM, vector["warmth"], vector["happiness"], vector["energy"]))
        print(f"{row['artist']} - {row['title']}: {vector}")

    conn.commit()
    conn.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        score_csv(sys.argv[1])      # with a CSV path: score the CSV
    else:
        score_database()            # no arguments: score the database