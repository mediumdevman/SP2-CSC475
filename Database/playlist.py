"""
Weather Report - playlist builder (C6).

Takes a photo's vibe vector and a target length, ranks every song in the
database by distance to the photo, and keeps the closest songs until the
playlist is about the right length.

    python Database/playlist.py 0.8 0.7 0.6 --minutes 30
"""

import argparse
import math
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "weather_report.db"
AXES = ("warmth", "happiness", "energy")
TOLERANCE_SEC = 180          # a playlist may run up to 3 minutes over the target


def load_songs(system="librosa", db_path=DB_PATH):
    """Every song with a score from `system` ('librosa', 'clap', or 'both' = average of the two)."""
    if not Path(db_path).exists():
        raise FileNotFoundError(
            f"No database at {db_path}. Make it with:\n"
            "  sqlite3 Database/weather_report.db < Database/new_schema.sql\n"
            "  python Database/load_songs.py <music folder>\n"
            "  python Librosa/scorer.py")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    if system == "both":
        # average every system a song has been scored by
        query = """
            SELECT s.song_id, s.title, s.artist, s.file_path, s.duration_sec,
                   AVG(sc.warmth) AS warmth, AVG(sc.happiness) AS happiness, AVG(sc.energy) AS energy
            FROM songs s JOIN scores sc ON sc.song_id = s.song_id
            GROUP BY s.song_id"""
        rows = conn.execute(query).fetchall()
    else:
        query = """
            SELECT s.song_id, s.title, s.artist, s.file_path, s.duration_sec,
                   sc.warmth, sc.happiness, sc.energy
            FROM songs s JOIN scores sc ON sc.song_id = s.song_id
            WHERE sc.system = ?"""
        rows = conn.execute(query, (system,)).fetchall()

    conn.close()
    return [dict(r) for r in rows]


def distance(a, b):
    """Euclidean distance between two vibe vectors (only the three axes count)."""
    return math.sqrt(sum((a[axis] - b[axis]) ** 2 for axis in AXES))


def build_playlist(photo_vector, minutes, system="librosa", db_path=DB_PATH):
    """Closest songs first, added until the target length is reached.

    A song that would push the playlist more than TOLERANCE_SEC past the
    target is skipped, and the next closest song is tried instead.
    """
    songs = load_songs(system, db_path)
    for song in songs:
        song["distance"] = distance(photo_vector, song)
    songs.sort(key=lambda s: s["distance"])

    target = minutes * 60
    playlist, total = [], 0.0
    for song in songs:
        if total >= target:
            break
        length = song["duration_sec"] or 0
        if total + length > target + TOLERANCE_SEC:
            continue
        playlist.append(song)
        total += length

    return playlist, total, len(songs)


def write_m3u(playlist, out_path):
    """Save the playlist as an .m3u file that music players can open."""
    out_path = Path(out_path)
    with open(out_path, "w") as f:
        f.write("#EXTM3U\n")
        for song in playlist:
            name = f"{song['artist']} - {song['title']}" if song["artist"] else song["title"]
            f.write(f"#EXTINF:{round(song['duration_sec'] or 0)},{name}\n")
            f.write(f"{song['file_path']}\n")
    return out_path


def print_playlist(playlist, total, minutes, library_size):
    print(f"\nPlaylist: {len(playlist)} songs, {total / 60:.1f} of {minutes:g} minutes "
          f"(from {library_size} scored songs)")
    print(f"  {'#':>2}  {'song':42} {'warm':>5} {'happy':>5} {'energy':>6} {'dist':>5}")
    for i, s in enumerate(playlist, 1):
        name = f"{s['artist']} - {s['title']}" if s["artist"] else s["title"]
        print(f"  {i:>2}  {name[:42]:42} {s['warmth']:5.2f} {s['happiness']:5.2f} "
              f"{s['energy']:6.2f} {s['distance']:5.2f}")
    if total < minutes * 60 - TOLERANCE_SEC:
        print("  (library ran out before the target length: add more songs)")


if __name__ == "__main__":
    # Test the builder without a photo: give the vector by hand
    parser = argparse.ArgumentParser(description="Build a playlist from a vibe vector")
    parser.add_argument("warmth", type=float)
    parser.add_argument("happiness", type=float)
    parser.add_argument("energy", type=float)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--system", default="librosa", choices=["librosa", "clap", "both"])
    parser.add_argument("--out", help="save as .m3u")
    args = parser.parse_args()

    vector = {"warmth": args.warmth, "happiness": args.happiness, "energy": args.energy}
    playlist, total, n = build_playlist(vector, args.minutes, args.system)
    print_playlist(playlist, total, args.minutes, n)
    if args.out:
        print(f"Saved {write_m3u(playlist, args.out)}")
