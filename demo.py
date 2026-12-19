"""
Weather Report - live demo: each photo gets its single best-matching song,
and a short clip of that song plays.

    python demo.py photos/*.jpg --songs ~/Music/weather_songs --play

  --songs DIR   score every song in DIR with librosa (cached, so only slow the first time)
                leave it out to use the scores in Database/weather_report.db instead
  --play        play each clip out loud (macOS afplay); clips are always saved to demo_clips/
  --pause       wait for Enter before each photo, then open the photo and play its clips
  --unique      don't give the same song to two photos
  --stretch     rescale song scores so each axis spans the full 0-1 range
  --systems     which song scorers to compare (default clap,librosa,c; CLAP needs
                Song/checkpoints/music_audioset_epoch_15_esc_90.14.pt)
"""

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for folder in ("Image", "Database", "Librosa"):
    sys.path.append(str(ROOT / folder))

AXES = ("warmth", "happiness", "energy")
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
SCORES = ROOT / "Evaluation"            # saved song scores live here, shared through git
CACHES = {"librosa": SCORES / "demo_song_scores.csv", "clap": SCORES / "demo_song_scores_clap.csv",
          "c": SCORES / "demo_song_scores_c.csv"}
NAMES = {"librosa": "B: ours (librosa rules)", "clap": "A: CLAP zero-shot", "c": "C: learned model"}
CLIP_DIR = ROOT / "demo_clips"
CLIP_SECONDS = 12


def spaced(text):
    """'KingsOfLeon' -> 'Kings Of Leon' (leaves names that already have spaces alone)"""
    if " " in text:
        return text
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text).replace("Out Kast", "OutKast")


def name_of(path):
    """'Artist - Title.mp3' or 'Artist-Title.mp3' -> ('Artist', 'Title')"""
    stem = Path(path).stem
    sep = " - " if " - " in stem else "-" if "-" in stem else None
    if sep:
        artist, title = stem.split(sep, 1)
        return spaced(artist.strip()), spaced(title.strip())
    return None, spaced(stem)


def load_scorer(system):
    """Return a function: audio path -> {warmth, happiness, energy}."""
    if system == "librosa":
        from extract_features import extract_features
        from scorer import features_to_vector
        return lambda path: features_to_vector(extract_features(path))

    if system == "c":
        from train_model import ModelC, load_labeled_dataset

        # Load the labeled songs used to train Model C
        csv_path = ROOT / "Model_C" / "labeled_test_songs.csv"
        audio_root = ROOT.parent / "mtg_dataset"

        X, y_reg, y_cls, _ = load_labeled_dataset(csv_path, audio_root=audio_root, include_vibe_scores=False)

        # Train Model C
        model_c = ModelC(ridge_alpha=200.0, include_vibe_scores=False).fit(X, y_reg, y_cls)

        # Return the Ridge regression predictions for each song
        return lambda path: model_c.score_song(path)["ridge_vector"]

    # CLAP: song_scorer.py loads checkpoints/... relative to where it runs, so load it from Song/
    import os
    sys.path.append(str(ROOT / "Song"))
    here = os.getcwd()
    os.chdir(ROOT / "Song")
    try:
        from song_scorer import song_to_vector
    finally:
        os.chdir(here)
    return lambda path: song_to_vector(str(path))


def songs_from_folder(folder, system="librosa"):
    """Score every song in the folder with one system. Results are cached in a CSV per system."""
    cache_file = CACHES[system]
    cache = {}
    if cache_file.exists():
        with open(cache_file, newline="") as f:
            # keyed by file name, so scores saved on one laptop work on everyone's
            cache = {Path(row["file_path"]).name: row for row in csv.DictReader(f)}

    files = sorted(p for p in Path(folder).expanduser().iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        sys.exit(f"No audio files in {folder}")

    score = None
    songs = []
    for i, path in enumerate(files, 1):
        key = str(path.resolve())
        if path.name in cache:
            row = cache[path.name]
            songs.append({"file_path": key, "artist": row["artist"] or None, "title": row["title"],
                          **{a: float(row[a]) for a in AXES}})
            continue
        if score is None:
            score = load_scorer(system)          # only load the model if something needs scoring
        print(f"  [{system}] scoring {i}/{len(files)}: {path.name}", flush=True)
        try:
            vector = score(path)
        except Exception as e:
            print(f"    skipped: {e}")
            continue
        artist, title = name_of(path)
        song = {"file_path": key, "artist": artist, "title": title, **{a: vector[a] for a in AXES}}
        songs.append(song)
        cache[path.name] = {**song, "artist": artist or ""}
        with open(cache_file, "w", newline="") as f:  # save after every song, so a crash loses nothing
            writer = csv.DictWriter(f, fieldnames=["file_path", "artist", "title", *AXES])
            writer.writeheader()
            writer.writerows(cache.values())
    return songs


def songs_from_database(system):
    from playlist import load_songs
    return load_songs(system)


def distance(a, b):
    return math.sqrt(sum((a[x] - b[x]) ** 2 for x in AXES))


def make_clip(song_path, out_path):
    """Save CLIP_SECONDS from about a third of the way in (past the intro), with short fades."""
    import librosa
    import numpy as np
    import soundfile as sf

    length = librosa.get_duration(path=song_path)
    start = max(0.0, min(length * 0.35, length - CLIP_SECONDS))
    y, sr = librosa.load(song_path, sr=44100, mono=False, offset=start, duration=CLIP_SECONDS)
    fade = int(0.5 * sr)
    ramp = np.linspace(0, 1, fade)
    y = np.atleast_2d(y).copy()
    y[:, :fade] *= ramp
    y[:, -fade:] *= ramp[::-1]
    sf.write(out_path, y.T, sr)
    return out_path


def label(song):
    return f"{song['artist']} - {song['title']}" if song.get("artist") else song["title"]


def stretch(songs):
    """Rescale each axis so the library's lowest song is 0 and its highest is 1."""
    for a in AXES:
        lo, hi = min(s[a] for s in songs), max(s[a] for s in songs)
        for s in songs:
            s[a] = (s[a] - lo) / (hi - lo) if hi > lo else 0.5
    return songs


def pick(vector, songs, used, unique):
    ranked = sorted(songs, key=lambda s: distance(vector, s))
    if unique:
        ranked = [s for s in ranked if s["file_path"] not in used] or ranked
    used.add(ranked[0]["file_path"])
    return ranked


def main():
    parser = argparse.ArgumentParser(description="Weather Report demo: best song for each photo")
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--songs", help="folder of audio files (otherwise use the database)")
    parser.add_argument("--systems", default="clap,librosa,c",
                        help="song scorers to compare, e.g. librosa,clap or just librosa")
    parser.add_argument("--play", action="store_true", help="play each clip (macOS)")
    parser.add_argument("--pause", action="store_true", help="wait for Enter, then open each photo")
    parser.add_argument("--unique", action="store_true", help="never reuse a song within one system")
    parser.add_argument("--stretch", action="store_true",
                        help="rescale song scores so each axis spans 0-1 across the library")
    args = parser.parse_args()

    library = {}
    for system in args.systems.split(","):
        print(f"Loading {NAMES[system]} song scores...")
        try:
            library[system] = (songs_from_folder(args.songs, system) if args.songs
                               else songs_from_database(system))
            if args.stretch:
                stretch(library[system])
            print(f"  {len(library[system])} songs ready" + (" (stretched to 0-1)" if args.stretch else "") + ".")
        except Exception as e:
            print(f"  {NAMES[system]} unavailable, skipping it: {e}")
    if not library:
        sys.exit("No song scores available.")

    print("Loading CLIP...")
    from weather_report import photo_to_vector
    CLIP_DIR.mkdir(exist_ok=True)
    used = {system: set() for system in library}

    for n, photo in enumerate(args.photos, 1):
        if args.pause:
            input(f"\n[Enter] for photo {n}: {Path(photo).name} ")
            subprocess.Popen(["open", str(photo)])   # show the photo in Preview while it's scored
        vector = photo_to_vector(photo)

        print(f"\n=== Photo {n}: {Path(photo).name}")
        print("  photo   " + "  ".join(f"{a} {vector[a]:.2f}" for a in AXES))

        picks = []
        for system, songs in library.items():
            ranked = pick(vector, songs, used[system], args.unique)
            best = ranked[0]
            picks.append((system, best))
            print(f"\n  {NAMES[system]}:  {label(best)}")
            print("    song  " + "  ".join(f"{a} {best[a]:.2f}" for a in AXES) +
                  f"   distance {distance(vector, best):.2f}")
            print("    next: " + " | ".join(f"{label(s)} ({distance(vector, s):.2f})" for s in ranked[1:3]))

        if len(picks) > 1:
            same = len({b["file_path"] for _, b in picks}) == 1
            print("\n  -> the systems agree" if same else "\n  -> the systems disagree")

        played = set()
        for system, best in picks:
            if best["file_path"] in played:
                continue
            played.add(best["file_path"])
            clip = CLIP_DIR / f"{n}_{Path(photo).stem}_{system}.wav"
            try:
                make_clip(best["file_path"], clip)
                print(f"  clip: {clip.relative_to(ROOT)}  ({NAMES[system]}: {label(best)})")
                if args.play:
                    subprocess.run(["afplay", str(clip)])
            except Exception as e:
                print(f"  (no clip: {e})")


if __name__ == "__main__":
    main()
