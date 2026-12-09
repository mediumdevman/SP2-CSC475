import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "Image"))
sys.path.append(str(ROOT / "Database"))

from playlist import build_playlist, write_m3u, print_playlist


def photo_to_vector(path):
    # imported here so a hand-typed --vector run doesn't have to load CLIP
    from image_scorer import image_to_vector
    from context import get_context, apply_context
    photo_vector = image_to_vector(path)
    context = get_context(path)
    return apply_context(photo_vector, context)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weather Report: photo -> playlist")
    parser.add_argument("photo", nargs="?", help="path to a photo (.jpg/.png/.heic)")
    parser.add_argument("--minutes", type=float, default=45, help="target playlist length")
    parser.add_argument("--system", default="librosa", choices=["librosa", "clap", "both"],
                        help="which song scores to match against")
    parser.add_argument("--vector", type=float, nargs=3, metavar=("W", "H", "E"),
                        help="skip the photo and use this vector (for testing)")
    parser.add_argument("--out", help="where to save the .m3u (default: next to the photo)")
    args = parser.parse_args()

    if args.vector:
        vector = dict(zip(("warmth", "happiness", "energy"), args.vector))
        name = "playlist"
    elif args.photo:
        vector = photo_to_vector(args.photo)
        name = Path(args.photo).stem
    else:
        parser.error("give a photo, or --vector W H E")

    print(f"\n{args.photo or 'hand-typed vector'}")
    for key, value in vector.items():
        print(f"  {key:9} {value:.2f}")

    playlist, total, n = build_playlist(vector, args.minutes, args.system)
    print_playlist(playlist, total, args.minutes, n)

    out = args.out or (Path(args.photo).with_suffix(".m3u") if args.photo else ROOT / f"{name}.m3u")
    print(f"Saved {write_m3u(playlist, out)}")
