"""Turns photos into short videos with a moving perspective."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from motion import MAX_ZOOM, MOTIONS, build_path
from scene import HELPER, IMAGE_EXTENSIONS, ROOT, Scene, is_graphic, load_photo

VERSION = "1.0.0"
CACHE = ROOT / ".cache"
CACHE_LIMIT = 20  # scenes, about 65 MB each
SUFFIX = {"mp4": ".mp4", "h264": ".mp4", "prores": ".mov"}
MAX_PIXELS = 7680 * 4320  # RealityKit renders frames of more than 256 MB black
MAX_PIXELS_H264 = 4096 * 2160  # many devices cannot play larger H.264 videos
WELCOME = """Type ./spatial and a space, drag a photo into this window and press Return.

Example:      ./spatial photo.heic --motion horizontal
All options:  ./spatial --help"""


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.exit(2, f"Error: {message}\nAll options: ./spatial --help\n")


def number(low: float, high: float, kind=float, unit: str = "", factor: float = 1):
    """Also accepts a decimal comma and the unit, such as 0,8 or 80% or 10s."""
    def parse(text: str):
        plain = text.strip().lower().replace(",", ".")
        with_unit = unit and plain.endswith(unit)
        try:
            value = kind(plain.removesuffix(unit)) * (factor if with_unit else 1)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not a valid number")
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is not between {low} and {high}")
        return value

    return parse


def frame_rate(text: str) -> Fraction:
    value = number(1, 120, unit="fps")(text)
    # 23.976, 29.97 and 59.94 are short for 24000/1001, 30000/1001 and 60000/1001.
    ntsc = Fraction(round(value) * 1000, 1001)
    return ntsc if 0 < abs(value - ntsc) < 0.005 else Fraction(value).limit_denominator(1000)


def video_format(text: str) -> str:
    return "prores" if text.lower() == "mov" else text.lower()


def parse_args() -> argparse.Namespace:
    p = Parser(
        prog="spatial",
        description="Turns photos (or whole folders) into videos with a moving perspective.",
    )
    p.add_argument("input", type=Path, nargs="*", help="photos or folders of photos")
    p.add_argument("-o", "--output", type=Path, metavar="PATH",
                   help="video file (.mp4 or .mov) or folder (default: next to the photo)")
    p.add_argument("--motion", type=str.lower, choices=list(MOTIONS), default="circle",
                   help="camera movement (default: circle)")
    p.add_argument("--strength", type=number(0, 1, unit="%", factor=0.01), default=0.5,
                   metavar="0-1", help="strength of the movement (default: 0.5)")
    p.add_argument("--duration", type=number(0.2, 120, unit="s"), default=4.0, metavar="SECONDS",
                   help="length of the video (default: 4)")
    p.add_argument("--cycles", type=number(1, 100, int), default=1, metavar="N",
                   help="number of movements in that time (default: 1)")
    p.add_argument("--fps", type=frame_rate, default=Fraction(30), metavar="N",
                   help="frames per second, also 23.976 or 29.97 (default: 30)")
    p.add_argument("--size", type=number(128, 7680, int, unit="px"), metavar="PIXELS",
                   help="longest side, never larger than the photo (default: 3840, h264: 1920)")
    p.add_argument("--format", type=video_format, choices=list(SUFFIX),
                   help="mp4: HEVC, best quality; h264: plays almost everywhere; prores: for "
                        "editing, .mov (default: mp4, or prores if -o ends in .mov)")
    p.add_argument("--overwrite", action="store_true", help="replace existing videos")
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    args = p.parse_args()
    if not args.input:
        p.exit(2, WELCOME + "\n")
    args.input = [item.expanduser() for item in args.input]
    if args.output:
        args.output = args.output.expanduser()
    if not args.format:
        args.format = "prores" if args.output and args.output.suffix.lower() == ".mov" else "mp4"
    if not args.size:
        args.size = 1920 if args.format == "h264" else 3840
    return args


def photos_in(folder: Path) -> list[Path]:
    if folder.suffix == ".photoslibrary":
        sys.exit("This is the library of the Photos app. Export the photos first (File > Export).")
    try:
        found = sorted(f for f in folder.iterdir()
                       if f.suffix.lower() in IMAGE_EXTENSIONS and not f.name.startswith("."))
    except OSError as error:
        sys.exit(f"Cannot open {folder}: {error.strerror}")
    if not found:
        sys.exit(f"No photos in {folder} (subfolders are not searched)")
    return found


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    suffix = SUFFIX[args.format]
    output: Path | None = args.output
    photos: list[Path] = []
    for item in args.input:
        if str(item)[0] in "–—":  # some apps turn two hyphens into a dash
            sys.exit(f"Options start with two hyphens: --{str(item)[1:]}")
        if not item.exists():
            sys.exit(f"Not found: {item}")
        photos += photos_in(item) if item.is_dir() else [item]

    single = len(args.input) == 1 and not args.input[0].is_dir()
    if output and not output.is_dir() and (output.exists() or output.suffix):
        if output.suffix.lower() not in SUFFIX.values():
            sys.exit("-o must be a folder or end in .mp4 or .mov.")
        if not single:
            sys.exit("With more than one photo, -o must be a folder.")
        if output.suffix.lower() != suffix:
            sys.exit(f"With --format {args.format} the output file must end in {suffix}.")
        return [(photos[0], output)]

    # The suffix keeps IMG_1.HEIC from overwriting its Live Photo video IMG_1.MOV.
    # If there is also an IMG_1.jpg, both keep their extension in the name.
    def key(photo: Path) -> tuple[Path, str]:
        return output or photo.parent, photo.stem.casefold()

    count = Counter(key(f) for f in photos)
    jobs = [
        (f, (output or f.parent) / f"{f.stem if count[key(f)] == 1 else f.name}-spatial{suffix}")
        for f in photos
    ]
    if single and not args.overwrite:
        photo, first = jobs[0]
        target, n = first, 1
        while target.exists():
            n += 1
            target = first.with_stem(f"{first.stem}-{n}")
        jobs = [(photo, target)]
    return jobs


class Scenes:
    """Creates scenes and caches the latest ones."""

    def __init__(self) -> None:
        self.predictor = None

    def get(self, photo: Path) -> tuple[Scene, Path]:
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()[:24]
        cached = CACHE / f"{digest}.scene"
        if cached.exists():
            os.utime(cached)
            return Scene.load(cached), cached
        image, focal_px = load_photo(photo)
        if is_graphic(image):
            progress("")
            print(f"{photo.name}: looks like a drawing or screenshot, details may disappear",
                  flush=True)
        if self.predictor is None:
            from scene import ScenePredictor

            self.predictor = ScenePredictor()
        scene = self.predictor.predict(image, focal_px)
        CACHE.mkdir(exist_ok=True)
        # Renamed when complete, so an interrupted run leaves no broken scene behind.
        partial = cached.with_suffix(f".{os.getpid()}.part")
        try:
            scene.save(partial)
            partial.replace(cached)
        finally:
            partial.unlink(missing_ok=True)
        for old in sorted(CACHE.glob("*.scene"), key=os.path.getmtime)[:-CACHE_LIMIT]:
            old.unlink()
        return scene, cached


def output_size(width: int, height: int, longest: int, video: str) -> tuple[int, int]:
    pixels = MAX_PIXELS
    if video == "h264":
        longest, pixels = min(longest, 4096), MAX_PIXELS_H264
    factor = min(1.0, longest / max(width, height), (pixels / (width * height)) ** 0.5)
    # Video formats need even side lengths.
    return max(2, round(width * factor / 2) * 2), max(2, round(height * factor / 2) * 2)


def check_writable(target: Path) -> None:
    folder = next(p for p in target.absolute().parents if p.exists())
    if not os.access(folder, os.W_OK):
        raise RuntimeError(f"cannot write to {folder}. Choose another folder with -o.")


def render(scene: Scene, scene_file: Path, target: Path, args: argparse.Namespace,
           label: str) -> str:
    frames = max(2, round(args.duration * args.fps))
    path = build_path(scene, args.motion, frames, args.cycles, args.strength)
    width, height = output_size(scene.width, scene.height, args.size, args.format)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.stem}.{os.getpid()}.part{target.suffix}")
    with tempfile.TemporaryDirectory(prefix="spatial-") as tmp:
        job_file, error_file = Path(tmp) / "job.json", Path(tmp) / "errors.txt"
        job_file.write_text(json.dumps({
            "scene": str(scene_file), "output": str(partial.resolve()),
            "width": width, "height": height, "format": args.format,
            "timescale": args.fps.numerator, "frameTicks": args.fps.denominator,
            "focal": scene.focal_px * height / scene.height * path.zoom,
            "poses": path.poses.reshape(frames, 12).tolist(),
        }))
        try:
            with error_file.open("w") as errors:
                with subprocess.Popen(
                    [str(HELPER), "render", str(job_file)], stdout=subprocess.PIPE, stderr=errors,
                    text=True) as process:
                    for line in process.stdout:
                        progress(f"{label}rendering video {line.strip()}")
            if process.returncode != 0:
                raise RuntimeError(error_file.read_text().strip() or "the renderer crashed")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    info = f"{width}x{height}, {float(frames / args.fps):.3g} s, zoom {path.zoom:.2f}x"
    if path.zoom >= MAX_ZOOM:
        info += " (borders may show, try a lower --strength)"
    return info


def progress(text: str) -> None:
    if sys.stdout.isatty():
        print(f"\r\033[K{text}", end="", flush=True)


def main() -> int:
    args = parse_args()
    jobs = collect_jobs(args)
    scenes, failed = Scenes(), 0
    for index, (photo, target) in enumerate(jobs, 1):
        label = f"[{index}/{len(jobs)}] {photo.name}: " if len(jobs) > 1 else f"{photo.name}: "
        if target.exists() and not args.overwrite:
            print(f"{label}skipped, {target} already exists (use --overwrite to replace it)")
            continue
        start = time.time()
        try:
            check_writable(target)
            progress(f"{label}building the 3D scene ...")
            info = render(*scenes.get(photo), target, args, label)
        except KeyboardInterrupt:
            print("\nCancelled.")
            return 130
        except Exception as error:  # one broken photo must not stop the whole folder
            failed += 1
            progress("")
            print(f"{label}error: {error}", file=sys.stderr)
            continue
        progress("")
        print(f"{label}{target} ({info}, took {time.time() - start:.0f} s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
