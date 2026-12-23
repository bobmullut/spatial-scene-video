"""Fast tests that do not need the SHARP model. Some are skipped if ffmpeg is missing.

Run: .venv/bin/python -m unittest discover tests
"""

import argparse
import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import spatial  # noqa: E402
from motion import MAX_ZOOM, build_path  # noqa: E402
from scene import Scene, is_graphic, load_photo  # noqa: E402

needs_ffmpeg = unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg: brew install ffmpeg")


def setUpModule():
    """Builds the renderer if its source code has changed."""
    subprocess.run([spatial.ROOT / "spatial", "--help"], check=True, stdout=subprocess.DEVNULL)


def photo() -> Image.Image:
    """Four different corner colors, so wrong colors and wrong rotation both show."""
    y, x = np.mgrid[0:120, 0:200]
    return Image.fromarray(np.dstack([x * 255 // 199, y * 255 // 119, 255 - x * 255 // 199])
                           .astype(np.uint8))


def scene() -> Scene:
    """A wall 4 m away with a square in front of it at 2 m."""
    rng = np.random.default_rng(0)
    wall = np.column_stack([rng.uniform(-3, 3, (20000, 2)), np.full(20000, 4.0)])
    square = np.column_stack([rng.uniform(-0.4, 0.4, (5000, 2)), np.full(5000, 2.0)])
    position = np.vstack([wall, square])
    n = len(position)
    color = np.vstack([np.tile([0.1, 0.2, 0.6], (20000, 1)), np.tile([0.8, 0.3, 0.1], (5000, 1))])
    return Scene(position, np.full((n, 3), 0.03), np.tile([0.0, 0, 0, 1], (n, 1)), np.full(n, 0.95),
                 color, 320, 200, 300.0)


def options(*inputs, **changes) -> argparse.Namespace:
    values = dict(input=list(inputs), output=None, overwrite=False, format="mp4", motion="circle",
                  duration=0.5, fps=24, cycles=1, strength=0.5, size=320)
    return argparse.Namespace(**(values | changes))


class TempCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)


class PhotoTest(TempCase):
    def check(self, path: Path, tolerance: float = 6):
        pixels, _ = load_photo(path)
        self.assertEqual(pixels.shape, (120, 200, 3))
        error = np.abs(pixels.astype(int) - np.asarray(photo()).astype(int)).mean()
        self.assertLess(error, tolerance, path.name)

    def test_formats(self):
        source = self.dir / "source.png"
        photo().save(source)
        for suffix in "png jpg webp avif gif bmp tif tga jp2".split():
            path = self.dir / f"photo.{suffix}"
            photo().save(path)
            with self.subTest(suffix):
                self.check(path)
        for suffix, name in (("heic", "heic"), ("psd", "psd")):
            path = self.dir / f"photo.{suffix}"
            subprocess.run(["sips", "-s", "format", name, source, "--out", path], check=True,
                           capture_output=True)
            with self.subTest(suffix):
                self.check(path)

    def test_color_modes(self):
        photo().quantize(256).save(self.dir / "palette.png")
        self.check(self.dir / "palette.png")
        photo().convert("RGBA").save(self.dir / "alpha.png")
        self.check(self.dir / "alpha.png")
        for mode in ("L", "LA"):
            path = self.dir / f"{mode}.png"
            photo().convert(mode).save(path)
            gray = np.asarray(photo().convert("L").convert("RGB")).astype(int)
            self.assertLess(np.abs(load_photo(path)[0] - gray).mean(), 2, mode)
        # CMYK conversion depends on the profile, so only check that the bottom left is turquoise.
        photo().convert("CMYK").save(self.dir / "cmyk.jpg")
        r, g, b = load_photo(self.dir / "cmyk.jpg")[0][-5, 5].astype(int)
        self.assertTrue(g > r + 60 and b > r + 60, (r, g, b))

    def test_transparency_becomes_white(self):
        Image.new("RGBA", (200, 120), (255, 0, 0, 0)).save(self.dir / "clear.png")
        self.assertTrue((load_photo(self.dir / "clear.png")[0] == 255).all())

    def test_all_exif_orientations(self):
        stored = {1: None, 2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM,
                  5: Image.TRANSPOSE, 6: Image.ROTATE_90, 7: Image.TRANSVERSE, 8: Image.ROTATE_270}
        for value, change in stored.items():
            image = photo() if change is None else photo().transpose(change)
            exif = Image.Exif()
            exif[0x112] = value
            path = self.dir / f"{value}.jpg"
            image.save(path, exif=exif, quality=95)
            with self.subTest(value):
                self.check(path)

    def test_focal_length(self):
        exif = Image.Exif()
        exif.get_ifd(0x8769)[0xA405] = 52
        photo().save(self.dir / "f.jpg", exif=exif)
        photo().save(self.dir / "none.jpg")
        for name, millimeters in (("f.jpg", 52), ("none.jpg", 30)):
            focal = load_photo(self.dir / name)[1]
            self.assertAlmostEqual(focal, millimeters * np.hypot(200, 120) / np.hypot(36, 24), 3)

    def test_broken_files_are_rejected(self):
        noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8))
        noise.save(self.dir / "whole.jpg")
        noise.save(self.dir / "whole.png")
        subprocess.run(["sips", "-s", "format", "heic", self.dir / "whole.png", "--out",
                        self.dir / "whole.heic"], check=True, capture_output=True)
        for suffix in ("jpg", "png", "heic"):
            data = (self.dir / f"whole.{suffix}").read_bytes()
            (self.dir / f"half.{suffix}").write_bytes(data[: len(data) // 2])
            with self.subTest(suffix), self.assertRaises(RuntimeError):
                load_photo(self.dir / f"half.{suffix}")
            load_photo(self.dir / f"whole.{suffix}")
        (self.dir / "text.jpg").write_text("not an image")
        with self.assertRaises(RuntimeError):
            load_photo(self.dir / "text.jpg")

    def test_graphics_are_recognized(self):
        rng = np.random.default_rng(0)
        self.assertFalse(is_graphic(rng.integers(0, 255, (100, 100, 3), np.uint8)))
        self.assertFalse(is_graphic(np.asarray(photo())))
        drawing = np.full((100, 100, 3), 255, np.uint8)
        drawing[40:60, 20:80] = (255, 0, 0)
        self.assertTrue(is_graphic(drawing))

    @needs_ffmpeg
    def test_complete_jpeg_with_wrong_status_is_accepted(self):
        # ImageIO wrongly reports complete 4:4:4 JPEGs written by ffmpeg as incomplete.
        photo().save(self.dir / "source.png")
        path = self.dir / "photo.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-i", self.dir / "source.png", "-pix_fmt",
                        "yuvj444p", "-q:v", "2", path], check=True)
        self.check(path)


class OptionTest(TempCase):
    def parse(self, *arguments):
        with mock.patch("sys.argv", ["spatial", "a.jpg", *map(str, arguments)]):
            return spatial.parse_args()

    def test_notations(self):
        for text in ("0.8", "0,8", "80%"):
            self.assertAlmostEqual(self.parse("--strength", text).strength, 0.8)
        self.assertEqual(self.parse("--duration", "10s").duration, 10)
        self.assertEqual(self.parse("--motion", "Vertical").motion, "vertical")
        for text, rate in (("25", 25), ("23.976", Fraction(24000, 1001)),
                           ("23,98", Fraction(24000, 1001)), ("29.97", Fraction(30000, 1001)),
                           ("59.94", Fraction(60000, 1001))):
            self.assertEqual(self.parse("--fps", text).fps, rate, text)
        for wrong in (("--strength", 80), ("--duration", "0:10"), ("--fps", 0), ("--format", "gif")):
            with self.subTest(wrong), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.parse(*wrong)

    def test_format_and_size_follow_from_the_other_options(self):
        for arguments, expected in (((), ("mp4", 3840)), (("-o", "clip.mov"), ("prores", 3840)),
                                    (("--format", "MOV"), ("prores", 3840)),
                                    (("--format", "h264"), ("h264", 1920)),
                                    (("--format", "h264", "--size", "800"), ("h264", 800))):
            args = self.parse(*arguments)
            self.assertEqual((args.format, args.size), expected, arguments)

    def test_output_size(self):
        self.assertEqual(spatial.output_size(4032, 3024, 3840, "mp4"), (3840, 2880))
        self.assertEqual(spatial.output_size(1001, 667, 3840, "mp4"), (1000, 668))
        self.assertEqual(spatial.output_size(7680, 4320, 7680, "prores"), (7680, 4320))
        width, height = spatial.output_size(8064, 6048, 7680, "mp4")
        self.assertLess(width * height * 8, 2**28)
        self.assertEqual(spatial.output_size(8192, 4320, 7680, "h264"), (4096, 2160))
        self.assertEqual(spatial.output_size(12000, 1000, 7680, "h264")[0], 4096)


class JobTest(TempCase):
    def names(self, *inputs, **changes):
        return [target.name for _, target in spatial.collect_jobs(options(*inputs, **changes))]

    def test_live_photo_video_is_never_the_target(self):
        for name in ("IMG_1.HEIC", "IMG_1.MOV"):
            (self.dir / name).touch()
        for source in (self.dir, self.dir / "IMG_1.HEIC"):
            self.assertEqual(self.names(source, format="prores"), ["IMG_1-spatial.mov"])

    def test_same_name_gets_separate_videos(self):
        for name in ("a.heic", "A.jpg", "b.png", "note.txt", ".hidden.jpg"):
            (self.dir / name).touch()
        self.assertEqual(sorted(self.names(self.dir)),
                         ["A.jpg-spatial.mp4", "a.heic-spatial.mp4", "b-spatial.mp4"])

    def test_several_files_and_output(self):
        a, b = self.dir / "a.jpg", self.dir / "b.jpg"
        a.touch(), b.touch()
        self.assertEqual(self.names(a, b, output=self.dir / "new"),
                         ["a-spatial.mp4", "b-spatial.mp4"])
        self.assertEqual(self.names(a, output=self.dir / "clip.mp4"), ["clip.mp4"])
        with self.assertRaises(SystemExit):
            self.names(a, output=self.dir / "clip.mov")
        with self.assertRaises(SystemExit):
            self.names(a, b, output=a)
        with self.assertRaises(SystemExit):  # would otherwise create a folder named clip.mp4
            self.names(a, b, output=self.dir / "clip.mp4")
        with self.assertRaises(SystemExit):
            self.names(self.dir / "missing.jpg")
        with self.assertRaises(SystemExit):
            self.names(a, output=self.dir / "clip.gif")
        # A name without an ending is a folder, even if it does not exist yet.
        jobs = spatial.collect_jobs(options(a, output=self.dir / "videos"))
        self.assertEqual(jobs, [(a, self.dir / "videos" / "a-spatial.mp4")])

    def test_single_photo_never_blocks_or_replaces(self):
        photo = self.dir / "a.jpg"
        for name, expected in (("a.jpg", "a-spatial.mp4"), ("a-spatial.mp4", "a-spatial-2.mp4"),
                               ("a-spatial-2.mp4", "a-spatial-3.mp4")):
            (self.dir / name).touch()
            self.assertEqual(self.names(photo), [expected])
        self.assertEqual(self.names(photo, overwrite=True), ["a-spatial.mp4"])
        self.assertEqual(self.names(self.dir), ["a-spatial.mp4"])  # folders skip finished photos


class RenderTest(TempCase):
    def test_scene_file_round_trip(self):
        original = scene()
        original.save(self.dir / "s")
        loaded = Scene.load(self.dir / "s")
        for field in ("position", "scale", "rotation", "opacity", "color"):
            np.testing.assert_allclose(getattr(loaded, field), getattr(original, field), rtol=1e-6)
        self.assertEqual((loaded.width, loaded.height, loaded.focal_px), (320, 200, 300.0))

    def test_motion_is_a_seamless_loop(self):
        for motion, moves in (("circle", (True, True)), ("horizontal", (True, False)),
                              ("vertical", (False, True))):
            path = build_path(scene(), motion, 60, 1, 0.5)
            eyes = path.poses[:, :, 3]
            self.assertEqual(tuple(np.ptp(eyes[:, :2], axis=0) > 0.01), moves, motion)
            steps = np.linalg.norm(np.roll(eyes, -1, axis=0) - eyes, axis=1)
            self.assertLessEqual(steps[-1], steps.max() + 1e-9)
            self.assertAlmostEqual(steps[-1], steps[0], places=2)
            self.assertTrue(1 <= path.zoom <= MAX_ZOOM)

    @needs_ffmpeg
    def test_videos(self):
        original = scene()
        original.save(self.dir / "s")
        for kind, codec, rate in (("mp4", "hevc", Fraction(24)), ("h264", "h264", Fraction(25)),
                                  ("prores", "prores", Fraction(24000, 1001))):
            target = self.dir / f"v{spatial.SUFFIX[kind]}"
            spatial.render(original, self.dir / "s", target, options(format=kind, fps=rate), "")
            info = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                 "stream=codec_name,width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0",
                 target], capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(info, f"{codec},320,200,{rate.numerator}/{rate.denominator},12")
            self.assertEqual(list(self.dir.glob(".*part*")), [])

    @needs_ffmpeg
    def test_gaps_are_filled(self):
        """Without the wall there is nothing around the square. It must not be black there."""
        s = scene()
        keep = slice(20000, None)
        s = Scene(s.position[keep], s.scale[keep], s.rotation[keep], s.opacity[keep],
                  s.color[keep], s.width, s.height, s.focal_px)
        s.save(self.dir / "s")
        target = self.dir / "v.mov"
        spatial.render(s, self.dir / "s", target, options(format="prores"), "")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", target, "-frames:v", "1", "-f",
                              "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        self.assertGreater(np.frombuffer(raw, np.uint8).reshape(200, 320, 3)[..., 0].min(), 100)

    def test_renderer_errors_are_reported(self):
        (self.dir / "s").write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            spatial.render(scene(), self.dir / "s", self.dir / "v.mp4", options(), "")
        self.assertEqual([f.name for f in self.dir.iterdir()], ["s"])

    def test_black_video_is_an_error(self):
        empty = scene()
        empty.opacity = np.zeros(len(empty.opacity))
        empty.save(self.dir / "s")
        with self.assertRaisesRegex(RuntimeError, "black"):
            spatial.render(scene(), self.dir / "s", self.dir / "v.mp4", options(), "")

    def test_folder_without_write_permission(self):
        self.dir.chmod(0o555)
        self.addCleanup(self.dir.chmod, 0o755)
        with self.assertRaisesRegex(RuntimeError, "cannot write"):
            spatial.check_writable(self.dir / "new" / "v.mp4")


if __name__ == "__main__":
    unittest.main()
