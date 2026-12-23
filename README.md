# spatial-scene-video

Turns a photo into a short, looping video with a moving camera. It looks like the spatial scenes in
Apple's Photos app, but you get a video file.

![Red armchair in a living room, filmed by a camera that moves in a small circle](docs/demo.webp)

Everything runs locally on your Mac: Apple's [SHARP](https://github.com/apple-aiml-research/ml-sharp)
model builds a 3D scene from the photo, and RealityKit renders it.

| Photo | `--motion horizontal` |
|---|---|
| ![The original photo of the armchair](docs/photo.jpg) | ![The same armchair, with the camera moving from side to side](docs/horizontal.webp) |

**Apple licenses the SHARP model for non-commercial scientific research only.** See
[License](#license).

## Requirements

- a Mac with Apple silicon, preferably with 16 GB of memory or more
- macOS 27 and its Command Line Tools (`xcode-select --install`)
- 6 GB of free disk space

## Installation

```bash
git clone https://github.com/bobmullut/spatial-scene-video.git
cd spatial-scene-video
./setup.sh
```

The script asks you to accept the model license and then downloads the model (2.8 GB). If the
download is interrupted, run the script again.

## Usage

```bash
./spatial ~/Desktop/photo.heic
```

You can also type `./spatial`, add a space and drag the photo from the Finder into the Terminal
window. The video is saved next to the photo as `photo-spatial.mp4`. Pictures in the Photos app have
to be exported first.

```bash
./spatial photo.heic --motion horizontal --strength 0.7
./spatial beach.jpg mountain.png
./spatial holiday -o videos                      # all photos in a folder
./spatial photo.heic --format h264               # for Windows and websites
./spatial photo.heic --format prores --fps 25    # for editing
```

| Option | | Default |
|---|---|---|
| `-o` | video file (`.mp4`, `.mov`) or folder | next to the photo |
| `--motion` | `circle`, `horizontal` or `vertical` | `circle` |
| `--strength` | 0 to 1 | 0.5 |
| `--duration` | length in seconds | 4 |
| `--cycles` | how often the movement repeats in that time | 1 |
| `--fps` | frames per second, also 23.976 or 29.97 | 30 |
| `--size` | longest side in pixels, at most that of the photo | 3840, `h264`: 1920 |
| `--format` | `mp4` (10-bit HEVC), `h264` or `prores` | `mp4` |
| `--overwrite` | replace existing videos | |

If you run a single photo again, the new video gets a number. In folders, photos that already have a
video are skipped. Subfolders are not searched.

On an M3 Max, the first photo takes about 12 seconds and each further one about 6. Trying other
options with the same photo takes about 2 seconds, because the last 20 scenes are kept in `.cache`
(65 MB each).

## Limitations

- SHARP works with 1536 × 1536 pixels, so larger videos do not show more detail.
- The video is cropped a little to hide the edges, by about 10 % at the default strength.
- What was hidden in the photo has to be guessed. If it looks smeared, use a lower `--strength`.

## Uninstall

Delete the folder and the model in `~/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt`. If you do
not use [uv](https://docs.astral.sh/uv/) otherwise, delete `~/.local/share/uv` as well.

## Development

`src/scene.py` creates the scene, `src/motion.py` plans the camera path and `renderer/main.swift`
renders the video. The tests do not need the model, but some need `ffmpeg`:

```bash
.venv/bin/python -m unittest discover tests
```

## License

The code is available under the [MIT license](LICENSE). `setup.sh` downloads these parts, which have
their own licenses:

- the SHARP model: [for non-commercial scientific research only](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL)
- the SHARP code: [Apple's license](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE)
- Python packages: various open source licenses, including GPLv3 for `plyfile`

The armchair is a [CC0 photo from PxHere](https://pxhere.com/en/photo/1108581). This project is not
affiliated with Apple.
