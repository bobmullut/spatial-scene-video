"""Photo -> 3D scene (Gaussian splats) using Apple's SHARP model."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HELPER = ROOT / "build" / "spatial-render"  # built from renderer/main.swift
CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/sharp_2572gikvuh.pt"
# Only for picking files from folders. Files named directly may have any extension.
IMAGE_EXTENSIONS = {
    *(".heic .heif .hif .jpg .jpeg .jpe .jfif .png .tif .tiff .webp .avif .jxl .jp2 .gif .bmp "
      ".psd .tga .mpo").split(),
    # camera raw
    *".dng .cr2 .cr3 .nef .nrw .arw .srf .sr2 .raf .orf .rw2 .pef .srw .3fr .iiq .rwl".split(),
}
INTERNAL_SIZE = 1536  # SHARP always works at 1536 x 1536


@dataclass
class Scene:
    """Splats in OpenCV coordinates (x right, y down, z forward) with linear colors."""

    position: np.ndarray  # (N, 3)
    scale: np.ndarray  # (N, 3)
    rotation: np.ndarray  # (N, 4) as x, y, z, w
    opacity: np.ndarray  # (N,)
    color: np.ndarray  # (N, 3)
    width: int
    height: int
    focal_px: float

    def save(self, path: Path) -> None:
        """Writes a JSON line + float32 block (14 values per splat), as read by the renderer."""
        data = np.concatenate(
            [self.position, self.scale, self.rotation, self.opacity[:, None], self.color], axis=1
        ).astype("<f4")
        header = {"count": len(data), "width": self.width, "height": self.height,
                  "focal_px": self.focal_px}
        with path.open("wb") as f:
            f.write(json.dumps(header).encode() + b"\n")
            f.write(data.tobytes())

    @classmethod
    def load(cls, path: Path) -> Scene:
        with path.open("rb") as f:
            header = json.loads(f.readline())
            data = np.fromfile(f, dtype="<f4").reshape(header["count"], 14)
        return cls(data[:, 0:3], data[:, 3:6], data[:, 6:10], data[:, 10], data[:, 11:14],
                   header["width"], header["height"], header["focal_px"])


def load_photo(path: Path) -> tuple[np.ndarray, float]:
    """Loads a photo upright as sRGB, together with its focal length in pixels."""
    with tempfile.TemporaryDirectory(prefix="spatial-") as tmp:
        raw = Path(tmp) / "photo.raw"
        result = subprocess.run(
            [str(HELPER), "decode", str(path.resolve()), str(raw)], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "cannot read the photo")
        with raw.open("rb") as f:
            header = json.loads(f.readline())
            pixels = np.fromfile(f, dtype=np.uint8)
    width, height = header["width"], header["height"]
    # Same rules as SHARP: 30 mm if unknown. Values below 10 mm are physical phone focal lengths,
    # which can only roughly be converted to 35 mm film.
    focal_mm = next((f for f in (header["focal35"], header["focal"]) if f >= 1), 30.0)
    if focal_mm < 10:
        focal_mm *= 8.4
    focal_px = focal_mm * np.hypot(width, height) / np.hypot(36, 24)
    return pixels.reshape(height, width, 4)[:, :, :3], float(focal_px)


def is_graphic(image: np.ndarray) -> bool:
    """Drawings, logos and screenshots mostly consist of areas in exactly one color."""
    same = [(image[1:, 1:] == other).all(axis=2) for other in (image[:-1, 1:], image[1:, :-1])]
    return bool((same[0] & same[1]).mean() > 0.7)


class ScenePredictor:
    def __init__(self) -> None:
        # Free unused graphics memory early.
        os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.12")
        import torch
        from sharp.models import PredictorParams, create_predictor
        from torch.overrides import TorchFunctionMode

        class EmptyModel(TorchFunctionMode):
            """Skips random initial weights, which are replaced right away (saves 6 s)."""

            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = dict(kwargs or {})
                if func is torch.linspace:  # timm reads these values during construction
                    kwargs["device"] = "cpu"
                return func(*args, **kwargs)

        logging.getLogger("sharp").setLevel(logging.ERROR)
        if not CHECKPOINT.exists():
            raise SystemExit("The SHARP model is missing. Run ./setup.sh first.")
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        with torch.device("meta"), EmptyModel():
            model = create_predictor(PredictorParams())
        model.load_state_dict(torch.load(CHECKPOINT, weights_only=True, mmap=True), assign=True)
        self.model = model.eval().to(self.device)

        # SHARP encodes 35 image patches at once. In groups of 4 the result is the same, but the
        # memory peak is about 2 GB lower.
        encoder = model.monodepth_model.monodepth_predictor.encoder.patch_encoder
        encode = encoder.forward

        def encode_in_groups(patches: torch.Tensor):
            encodings, features = zip(*(encode(group) for group in torch.split(patches, 4)))
            return torch.cat(encodings), {
                key: torch.cat([group[key] for group in features]) for key in features[0]
            }

        encoder.forward = encode_in_groups

    def predict(self, image: np.ndarray, focal_px: float) -> Scene:
        import torch
        import torch.nn.functional as F
        from sharp.utils.gaussians import unproject_gaussians

        height, width = image.shape[:2]
        size = INTERNAL_SIZE
        with torch.no_grad():
            pixels = torch.from_numpy(image.copy()).float().permute(2, 0, 1)[None] / 255.0
            # Without antialiasing, shrinking a 48 MP photo would add noise.
            pixels = F.interpolate(
                pixels, size=(size, size), mode="bilinear", align_corners=False, antialias=True
            )
            disparity = torch.tensor([focal_px / width], dtype=torch.float32)
            ndc = self.model(pixels.to(self.device), disparity.to(self.device)).to("cpu")
            intrinsics = torch.tensor(
                [
                    [focal_px * size / width, 0, size / 2, 0],
                    [0, focal_px * size / height, size / 2, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                dtype=torch.float32,
            )
            # Runs on a single core, so split it up.
            cores = os.cpu_count() or 4
            parts = zip(*(torch.chunk(values, cores, dim=1) for values in ndc))
            with ThreadPoolExecutor(cores) as pool:
                g = type(ndc)(*(torch.cat(values, dim=1) for values in zip(*pool.map(
                    lambda part: unproject_gaussians(
                        type(ndc)(*part), torch.eye(4), intrinsics, (size, size)),
                    parts))))
        if self.device.type == "mps":
            torch.mps.empty_cache()

        def flat(t: torch.Tensor, channels: int) -> np.ndarray:
            return t.reshape(-1, channels).float().numpy()

        wxyz = flat(g.quaternions, 4)
        wxyz = wxyz / np.linalg.norm(wxyz, axis=1, keepdims=True)
        return Scene(
            position=flat(g.mean_vectors, 3),
            scale=flat(g.singular_values, 3),
            rotation=wxyz[:, [1, 2, 3, 0]],
            opacity=flat(g.opacities, 1)[:, 0],
            color=flat(g.colors, 3),
            width=width,
            height=height,
            focal_px=focal_px,
        )
