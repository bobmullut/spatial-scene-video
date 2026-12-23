"""Plans the camera movement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scene import Scene

# How far the camera moves to the right and down, each as (sine, cosine) of the same phase.
MOTIONS = {
    "circle": ((1, 0), (0, 1)),
    "horizontal": ((1, 0), (0, 0)),
    "vertical": ((0, 0), (1, 0)),
}
MAX_ZOOM = 1.35
# How far the foreground or background may shift against the subject at --strength 1, as a
# fraction of the image side. This makes a given strength look similar for every photo.
FULL_STRENGTH = 0.12


@dataclass
class CameraPath:
    poses: np.ndarray  # (frames, 3, 4) camera -> world, OpenCV axes
    zoom: float


def build_path(scene: Scene, motion: str, frames: int, cycles: int, strength: float) -> CameraPath:
    solid = scene.opacity > 0.5
    points = scene.position[solid]
    subject = _subject_depth(scene, points)
    pivot = np.array([0.0, 0.0, subject])
    side = {"circle": min(scene.width, scene.height), "horizontal": scene.width,
            "vertical": scene.height}[motion]
    shift = strength * FULL_STRENGTH * side / scene.focal_px
    amplitude = _amplitude(points, subject, shift)

    # The last frame is one step before the first, so the loop has no duplicate frame.
    phase = 2 * np.pi * cycles * np.arange(frames) / frames
    eyes = np.zeros((frames, 3))
    eyes[:, :2] = np.column_stack([np.sin(phase), np.cos(phase)]) @ np.transpose(MOTIONS[motion])
    poses = np.stack([_look_at(eye * amplitude, pivot) for eye in eyes])
    return CameraPath(poses, _zoom_to_hide_borders(scene, points, poses))


def _amplitude(points: np.ndarray, subject: float, shift: float) -> float:
    """Camera travel at which no part of the image shifts by more than `shift`."""
    near, far = np.quantile(points[:, 2], [0.01, 0.99])
    parallax = max(1 / near - 1 / subject, 1 / subject - 1 / far)
    # Flat subjects such as posters have hardly any depth; the viewing angle limits those.
    return min(shift / max(parallax, 1e-9), 0.25 * subject)


def _subject_depth(scene: Scene, points: np.ndarray) -> float:
    """Distance of the subject in the image center. It stays still while the rest moves."""
    x = points[:, 0] / points[:, 2] * scene.focal_px / scene.width
    y = points[:, 1] / points[:, 2] * scene.focal_px / scene.height
    center = points[(np.abs(x) < 0.2) & (np.abs(y) < 0.2), 2]
    return float(np.quantile(center if len(center) else points[:, 2], 0.25))


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.column_stack([right, down, forward, eye])


def _zoom_to_hide_borders(scene: Scene, points: np.ndarray, poses: np.ndarray) -> float:
    """Zoom that hides the image borders at every camera position.

    SHARP extends the image a little beyond its borders. Measurements with a colored background
    show that half of the calculated zoom is enough.
    """
    half = np.array([scene.width, scene.height]) / 2 / scene.focal_px
    original = points[:, :2] / points[:, 2:] / half  # -1 ... 1 inside the photo
    zoom = 1.0
    for axis in (0, 1):
        for side in (-1, 1):
            distance = 1 - side * original[:, axis]
            rim = points[(distance > 0) & (distance < 0.02)]
            if len(rim) == 0:
                continue
            for pose in poses[:: max(1, len(poses) // 48)]:
                local = (rim - pose[:, 3]) @ pose[:, :3]
                seen = side * local[:, axis] / local[:, 2] / half[axis]
                # Let 2 % of the border points show, otherwise outliers would set the zoom.
                zoom = max(zoom, 1 / max(float(np.quantile(seen, 0.02)), 1e-3))
    return min(1 + (zoom - 1) / 2, MAX_ZOOM)
