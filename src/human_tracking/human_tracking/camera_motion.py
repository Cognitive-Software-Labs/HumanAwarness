"""Camera-motion compensation (CMC) from odometry / tf (requirement G5).

When the robot turns (or its head pans/tilts), everything in the image
slides sideways, and a track's Kalman prediction - which only knows the
person's own image motion - lands where the person no longer is: IoU
matching fails and the person gets a new ID. Here the camera's rotation
between two frames, read from tf, moves every track's box to where that
rotation sends it before the tracker predicts and matches.

Rotation only (the design doc's H = K R K^-1): a pure rotation moves
image points independent of their depth, so it is exactly compensable.
Translation (the robot driving forward) shifts near people more than far
ones and needs depth; the Kalman filter absorbs it as ordinary motion.
Points go through the camera model (pixel -> ray -> rotate -> pixel), so
plumb_bob and fisheye lenses are handled, not only pinhole.
"""

import math

import numpy as np


def rotation_from_quaternion(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_delta(world_from_camera_prev: np.ndarray, world_from_camera_now: np.ndarray) -> np.ndarray:
    """Rotation taking a direction in the previous frame's optical frame to
    the same (static) direction in the current one: R_now^T R_prev."""
    return world_from_camera_now.T @ world_from_camera_prev


def rotation_angle_deg(rotation: np.ndarray) -> float:
    c = (float(np.trace(rotation)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class PixelWarp:
    """Maps previous-frame pixels to current-frame pixels for a pure camera
    rotation (`rotation_delta`), through `intrinsics` (a
    human_head_pose.camera_model.CameraIntrinsics: `rays` / `project`)."""

    def __init__(self, rotation: np.ndarray, intrinsics):
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.intrinsics = intrinsics

    def points(self, pixels) -> np.ndarray:
        rays = self.intrinsics.rays(pixels)
        return self.intrinsics.project(rays @ self.rotation.T)

    def bbox(self, bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
        """The box moved by the rotation: its centre goes where the centre
        goes, its size scales by how the edge midpoints spread (a lens
        stretches boxes toward the image edge). None if the centre can't
        be imaged any more (rotated behind the camera)."""
        x1, y1, x2, y2 = bbox_xyxy
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        pts = self.points([(cx, cy), (x1, cy), (x2, cy), (cx, y1), (cx, y2)])
        if not np.all(np.isfinite(pts[0])):
            return None
        w, h = x2 - x1, y2 - y1
        if np.all(np.isfinite(pts[1:])) and w > 0 and h > 0:
            w = float(np.linalg.norm(pts[2] - pts[1]))
            h = float(np.linalg.norm(pts[4] - pts[3]))
        ncx, ncy = float(pts[0][0]), float(pts[0][1])
        return (ncx - w / 2.0, ncy - h / 2.0, ncx + w / 2.0, ncy + h / 2.0)
