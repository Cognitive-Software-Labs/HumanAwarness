"""Pixel + camera pose -> a person's position on the floor (requirement G1,
docs/context/trajectory.md). Pure numpy: `trajectory_node` supplies the
camera pose from tf (or the static rig) and the lens model.

Distance tiers, the design doc's fallback chain (same order as
human_gaze's `distance_estimator`, but placed with the camera's full pose
instead of a fixed height and tilt):

1. "ground_plane": an ankle's viewing ray meets the floor. Measures this
   person; needs the camera's height and orientation above the floor.
2. "shoulder_width": depth from the shoulder span and an adult prior.
3. "height": depth from the bounding box's height and an adult prior.

Frames: the camera is in its optical frame (x right, y down, z forward);
the "ground frame" is any frame whose z = 0 plane is the floor and z points
up (REP-103 `base_footprint`, or the floor under a static camera).
"""

import math
from dataclasses import dataclass

import numpy as np

from human_head_pose.camera_model import CameraIntrinsics, pixel_ray_camera_frame

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

GROUND_PLANE = "ground_plane"
SHOULDER_WIDTH = "shoulder_width"
HEIGHT = "height"

# Optical axes expressed in REP-103 body axes (x forward, y left, z up):
# optical z (forward) -> body x, optical x (right) -> body -y, optical y
# (down) -> body -z.
OPTICAL_TO_BODY = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

# A ray must descend at least this much per unit length to meet the floor:
# near-horizontal rays hit it absurdly far away on a tiny pixel error.
_MIN_DESCENT = 1e-3


@dataclass(frozen=True)
class Transform:
    """Rigid transform: maps a point in the child frame into the parent
    frame (`rotation @ p + translation`), like a tf lookup of
    (parent, child)."""

    rotation: np.ndarray
    translation: np.ndarray

    @staticmethod
    def identity() -> "Transform":
        return Transform(np.eye(3), np.zeros(3))

    def apply(self, point) -> np.ndarray:
        return self.rotation @ np.asarray(point, dtype=np.float64) + self.translation

    def compose(self, other: "Transform") -> "Transform":
        """`self` (A <- B) after `other` (B <- C): A <- C."""
        return Transform(self.rotation @ other.rotation, self.rotation @ other.translation + self.translation)


def rotation_from_quaternion(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def static_camera_pose(height_m: float, pitch_deg: float) -> Transform:
    """The camera's optical frame in a floor frame directly below it (x level
    and forward, y left, z up), for a rig without tf: mounted `height_m`
    above the floor, tilted down by `pitch_deg`, no roll or yaw (the same
    two numbers human_gaze's ground-plane distance uses)."""
    p = math.radians(pitch_deg)
    c, s = math.cos(p), math.sin(p)
    pitch_down = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # +pitch about y tips x below the horizon
    return Transform(pitch_down @ OPTICAL_TO_BODY, np.array([0.0, 0.0, height_m]))


@dataclass(frozen=True)
class FloorMeasurement:
    """One frame's measured position of a person, in the ground frame."""

    point: np.ndarray  # (x, y, 0): on the floor, under the person
    camera: np.ndarray  # (x, y, z): the camera's optical centre
    method: str  # GROUND_PLANE | SHOULDER_WIDTH | HEIGHT

    @property
    def range_m(self) -> float:
        """Horizontal camera-to-person distance."""
        return float(np.hypot(*(self.point[:2] - self.camera[:2])))

    @property
    def camera_height_m(self) -> float:
        return float(self.camera[2])


def floor_hit(ray_camera: np.ndarray, camera_in_ground: Transform) -> np.ndarray | None:
    """Where a camera-frame ray meets the floor (z = 0) of the ground frame,
    or None if it doesn't (pointing level or up, or the camera not above
    the floor)."""
    origin = camera_in_ground.translation
    direction = camera_in_ground.rotation @ ray_camera
    if origin[2] <= 0.0 or direction[2] > -_MIN_DESCENT:
        return None
    return origin + direction * (-origin[2] / direction[2])


def _depth_point(u: float, v: float, depth: float, intrinsics: CameraIntrinsics) -> np.ndarray | None:
    """The point on pixel (u, v)'s ray at forward depth `depth` (size-based
    tiers measure z-depth, not distance along the ray)."""
    x, y = intrinsics.normalized(u, v)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(depth) and depth > 0.0):
        return None
    return np.array([x * depth, y * depth, depth])


def _span(p1, p2, intrinsics: CameraIntrinsics) -> float:
    """Distance between two pixels once undistorted onto the z = 1 plane: an
    object of real size S at depth Z spans S / Z there, whatever the lens."""
    (x1, y1), (x2, y2) = intrinsics.normalized_points([p1, p2])
    return math.hypot(x1 - x2, y1 - y2)


def _on_floor(point_camera: np.ndarray, camera_in_ground: Transform) -> np.ndarray:
    p = camera_in_ground.apply(point_camera)
    return np.array([p[0], p[1], 0.0])


def measure_floor_position(
    keypoints: list[tuple[float, float, float]],
    bbox_xyxy: tuple[float, float, float, float] | None,
    intrinsics: CameraIntrinsics,
    camera_in_ground: Transform,
    shoulder_width_prior_m: float = 0.40,
    person_height_prior_m: float = 1.70,
    min_keypoint_conf: float = 0.3,
) -> FloorMeasurement | None:
    """The person's floor position from the first distance tier that works,
    or None. `keypoints` are COCO-17 (u, v, confidence) in pixels."""
    camera = camera_in_ground.translation.copy()

    def confident(i: int) -> bool:
        return i < len(keypoints) and keypoints[i][2] >= min_keypoint_conf

    hits = []
    for i in (LEFT_ANKLE, RIGHT_ANKLE):
        if confident(i):
            ray = pixel_ray_camera_frame(keypoints[i][0], keypoints[i][1], intrinsics)
            if np.all(np.isfinite(ray)):
                hit = floor_hit(ray, camera_in_ground)
                if hit is not None:
                    hits.append(hit)
    if hits:
        point = np.mean(hits, axis=0)
        point[2] = 0.0
        return FloorMeasurement(point, camera, GROUND_PLANE)

    if confident(LEFT_SHOULDER) and confident(RIGHT_SHOULDER):
        left, right = keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]
        width = _span(left[:2], right[:2], intrinsics)
        if math.isfinite(width) and width > 0.0:
            mid = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
            p = _depth_point(*mid, shoulder_width_prior_m / width, intrinsics)
            if p is not None:
                return FloorMeasurement(_on_floor(p, camera_in_ground), camera, SHOULDER_WIDTH)

    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        cu = (x1 + x2) / 2.0
        height = _span((cu, y1), (cu, y2), intrinsics)
        if math.isfinite(height) and height > 0.0:
            p = _depth_point(cu, (y1 + y2) / 2.0, person_height_prior_m / height, intrinsics)
            if p is not None:
                return FloorMeasurement(_on_floor(p, camera_in_ground), camera, HEIGHT)

    return None


@dataclass(frozen=True)
class NoiseModel:
    """How uncertain one measurement is, split along and across the camera
    ray (requirement G2: monocular range is far worse than bearing)."""

    range_sigma_frac: dict  # method -> 1-sigma range error as a fraction of range
    ground_plane_pitch_sigma_deg: float = 1.0  # camera tilt error; its range error grows with range^2 / height
    bearing_sigma_deg: float = 2.0
    min_sigma_m: float = 0.05

    def sigmas(self, measurement: FloorMeasurement) -> tuple[float, float]:
        """(along-ray, across-ray) 1-sigma in metres."""
        r = measurement.range_m
        along = self.range_sigma_frac.get(measurement.method, 0.25) * r
        if measurement.method == GROUND_PLANE and measurement.camera_height_m > 0.0:
            # d = h / tan(a): a tilt error da moves it by ~ (d^2 / h) da
            tilt = (r * r / measurement.camera_height_m) * math.radians(self.ground_plane_pitch_sigma_deg)
            along = math.hypot(along, tilt)
        across = r * math.radians(self.bearing_sigma_deg)
        return max(along, self.min_sigma_m), max(across, self.min_sigma_m)


def ray_covariance(sigma_along: float, sigma_across: float, direction_xy) -> np.ndarray:
    """2x2 covariance with `sigma_along` along `direction_xy` (camera ->
    person on the floor) and `sigma_across` perpendicular to it."""
    d = np.asarray(direction_xy, dtype=np.float64)
    n = np.linalg.norm(d)
    d = d / n if n > 1e-9 else np.array([1.0, 0.0])
    rot = np.array([[d[0], -d[1]], [d[1], d[0]]])
    return rot @ np.diag([sigma_along**2, sigma_across**2]) @ rot.T
