"""Monocular distance estimation for the phase-2 geometric decision rule
(docs/context/gaze.md) - the design doc's own three-tier fallback
("PARAMETRI · GEOMETRIE + TRAIECTORIE" slide): ground-plane projection from
an ankle keypoint when feet are visible, a shoulder-width size prior when
they aren't, and a person-height size prior as the last resort. Each tier
is only ever a fallback for the one before it - ground-plane projection is
the only tier that's actually measuring this specific person rather than
assuming they match an average adult's proportions, so it's preferred
whenever it's available.
"""

import math

import numpy as np

from human_gaze.camera_model import CameraIntrinsics, pixel_ray_camera_frame

_LEFT_ANKLE, _RIGHT_ANKLE = 15, 16
_LEFT_SHOULDER, _RIGHT_SHOULDER = 5, 6


def ground_plane_distance_m(
    ankle_v: float,
    intrinsics: CameraIntrinsics,
    camera_height_m: float,
    camera_pitch_deg: float,
    ankle_u: float | None = None,
) -> float | None:
    """Projects a ground-contact pixel (the ankle) onto the ground plane
    via the camera's known height and downward tilt - standard pinhole
    ground-plane triangulation, on the ankle's undistorted ray (so a wide or
    fisheye lens doesn't bend it; `ankle_u` is needed for that - without it
    the ankle is taken at the principal point's column, exact only for an
    undistorted image). Returns the straight-line (euclidean)
    distance along the viewing ray, not the horizontal ground distance
    (`camera_height_m / sin(total_deg)`, not `/ tan`) - this is what
    `camera_model.person_position_camera_frame` needs to place the person
    at the correct point along their actual viewing ray, since the two
    differ once the robot (and so the final distance-to-robot the cone
    test actually cares about) isn't assumed co-located with the camera
    - see `camera_model.CameraRobotOffset`. `None` if the ray doesn't point
    at the ground at all given the current tilt (e.g. the ankle is above
    the horizon, which shouldn't happen for a real ankle keypoint but is
    possible with a bad tilt value or a jittery detection).

    The ray is the full 3D direction (x, y, 1) on the z = 1 plane, sideways
    component included: a camera pitched down by `camera_pitch_deg` sees it
    descend by `y cos(pitch) + sin(pitch)` per unit of z, so it meets the
    ground after `camera_height_m / that` units of z, i.e. at a euclidean
    distance of `camera_height_m * sqrt(1 + x^2 + y^2) / (y cos(pitch) +
    sin(pitch))`. For x = 0 this is exactly `camera_height_m / sin(pitch +
    atan(y))`; ignoring x would under-read an ankle far to the side (~2x at
    60 deg off-axis) and so inflate the robot's cone toward a false
    "aware"."""
    x, y = intrinsics.normalized(intrinsics.cx if ankle_u is None else ankle_u, ankle_v)
    if not (math.isfinite(x) and math.isfinite(y)):  # fisheye pixel 90+ deg off-axis
        return None
    pitch = math.radians(camera_pitch_deg)
    descent = y * math.cos(pitch) + math.sin(pitch)
    if descent <= 0.0:
        return None
    return camera_height_m * math.sqrt(1.0 + x * x + y * y) / descent


def size_based_distance_m(pixel_size: float, real_size_m: float, focal_px: float) -> float | None:
    """Standard similar-triangles depth-from-known-size - shared by the
    shoulder-width and person-height fallbacks below (which measure the size
    on the undistorted z = 1 plane, i.e. `focal_px` = 1)."""
    if not math.isfinite(pixel_size) or pixel_size <= 0.0:
        return None
    return (real_size_m * focal_px) / pixel_size


def normalized_length(p1: tuple[float, float], p2: tuple[float, float], intrinsics: CameraIntrinsics) -> float:
    """Distance between two pixels once undistorted onto the z = 1 plane -
    an object of real size S at depth Z spans S / Z there, whatever the
    lens. For an undistorted image with fx == fy this is just the pixel
    distance / fx. NaN if either pixel is 90+ deg off-axis (fisheye)."""
    (x1, y1), (x2, y2) = intrinsics.normalized_points([p1, p2])
    return math.hypot(x1 - x2, y1 - y2)


def angular_size_range_m(
    p1: tuple[float, float], p2: tuple[float, float], real_size_m: float, intrinsics: CameraIntrinsics
) -> float | None:
    """Straight-line range to an object of real size `real_size_m` whose ends
    are at pixels p1, p2, from the angle between their rays:
    `real_size / (2 tan(angle / 2))`, exact when the object is perpendicular
    to the line of sight (shoulders facing the camera).

    Not the z = 1 plane span (`normalized_length`): that is exact only for an
    object parallel to the image plane, and a person facing the camera at
    angle theta off-axis spans sec^2(theta) as much there, so the depth came
    out cos(theta) too short - 3x at 70 deg on a fisheye. An object can't
    subtend more than when it faces the camera, so this range is never too
    short for any orientation: at worst too long, which shrinks the robot's
    cone (toward "unknown", not toward a false "aware")."""
    r1 = pixel_ray_camera_frame(p1[0], p1[1], intrinsics)
    r2 = pixel_ray_camera_frame(p2[0], p2[1], intrinsics)
    if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
        return None
    angle = math.acos(max(-1.0, min(1.0, float(np.dot(r1, r2)))))
    if angle <= 0.0 or angle >= math.pi:
        return None
    return real_size_m / (2.0 * math.tan(angle / 2.0))


def estimate_distance_m(
    keypoints: list[tuple[float, float, float]],
    intrinsics: CameraIntrinsics,
    camera_height_m: float,
    camera_pitch_deg: float,
    bbox_height_px: float | None = None,
    shoulder_width_prior_m: float = 0.40,
    person_height_prior_m: float = 1.70,
    min_keypoint_conf: float = 0.3,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
) -> tuple[float | None, str]:
    """Returns `(distance_m, method)` - `method` is one of "ground_plane",
    "shoulder_width", "height", or "none", so callers/diagnostics can tell
    which tier actually fired rather than only seeing the final number.

    "ground_plane" and "shoulder_width" give the straight-line range along
    the viewing ray; "height" a forward depth (a standing person is vertical,
    so parallel to the image plane vertically for a near-level camera).

    The height tier measures the box's top-to-bottom span (at its centre
    column) through the camera model when `bbox_xyxy` is given; with only
    `bbox_height_px` it divides by `fy`, right only for an undistorted
    image."""
    for idx in (_LEFT_ANKLE, _RIGHT_ANKLE):
        if idx < len(keypoints) and keypoints[idx][2] >= min_keypoint_conf:
            d = ground_plane_distance_m(
                keypoints[idx][1], intrinsics, camera_height_m, camera_pitch_deg, ankle_u=keypoints[idx][0]
            )
            if d is not None:
                return d, "ground_plane"

    if max(_LEFT_SHOULDER, _RIGHT_SHOULDER) < len(keypoints):
        left, right = keypoints[_LEFT_SHOULDER], keypoints[_RIGHT_SHOULDER]
        if left[2] >= min_keypoint_conf and right[2] >= min_keypoint_conf:
            d = angular_size_range_m((left[0], left[1]), (right[0], right[1]), shoulder_width_prior_m, intrinsics)
            if d is not None:
                return d, "shoulder_width"

    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        centre_u = (x1 + x2) / 2.0
        height = normalized_length((centre_u, y1), (centre_u, y2), intrinsics)
        d = size_based_distance_m(height, person_height_prior_m, 1.0)
        if d is not None:
            return d, "height"
    elif bbox_height_px is not None:
        d = size_based_distance_m(bbox_height_px, person_height_prior_m, intrinsics.fy)
        if d is not None:
            return d, "height"

    return None, "none"
