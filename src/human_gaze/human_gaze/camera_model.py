"""Camera geometry for `distance_estimator.py` and `geometric_decision.py`
(phase 2 of B2 - docs/context/gaze.md).

The camera model itself (pixel -> ray, from camera_info K/D, a calibration
YAML or `camera_hfov_deg`) lives in `human_head_pose.camera_model`, so head
pose's bearing and the gaze geometry here share one implementation; it is
re-exported below for this package's callers.
"""

from dataclasses import dataclass

import numpy as np

from human_head_pose.camera_model import (  # noqa: F401  (re-exported)
    CameraIntrinsics,
    bearing_deg_at,
    intrinsics_from_camera_info,
    intrinsics_from_hfov,
    load_camera_info_yaml,
    pixel_ray_camera_frame,
)


def ray_frame_to_camera_frame(vector_ray_frame: np.ndarray, ray_camera_frame: np.ndarray) -> np.ndarray:
    """Re-expresses a direction given in a head's ray frame
    (`human_head_pose.geometry`: +z along the camera-to-head ray, yaw/pitch
    as head pose and MobileGaze report them) in the camera optical frame.

    The ray frame is the camera turned to look straight at the head: its z
    axis is the ray, its x axis is kept level (perpendicular to the camera's
    own y axis, i.e. panned then tilted, no roll about the ray). At the
    principal point it is the camera frame itself. Other choices of roll
    about the ray differ only at second order in the ray's off-axis angles,
    and never change the angle between a direction and the ray itself."""
    z_axis = np.asarray(ray_camera_frame, dtype=np.float64)
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis)) @ np.asarray(vector_ray_frame, dtype=np.float64)


def person_position_camera_frame(
    u: float, v: float, distance_m: float, distance_method: str, intrinsics: CameraIntrinsics
) -> np.ndarray:
    """Reconstructs a person's full 3D position in camera-optical-frame
    coordinates from their reference pixel + an estimated distance -
    reconstructed differently depending on what `distance_method`
    (`distance_estimator.estimate_distance_m`) actually measured:

    - `"ground_plane"`'s and `"shoulder_width"`'s distance is a true
      straight-line (euclidean) distance along the viewing ray - scale the
      unit ray by it directly.
    - `"height"`'s distance is a depth (forward/z)
      estimate from focal-length/known-size triangulation - the standard
      approximation for monocular size-based distance (treats apparent
      size as governed by z-distance alone, ignoring the small additional
      foreshortening an off-axis/off-center person would have) - so it's
      the pixel's undistorted point on the z = 1 plane scaled to that
      depth, not the unit ray.

    Needed (rather than just a scalar distance) so the phase-2 geometric
    decision can compare the person's position against the robot's own
    position - not the camera's - once they differ (`camera_model.
    CameraRobotOffset` below)."""
    if distance_method in ("ground_plane", "shoulder_width"):
        return pixel_ray_camera_frame(u, v, intrinsics) * distance_m
    x, y = intrinsics.normalized(u, v)
    return np.array([x * distance_m, y * distance_m, distance_m], dtype=np.float64)


@dataclass
class CameraRobotOffset:
    """Fixed, rigid offset from the camera's own optical center to the
    robot body's center, measured along the *camera's own* axes (right /
    down / forward from the lens) - not the robot's own body frame.

    This is a deliberate simplification: it sidesteps ever needing to know
    which way the robot's body itself is facing (the cone test below
    treats the robot as a plain sphere of radius `robot_radius_m`, with no
    orientation at all - matching the design doc's own model), and it's
    arguably the easier thing for a real person to measure too - stand at
    the camera, measure forward/right/down to the robot's body center,
    done. It's correct as long as the camera is rigidly bolted to the
    robot body; a camera on an independently-moving gimbal/pan-tilt unit
    would need this offset to vary with the gimbal's angle, which isn't
    supported - see docs/context/gaze.md."""

    right_m: float = 0.0
    down_m: float = 0.0
    forward_m: float = 0.0


def robot_center_camera_frame(offset: CameraRobotOffset) -> np.ndarray:
    """All-zero `offset` (the project's old, now-default assumption) means
    the robot's center is exactly at the camera's own optical center."""
    return np.array([offset.right_m, offset.down_m, offset.forward_m], dtype=np.float64)
