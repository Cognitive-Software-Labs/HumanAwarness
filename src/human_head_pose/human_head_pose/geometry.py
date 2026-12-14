"""Head direction relative to the camera, as a true 3D angle.

Frame convention. A head-pose (or gaze) network only ever sees a crop of the
face, cut out and resized; nothing in its input says where in the image the
crop came from. What it reads from appearance is the face's orientation
relative to the viewing ray - the line from the camera through the head -
not relative to the camera's optical axis. A person at the image edge who
looks straight into the lens shows a frontal face, and gets yaw ~0, pitch ~0.
`HeadPoseEstimator`'s yaw/pitch and MobileGaze's yaw/pitch are both read in
this "ray frame": +z along the ray, away from the camera; +x right, +y down,
so yaw = pitch = 0 points back along the ray at the camera.

Consequence: the angle between where the head points and the camera is a
function of yaw and pitch alone - no bearing correction - and it is the full
3D angle, so a pitched head counts as much as a turned one
(`angle_to_camera_deg`). Turning a ray-frame direction into the camera's
optical frame, needed only when the target is somewhere other than the
camera itself (the robot's centre, offset from the lens), is
`human_gaze.camera_model.ray_frame_to_camera_frame`.

Evidence for the ray frame over the optical-axis frame on this project's own
labeled footage is in docs/context/head_pose.md ("Ray-relative, not
axis-relative").
"""

import math

import numpy as np

# Pointing back along the viewing ray, at the camera, in the ray frame.
TOWARD_CAMERA_RAY_FRAME = np.array([0.0, 0.0, -1.0])


def wrap_deg(angle_deg: float) -> float:
    """Wrap an angle into (-180, 180]."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def bearing_deg(bbox_center_x: float, image_width: float, camera_hfov_deg: float) -> float:
    """Azimuth of a point at image x-coordinate `bbox_center_x`, relative to
    the camera's optical axis (0 = dead center), under a simple pinhole
    model with the given horizontal field of view. Does not need depth/
    distance - azimuth from a horizontal pixel offset is depth-independent
    for a pinhole camera. Informational (published as `bearing_deg`): the
    "facing the robot" angles don't subtract it, see the module docstring.
    Pinhole only: for a calibrated or distorted lens use
    `camera_model.bearing_deg_at`, which equals this with no distortion.
    """
    principal_x = image_width / 2.0
    focal_length_px = principal_x / math.tan(math.radians(camera_hfov_deg / 2.0))
    return math.degrees(math.atan2(bbox_center_x - principal_x, focal_length_px))


def yaw_pitch_to_vector(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Yaw/pitch (degrees) -> unit 3D direction in the ray frame (see module
    docstring). Positive yaw turns toward image-left, positive pitch up -
    the sign convention of the upstream MobileGaze/L2CS-Net `gaze_to_3d`,
    which `HeadPoseEstimator` also reports in (positive yaw confirmed as
    nose-toward-image-left on a real profile crop, docs/context/head_pose.md)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    return np.array(
        [-math.cos(pitch) * math.sin(yaw), -math.sin(pitch), -math.cos(pitch) * math.cos(yaw)],
        dtype=np.float64,
    )


def angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    cos_theta = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return math.degrees(math.acos(np.clip(cos_theta, -1.0, 1.0)))


def angle_to_camera_deg(yaw_deg: float, pitch_deg: float) -> float:
    """Unsigned 3D angle, 0..180, between where the head (or gaze) points
    and the direction from the head to the camera: ~0 = facing the camera,
    ~90 = profile or chin up/down, ~180 = facing directly away. Exact for
    any position in the frame, since yaw/pitch are already ray-relative."""
    return angle_between_deg(yaw_pitch_to_vector(yaw_deg, pitch_deg), TOWARD_CAMERA_RAY_FRAME)
