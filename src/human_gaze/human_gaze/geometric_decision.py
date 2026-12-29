"""Phase 2 of B2 (docs/context/gaze.md): replaces the flat threshold on the
angle to the camera (phase 1's `aware-threshold-deg` demo, still the
fallback when no distance can be estimated) with the design doc's actual
geometric test - whether the person's real 3D gaze
direction falls inside a cone around the robot's physical size at their
actual distance, per the doc's own parameters ("PARAMETRI · B PRIVIRE ÎN
TIMP + UNGHIURI" slide: theta_contact_deg, robot_radius_m,
peripheral_buffer_deg, head_only_extra_deg).

Two separate outputs, not one threshold, matching the doc's "Vede robotul?"
slide: `sees_robot` is the peripheral-vision case (robot merely in view,
not necessarily the direct target of gaze) and `direct_contact` is the
stricter, distance-independent "actually looking right at it" case. Here
`direct_contact` is only its angle half; `gaze_pipeline` also requires the
eyes to be readable and on the camera.
"""

import math
from dataclasses import dataclass

import numpy as np

from human_head_pose.geometry import angle_between_deg


@dataclass
class GeometricGazeResult:
    distance_m: float | None  # distance from the PERSON to the ROBOT - not to the camera, once they differ
    distance_method: str  # which tier produced the underlying camera-to-person measurement: "ground_plane" | "shoulder_width" | "height" | "none"
    theta_to_robot_deg: float | None  # angle between the gaze vector and the true direction to the robot
    sees_robot: bool
    direct_contact: bool
    below_robot_deg: float | None = None  # how far below the robot the gaze points (vertical angle, + = below)


def robot_cone_half_angle_deg(distance_m: float, robot_radius_m: float) -> float:
    return math.degrees(math.atan(robot_radius_m / distance_m))


def below_robot_deg(gaze_vector: np.ndarray, direction_to_robot: np.ndarray) -> float:
    """Vertical angle between where the person looks and the direction to
    the robot, + = looking below the robot. Elevations are taken against
    the camera's own horizontal plane (optical y is down), so this is exact
    for a level camera and off by at most its tilt otherwise."""

    def elevation_deg(v: np.ndarray) -> float:
        v = v / np.linalg.norm(v)
        return math.degrees(math.asin(max(-1.0, min(1.0, -float(v[1])))))

    return elevation_deg(direction_to_robot) - elevation_deg(gaze_vector)


def evaluate(
    gaze_vector: np.ndarray,
    person_position_camera_frame: np.ndarray | None,
    robot_center_camera_frame: np.ndarray,
    distance_method: str,
    source: str,
    robot_radius_m: float = 0.3,
    theta_contact_deg: float = 30.0,
    peripheral_buffer_deg: float = 45.0,
    head_only_extra_deg: float = 5.0,
    head_only_max_below_deg: float = 30.0,
    head_only_max_total_deg: float = 50.0,
) -> GeometricGazeResult:
    """`gaze_vector` is in the camera optical frame - head pose and MobileGaze
    report ray-relative angles, so callers rotate them out of the head's ray
    frame first (`camera_model.ray_frame_to_camera_frame`).

    Compares the person's and the robot's actual 3D positions (both in
    camera-optical-frame coordinates) rather than a pre-baked direction -
    so this is correct whether or not the robot is co-located with the
    camera (`camera_model.CameraRobotOffset`; the project's old assumption
    is just the zero-offset special case). `source` is "iris" or "head"
    (`GazeTrackResult.source`) - `head_only_extra_deg` widens only
    `sees_robot`, not `direct_contact`: a widened peripheral allowance
    makes sense for head pose's coarser precision, but "direct eye
    contact" shouldn't get easier to claim just because the more precise
    (iris) signal wasn't available this frame.

    The head-only allowance is meant for eyes turned sideways toward the
    robot. A head tipped down past `head_only_max_below_deg` below the
    robot is someone looking at a phone, a table or their hands - on the
    R1 that alone was 69 of 158 false "looking" frames - so a head-only
    frame that far below never counts as `sees_robot`. Measured against the
    direction to the robot, not the camera, so a robot body well below its
    camera still counts as looked at.

    The whole head-only allowance (cone + buffer + extra) is capped at
    `head_only_max_total_deg`: the cone grows as a person comes closer
    (atan(radius / d): 4 deg at 4.4 m, 11 deg at 1.6 m), and past ~50 deg
    from the head's direction hand labels mostly say the robot is no longer
    in view."""
    if person_position_camera_frame is None:
        return GeometricGazeResult(None, distance_method, None, False, False)

    vector_to_robot = robot_center_camera_frame - person_position_camera_frame
    distance_m = float(np.linalg.norm(vector_to_robot))
    if distance_m <= 0.0:
        # Degenerate (person's estimated position exactly at the robot's
        # center) - can't form a direction, but trivially "sees" it.
        return GeometricGazeResult(0.0, distance_method, 0.0, True, True)

    direction_to_robot = vector_to_robot / distance_m
    theta_deg = angle_between_deg(gaze_vector, direction_to_robot)
    cone_deg = robot_cone_half_angle_deg(distance_m, robot_radius_m)
    extra_deg = head_only_extra_deg if source == "head" else 0.0
    below_deg = below_robot_deg(gaze_vector, direction_to_robot)
    allowance_deg = cone_deg + peripheral_buffer_deg + extra_deg
    if source == "head":
        allowance_deg = min(allowance_deg, head_only_max_total_deg)
    sees_robot = theta_deg <= allowance_deg
    if source == "head" and below_deg > head_only_max_below_deg:
        sees_robot = False
    direct_contact = theta_deg <= theta_contact_deg
    return GeometricGazeResult(distance_m, distance_method, theta_deg, sees_robot, direct_contact, below_deg)
