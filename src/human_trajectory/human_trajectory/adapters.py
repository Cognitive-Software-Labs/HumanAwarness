"""ROS message <-> pure-Python adapters for trajectory_node: tf transforms
into `geometry.Transform`, a PersonDetection into a world-frame
`trajectory.Measurement`, and a `TrajectoryEstimate` back into the
message's fields."""

import math

import numpy as np

from human_head_pose.camera_model import CameraIntrinsics
from human_trajectory.geometry import (
    NoiseModel,
    Transform,
    measure_floor_position,
    ray_covariance,
    rotation_from_quaternion,
)
from human_trajectory.posture import UNKNOWN as POSTURE_UNKNOWN
from human_trajectory.posture import PostureParams, leg_evidence
from human_trajectory.trajectory import Measurement, TrajectoryEstimate

# human_tracking's state for a track matched to a detection this frame; a
# LOST_* track carries the keypoints of its last match, so measuring it
# would re-measure a stale position.
ACTIVE = "ACTIVE"


def transform_from_msg(transform) -> Transform:
    """geometry_msgs/Transform (a tf lookup's `.transform`) -> Transform."""
    t, q = transform.translation, transform.rotation
    return Transform(rotation_from_quaternion(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z]))


def detection_measurement(
    det,
    intrinsics: CameraIntrinsics,
    camera_in_ground: Transform,
    ground_in_world: Transform,
    noise: NoiseModel,
    shoulder_width_prior_m: float,
    person_height_prior_m: float,
    min_keypoint_conf: float,
    torso_length_prior_m: float = 0.52,
) -> Measurement | None:
    """This frame's world-frame measurement of the person, or None (not
    ACTIVE, or no distance tier worked)."""
    if det.state != ACTIVE:
        return None
    keypoints = [(kp.x, kp.y, kp.confidence) for kp in det.keypoints]
    bbox = (det.bbox_x, det.bbox_y, det.bbox_x + det.bbox_width, det.bbox_y + det.bbox_height)
    return keypoints_measurement(
        keypoints, bbox, intrinsics, camera_in_ground, ground_in_world, noise,
        shoulder_width_prior_m, person_height_prior_m, min_keypoint_conf, torso_length_prior_m,
    )


def detection_posture(det, intrinsics: CameraIntrinsics, camera_in_ground: Transform, params: PostureParams) -> str:
    """This frame's seated / standing leg evidence for an ACTIVE track
    (posture.leg_evidence), "" otherwise."""
    if det.state != ACTIVE:
        return POSTURE_UNKNOWN
    keypoints = [(kp.x, kp.y, kp.confidence) for kp in det.keypoints]
    return leg_evidence(keypoints, intrinsics, camera_in_ground.rotation, params)


def keypoints_measurement(
    keypoints,
    bbox_xyxy,
    intrinsics: CameraIntrinsics,
    camera_in_ground: Transform,
    ground_in_world: Transform,
    noise: NoiseModel,
    shoulder_width_prior_m: float,
    person_height_prior_m: float,
    min_keypoint_conf: float,
    torso_length_prior_m: float = 0.52,
) -> Measurement | None:
    """`detection_measurement` from plain keypoints [(x, y, conf)] and a box
    (offline scripts, no message)."""
    keypoints, bbox = list(keypoints), tuple(bbox_xyxy)
    floor = measure_floor_position(
        keypoints, bbox, intrinsics, camera_in_ground, shoulder_width_prior_m, person_height_prior_m, min_keypoint_conf,
        torso_length_prior_m,
    )
    if floor is None:
        return None
    point = ground_in_world.apply(floor.point)[:2]
    camera = ground_in_world.apply(floor.camera)[:2]
    along, across = noise.sigmas(floor)
    return Measurement(point, ray_covariance(along, across, point - camera), floor.method, floor.range_m)


def fill_detection(det, estimate: TrajectoryEstimate) -> None:
    det.position_valid = estimate.position_valid
    det.position_x = estimate.x
    det.position_y = estimate.y
    det.position_std_m = estimate.std_m
    det.position_method = estimate.method
    det.velocity_valid = estimate.velocity_valid
    det.velocity_x = estimate.vx
    det.velocity_y = estimate.vy
    det.speed_mps = estimate.speed if estimate.velocity_valid else 0.0
    det.velocity_std_mps = estimate.velocity_std_mps if estimate.velocity_valid else 0.0
    det.heading_valid = estimate.heading_valid
    det.heading_deg = math.degrees(estimate.heading_rad) if estimate.heading_valid else 0.0


def fill_collision(det, estimate) -> None:
    """A collision.CollisionEstimate into a PersonDetection (G4)."""
    det.collision_valid = estimate.valid
    det.on_collision_course = estimate.on_course
    det.in_robot_path = estimate.in_path
    det.min_separation_m = estimate.min_separation_m if estimate.valid else 0.0
    det.time_to_min_separation_s = estimate.time_to_min_s if estimate.valid else 0.0
