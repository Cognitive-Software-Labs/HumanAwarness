import math
from types import SimpleNamespace

import numpy as np
import pytest

from human_head_pose.camera_model import CameraIntrinsics
from human_trajectory.adapters import detection_measurement, detection_posture, fill_collision, fill_detection
from human_trajectory.collision import CollisionEstimate
from human_trajectory.posture import SEATED, PostureParams
from human_trajectory.geometry import GROUND_PLANE, NoiseModel, Transform, rotation_from_quaternion, static_camera_pose
from human_trajectory.trajectory import TrajectoryEstimate

CAM = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
NOISE = NoiseModel({GROUND_PLANE: 0.05})


def det(state="ACTIVE"):
    keypoints = [SimpleNamespace(x=0.0, y=0.0, confidence=0.0) for _ in range(17)]
    keypoints[15] = SimpleNamespace(x=320.0, y=490.0, confidence=0.9)  # normalized y = 0.5
    return SimpleNamespace(state=state, keypoints=keypoints, bbox_x=0.0, bbox_y=0.0, bbox_width=0.0, bbox_height=0.0)


def test_measurement_in_world_frame():
    half = math.radians(90.0) / 2
    robot = Transform(rotation_from_quaternion(0.0, 0.0, math.sin(half), math.cos(half)), np.array([1.0, 1.0, 0.0]))
    m = detection_measurement(det(), CAM, static_camera_pose(1.0, 0.0), robot, NOISE, 0.4, 1.7, 0.3)
    assert m.xy == pytest.approx([1.0, 3.0])  # 2 m ahead of a robot at (1, 1) facing +y
    assert m.range_m == pytest.approx(2.0)
    # along the ray (world +y) is the uncertain direction
    assert m.covariance[1, 1] > m.covariance[0, 0]


def test_lost_track_not_measured():
    assert detection_measurement(det("LOST_KALMAN"), CAM, static_camera_pose(1.0, 0.0), Transform.identity(),
                                 NOISE, 0.4, 1.7, 0.3) is None


def test_fill_detection():
    d = SimpleNamespace()
    fill_detection(d, TrajectoryEstimate(True, 1.0, 2.0, 0.1, "ground_plane", True, 0.0, 1.0, True, math.pi / 2))
    assert (d.position_x, d.position_y, d.speed_mps, d.heading_deg) == (1.0, 2.0, 1.0, pytest.approx(90.0))
    fill_detection(d, TrajectoryEstimate())
    assert not d.position_valid and d.speed_mps == 0.0 and d.position_method == ""


def test_detection_posture_seated_and_lost():
    d = det()
    for i, (x, y) in {5: (280, 200), 6: (360, 200), 11: (290, 300), 12: (350, 300), 13: (220, 300), 15: (220, 400)}.items():
        d.keypoints[i] = SimpleNamespace(x=float(x), y=float(y), confidence=0.9)
    assert detection_posture(d, CAM, static_camera_pose(1.0, 0.0), PostureParams()) == SEATED  # knee bent 90 deg
    d.state = "LOST_KALMAN"
    assert detection_posture(d, CAM, static_camera_pose(1.0, 0.0), PostureParams()) == ""


def test_fill_collision_in_path_without_a_course():
    d = SimpleNamespace()
    fill_collision(d, CollisionEstimate(in_path=True))
    assert d.in_robot_path and not d.collision_valid and not d.on_collision_course
    assert d.min_separation_m == 0.0
