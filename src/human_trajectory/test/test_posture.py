"""Seated / standing evidence from COCO-17 leg keypoints."""

import math

import numpy as np

from human_head_pose.camera_model import CameraIntrinsics
from human_trajectory.geometry import static_camera_pose
from human_trajectory.posture import SEATED, STANDING, UNKNOWN, PostureParams, knee_bend_deg, leg_evidence

FISHEYE = CameraIntrinsics(
    fx=530.0, fy=530.0, cx=640.0, cy=360.0, distortion_model="equidistant", distortion=(-0.04, 0.0, 0.0, 0.0),
    width=1280, height=720,
)


def project(points_ground, pose, intrinsics=FISHEYE):
    """COCO-17 keypoints from ground-frame 3D joints {index: (x, y, z)}; others unseen."""
    out = [(0.0, 0.0, 0.0)] * 17
    for i, p in points_ground.items():
        cam = pose.rotation.T @ (np.asarray(p, float) - pose.translation)
        u, v = intrinsics.project(cam)[0]
        out[i] = (float(u), float(v), 0.9)
    return out


def body(d, lateral=0.0, seated=False):
    """A person facing the camera `d` m ahead (x forward, y left, z up)."""
    if not seated:
        z = {5: 1.42, 6: 1.42, 11: 0.92, 12: 0.92, 13: 0.50, 14: 0.50, 15: 0.08, 16: 0.08}
        x = {i: d for i in z}
    else:  # thighs horizontal toward the camera, shanks vertical
        z = {5: 1.05, 6: 1.05, 11: 0.50, 12: 0.50, 13: 0.52, 14: 0.52, 15: 0.08, 16: 0.08}
        x = {5: d, 6: d, 11: d, 12: d, 13: d - 0.45, 14: d - 0.45, 15: d - 0.45, 16: d - 0.45}
    y = {5: 0.2, 6: -0.2, 11: 0.12, 12: -0.12, 13: 0.14, 14: -0.14, 15: 0.14, 16: -0.14}
    return {i: (x[i], y[i] + lateral, z[i]) for i in z}


def test_standing_and_seated_facing_a_tilted_fisheye():
    params = PostureParams()
    for pitch in (0.0, 25.0):
        pose = static_camera_pose(1.1, pitch)
        for d, lateral in ((2.0, 0.0), (4.0, 2.5), (3.0, -2.0)):
            assert leg_evidence(project(body(d, lateral), pose), FISHEYE, pose.rotation, params) == STANDING
            assert leg_evidence(project(body(d, lateral, seated=True), pose), FISHEYE, pose.rotation, params) == SEATED


def test_knee_bend_seated_side_on():
    # seen side-on in the image: thigh horizontal, shank vertical = 90 deg
    keypoints = [(0.0, 0.0, 0.0)] * 17
    keypoints[11], keypoints[13], keypoints[15] = (100.0, 300.0, 0.9), (200.0, 300.0, 0.9), (200.0, 420.0, 0.9)
    assert math.isclose(knee_bend_deg(keypoints, 0.3), 90.0)
    pose = static_camera_pose(1.1, 0.0)
    assert leg_evidence(keypoints, FISHEYE, pose.rotation, PostureParams()) == SEATED


def test_hidden_legs_are_unknown():
    pose = static_camera_pose(1.1, 25.0)
    keypoints = project({i: p for i, p in body(3.0).items() if i in (5, 6, 11, 12)}, pose)
    assert leg_evidence(keypoints, FISHEYE, pose.rotation, PostureParams()) == UNKNOWN
    assert leg_evidence([], FISHEYE, pose.rotation, PostureParams()) == UNKNOWN
