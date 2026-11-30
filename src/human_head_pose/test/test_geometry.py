import math

import numpy as np
import pytest
import torch

from human_head_pose.geometry import angle_to_camera_deg, bearing_deg, yaw_pitch_to_vector
from human_head_pose.head_pose_estimator import _face_direction_pitch_yaw

# 6DRepNet360's own axes are the ray frame turned 180 degrees about y: its
# frontal face points along its +z, which in the ray frame points at the
# camera (-z); its +x (positive yaw) is image-left.
MODEL_TO_RAY_FRAME = np.diag([-1.0, 1.0, -1.0])


def rotation_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rotation_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def estimator_yaw_pitch(rotation):
    pitch_yaw = _face_direction_pitch_yaw(torch.tensor(rotation, dtype=torch.float32)[None])[0]
    pitch, yaw = (math.degrees(float(v)) for v in pitch_yaw)
    return yaw, pitch


def test_facing_the_camera_is_zero():
    assert angle_to_camera_deg(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)


def test_facing_away_is_180():
    assert angle_to_camera_deg(180.0, 0.0) == pytest.approx(180.0)
    assert angle_to_camera_deg(-180.0, 0.0) == pytest.approx(180.0)


@pytest.mark.parametrize("yaw", [-60.0, -20.0, 20.0, 60.0])
def test_yaw_only_turn_reads_its_own_size(yaw):
    assert angle_to_camera_deg(yaw, 0.0) == pytest.approx(abs(yaw))


@pytest.mark.parametrize("pitch", [-40.0, -15.0, 15.0, 40.0])
def test_pitch_only_tilt_counts(pitch):
    """yaw - bearing ignores pitch: a head tilted up or down with yaw 0 read 0."""
    assert angle_to_camera_deg(0.0, pitch) == pytest.approx(abs(pitch))


def test_yaw_and_pitch_combine_in_3d_not_as_a_sum():
    expected = math.degrees(math.acos(math.cos(math.radians(30)) * math.cos(math.radians(40))))
    assert angle_to_camera_deg(30.0, 40.0) == pytest.approx(expected)
    assert expected < 70.0


def test_angle_to_camera_does_not_depend_on_bearing():
    """Head pose is ray-relative: someone at the image edge looking into the
    lens reads yaw 0, and that is 0 deg from the camera wherever they are."""
    assert bearing_deg(620.0, 640.0, 70.0) > 30.0
    assert angle_to_camera_deg(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "rotation",
    [rotation_y(35.0), rotation_y(-120.0), rotation_x(25.0), rotation_y(40.0) @ rotation_x(-30.0),
     rotation_x(170.0) @ rotation_y(80.0)],
)
def test_estimator_yaw_pitch_is_the_model_face_normal_in_the_ray_frame(rotation):
    """The estimator's (pitch, yaw) from a 6DRepNet360 rotation matrix, run
    through `yaw_pitch_to_vector`, is exactly R @ [0,0,1] taken into the
    ray frame - nothing lost or flipped between the model and the angle."""
    yaw, pitch = estimator_yaw_pitch(rotation)
    expected = MODEL_TO_RAY_FRAME @ rotation @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(yaw_pitch_to_vector(yaw, pitch), expected, atol=1e-5)


def test_head_turned_toward_image_left_is_positive_yaw():
    """Matches the confirmed profile crop (nose toward image-left, yaw +75.8)."""
    yaw, pitch = estimator_yaw_pitch(rotation_y(50.0))
    assert yaw == pytest.approx(50.0, abs=1e-4)
    assert pitch == pytest.approx(0.0, abs=1e-4)
    assert yaw_pitch_to_vector(yaw, pitch)[0] < 0.0  # image-left in the ray/camera x


def test_positive_pitch_points_up():
    assert yaw_pitch_to_vector(0.0, 30.0)[1] < 0.0  # +y is down
