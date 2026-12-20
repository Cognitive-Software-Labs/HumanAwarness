"""Head-only frames looking far below the robot (phone, table, hands) never
count as sees_robot (`geometric_decision.evaluate`, head_only_max_below_deg)."""

import math

import numpy as np
import pytest

from human_gaze.geometric_decision import below_robot_deg, evaluate


def direction(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Optical frame (x right, y down, z forward); + pitch = up."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])


PERSON = np.array([0.0, 0.0, 4.0])  # 4 m straight ahead, at camera height
ROBOT_AT_CAMERA = np.zeros(3)
TOWARD_CAMERA = -PERSON / np.linalg.norm(PERSON)


def gaze_toward_camera(down_deg: float, sideways_deg: float = 0.0) -> np.ndarray:
    """Facing the camera, then turned down/sideways by these angles."""
    # looking back toward -z: yaw 180 is the camera direction
    return direction(180.0 + sideways_deg, -down_deg)


def test_below_robot_angle():
    assert below_robot_deg(gaze_toward_camera(0.0), TOWARD_CAMERA) == pytest.approx(0.0, abs=1e-9)
    assert below_robot_deg(gaze_toward_camera(35.0), TOWARD_CAMERA) == pytest.approx(35.0)
    assert below_robot_deg(gaze_toward_camera(-10.0), TOWARD_CAMERA) == pytest.approx(-10.0)


def test_head_down_at_phone_does_not_see_robot():
    gaze = gaze_toward_camera(35.0)
    plain = evaluate(gaze, PERSON, ROBOT_AT_CAMERA, "ground_plane", "head", head_only_max_below_deg=90.0)
    limited = evaluate(gaze, PERSON, ROBOT_AT_CAMERA, "ground_plane", "head", head_only_max_below_deg=30.0)
    assert plain.sees_robot  # 35 deg is inside the ~43 deg head-only cone...
    assert not limited.sees_robot  # ...but that far below the robot is a phone/table
    assert limited.below_robot_deg == pytest.approx(35.0)


def test_sideways_turn_still_allowed():
    gaze = gaze_toward_camera(10.0, sideways_deg=30.0)
    assert evaluate(gaze, PERSON, ROBOT_AT_CAMERA, "ground_plane", "head").sees_robot


def test_iris_frames_not_limited():
    gaze = gaze_toward_camera(35.0)
    result = evaluate(gaze, PERSON, ROBOT_AT_CAMERA, "ground_plane", "iris", head_only_max_below_deg=30.0)
    assert result.sees_robot is False  # iris gets no head-only widening anyway: 35 > cone + buffer
    wide = evaluate(gaze, PERSON, ROBOT_AT_CAMERA, "ground_plane", "iris", peripheral_buffer_deg=40.0)
    assert wide.sees_robot  # the below-robot limit itself only applies to head-only frames


def test_measured_against_robot_not_camera():
    """Robot body 1 m below the camera, person 1.5 m away: looking at the
    robot means looking ~34 deg below the camera, which must still count."""
    person = np.array([0.0, 0.0, 1.5])
    robot = np.array([0.0, 1.0, 0.0])
    to_robot = (robot - person) / np.linalg.norm(robot - person)
    result = evaluate(to_robot, person, robot, "ground_plane", "head")
    assert result.sees_robot and result.below_robot_deg == pytest.approx(0.0, abs=1e-9)


def test_head_only_allowance_is_capped_when_close():
    """1.6 m away the cone is ~10.6 deg, so cone + 5 + 35 would be ~50.6 deg;
    the cap keeps a head turned 48 deg away from counting."""
    close = np.array([0.0, 0.0, 1.6])
    toward = -close / np.linalg.norm(close)
    gaze = direction(180.0 + 48.0, 0.0)
    uncapped = evaluate(gaze, close, ROBOT_AT_CAMERA, "ground_plane", "head", head_only_max_total_deg=90.0)
    capped = evaluate(gaze, close, ROBOT_AT_CAMERA, "ground_plane", "head")
    assert uncapped.sees_robot and not capped.sees_robot
    assert capped.theta_to_robot_deg == pytest.approx(48.0)
    assert evaluate(direction(180.0 + 40.0, 0.0), close, ROBOT_AT_CAMERA, "ground_plane", "head").sees_robot
    assert below_robot_deg(gaze, toward) == pytest.approx(0.0, abs=1e-9)
