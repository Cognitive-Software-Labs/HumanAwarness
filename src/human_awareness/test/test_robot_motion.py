import math

import pytest

from human_awareness.robot_motion import OdometryBuffer, RobotMotion, yaw_from_quaternion


def test_yaw_from_quaternion():
    half = math.radians(30.0) / 2
    assert yaw_from_quaternion(0.0, 0.0, math.sin(half), math.cos(half)) == pytest.approx(math.radians(30.0))
    assert yaw_from_quaternion(0.0, 0.0, 0.0, 1.0) == 0.0


def test_velocity_rotated_into_odometry_frame():
    buf = OdometryBuffer()
    buf.add(1.0, 0.0, 0.0, math.pi / 2, 0.5, 0.0)  # facing +y, driving forward
    m = buf.at(1.0)
    assert (m.vx, m.vy) == (pytest.approx(0.0, abs=1e-12), pytest.approx(0.5))
    assert m.speed == pytest.approx(0.5)


def test_interpolates_between_samples():
    buf = OdometryBuffer(max_age_s=0.2)
    buf.add(1.0, 0.0, 0.0, math.radians(170.0), 0.2, 0.0)
    buf.add(1.1, 1.0, 2.0, math.radians(-170.0), 0.4, 0.0)
    m = buf.at(1.05)
    assert (m.x, m.y) == (pytest.approx(0.5), pytest.approx(1.0))
    assert abs(m.yaw) == pytest.approx(math.pi)  # through 180, not back through 0


def test_stale_or_missing_odometry_is_unknown():
    buf = OdometryBuffer(max_age_s=0.2)
    assert buf.at(1.0) is None  # nothing received
    buf.add(1.0, 0.0, 0.0, 0.0, 0.3, 0.0)
    assert buf.at(1.15) == RobotMotion(0.0, 0.0, 0.0, 0.3, 0.0)  # nearest, within max_age_s
    assert buf.at(1.3) is None  # odometry stopped: stale
    assert buf.at(0.7) is None


def test_out_of_order_samples_and_pruning():
    buf = OdometryBuffer(max_age_s=0.2, keep_s=1.0)
    buf.add(2.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    buf.add(1.0, 1.0, 0.0, 0.0, 0.0, 0.0)  # late delivery: inserted in order
    assert buf.at(1.5) is None  # neither within 0.2 s
    assert buf.at(1.0).x == 1.0
    buf.add(3.5, 3.5, 0.0, 0.0, 0.0, 0.0)
    assert len(buf) == 1  # everything older than 1 s before the newest dropped
    buf.clear()
    assert len(buf) == 0
