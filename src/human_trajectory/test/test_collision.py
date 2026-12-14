"""Collision course with the robot (G4): person motion vs. the robot's plan
or its own motion."""

import math

import numpy as np
import pytest

from human_trajectory.collision import (
    PATH,
    STATIC,
    VELOCITY,
    RobotMotion,
    RobotVelocity,
    assess,
    point_at,
    project_onto_path,
)

STRAIGHT = np.array([[0.0, 0.0], [10.0, 0.0]])  # plan: 10 m straight ahead along +x
L_SHAPE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 6.0]])  # 4 m ahead, then left


def robot(path=None, velocity=(0.5, 0.0), position=(0.0, 0.0)):
    source = PATH if path is not None else VELOCITY
    return RobotMotion(np.array(position, float), np.array(velocity, float), path, source)


def test_path_geometry():
    assert project_onto_path(np.array([3.0, 1.0]), STRAIGHT) == pytest.approx((3.0, 1.0))
    assert point_at(L_SHAPE, np.array([0.0, 4.0, 6.0, 99.0])) == pytest.approx(
        np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [4.0, 6.0]])
    )


def test_person_crossing_in_front_at_the_same_time_is_on_course():
    # robot reaches x=2 at t=4 s; person walks along y from 2 m left, reaching y=0 at t=4 s
    r = assess((2.0, 2.0), (0.0, -0.5), 0.1, robot(STRAIGHT))
    assert r.valid and r.on_course and not r.in_path
    assert r.time_to_min_s == pytest.approx(4.0, abs=0.2)
    assert r.min_separation_m < 0.2


def test_person_crossing_after_the_robot_has_passed_is_clear():
    # same crossing point, but the person arrives at t=8 s
    r = assess((2.0, 4.0), (0.0, -0.5), 0.1, robot(STRAIGHT), horizon_s=10.0)
    assert r.valid and not r.on_course


def test_person_standing_on_the_plan_is_in_path_and_on_course():
    r = assess((1.8, 0.1), (0.0, 0.0), 0.1, robot(STRAIGHT))
    assert r.in_path and r.on_course


def test_standing_beside_the_plan_is_clear():
    r = assess((3.0, 2.0), (0.0, 0.0), 0.1, robot(STRAIGHT))
    assert not r.in_path and not r.on_course
    assert r.min_separation_m == pytest.approx(math.hypot(0.5, 2.0))  # robot gets to x=2.5 in 5 s


def test_plan_behind_the_robot_does_not_count_as_in_path():
    r = assess((1.0, 0.0), (0.0, 0.0), 0.1, robot(STRAIGHT, position=(5.0, 0.0)))
    assert not r.in_path and not r.on_course


def test_robot_follows_the_turn_in_its_plan():
    # standing on the second leg of the L: a straight-line robot would miss them
    standing = (4.0, 1.5)  # robot reaches it after 5.5 m of plan, 11 s at 0.5 m/s
    assert assess(standing, (0.0, 0.0), 0.1, robot(L_SHAPE), horizon_s=12.0).on_course
    assert not assess(standing, (0.0, 0.0), 0.1, robot(None), horizon_s=12.0).on_course


def test_a_stopped_robot_with_a_plan_still_moves_along_it():
    r = assess((1.0, 0.0), (0.0, 0.0), 0.1, robot(STRAIGHT, velocity=(0.0, 0.0)))
    assert r.on_course


def test_static_robot_and_a_person_walking_into_it():
    static = RobotMotion(np.zeros(2), np.zeros(2), None, STATIC)
    assert assess((3.0, 0.0), (-1.0, 0.0), 0.1, static).on_course
    assert not assess((3.0, 0.0), (1.0, 0.0), 0.1, static).on_course


def test_slow_drift_counts_as_standing():
    static = RobotMotion(np.zeros(2), np.zeros(2), None, STATIC)
    # 0.1 m/s toward the robot from 3 m would arrive within 30 s, but it's below stop_speed
    r = assess((3.0, 0.0), (-0.1, 0.0), 0.1, static, horizon_s=30.0)
    assert not r.on_course and r.min_separation_m == pytest.approx(3.0)


def test_position_uncertainty_widens_the_clearance():
    static = RobotMotion(np.zeros(2), np.zeros(2), None, STATIC)
    passing = ((0.0, 1.0), (0.0, 0.0))  # 1.0 m from the robot
    assert not assess(*passing, 0.1, static, clearance_m=0.75).on_course
    assert assess(*passing, 0.5, static, clearance_m=0.75).on_course


def test_robot_velocity_from_positions():
    v = RobotVelocity(window_s=0.5)
    out = None
    for i in range(10):
        out = v.update(i * 0.1, np.array([0.4 * i * 0.1, 0.0]))
    assert out == pytest.approx([0.4, 0.0])
    v.reset()
    assert v.update(5.0, np.zeros(2)) == pytest.approx([0.0, 0.0])
    assert not math.isnan(out[0])
