"""Collision course with the robot (G4): person motion vs. the robot's plan
or its own motion."""

import math

import numpy as np
import pytest

from human_trajectory.trajectory import TrajectoryEstimate

from human_trajectory.collision import (
    PATH,
    STATIC,
    VELOCITY,
    RobotMotion,
    UNKNOWN,
    CollisionEstimate,
    CourseHysteresis,
    RobotVelocity,
    assess,
    assess_estimate,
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


# --- in_robot_path from a position alone (velocity not known yet) ---


def test_in_path_without_a_velocity():
    r = assess((3.0, 0.2), None, 0.1, robot(STRAIGHT))
    assert r.in_path
    # standing 3 m ahead the robot (0.5 m/s, 5 s) reaches them: on course already
    assert r.valid and r.on_course


def test_unknown_velocity_and_clear_standing_is_unknown_not_clear():
    # in the plan's corridor but 8 m ahead: standing, the robot doesn't reach them in 5 s,
    # but walking toward it they could be - unknown, with in_path still decided
    r = assess((8.0, 0.0), None, 0.1, robot(STRAIGHT))
    assert not r.valid and not r.on_course and r.in_path
    off = assess((8.0, 3.0), None, 0.1, robot(STRAIGHT))
    assert not off.valid and not off.in_path


def test_assess_estimate_picks_the_velocity():
    r = robot(STRAIGHT)
    assert assess_estimate(TrajectoryEstimate(), r) is UNKNOWN
    assert assess_estimate(TrajectoryEstimate(True, 3.0, 0.0, 0.1), None) is UNKNOWN
    no_velocity = assess_estimate(TrajectoryEstimate(True, 8.0, 0.0, 0.1), r)
    assert no_velocity.in_path and not no_velocity.valid
    # known velocity but not "moving" (noise): standing, valid clear beside the plan
    still = assess_estimate(TrajectoryEstimate(True, 3.0, 2.0, 0.1, "", True, 0.0, -0.5, False), r)
    assert still.valid and not still.on_course
    # the same velocity once "moving": walks into the robot's way
    walking = assess_estimate(TrajectoryEstimate(True, 3.0, 2.0, 0.1, "", True, 0.0, -0.5, True), r)
    assert walking.valid and walking.on_course


# --- CourseHysteresis ---

ON = CollisionEstimate(True, True, False, 0.5, 3.0)
ON_SOON = CollisionEstimate(True, True, False, 0.3, 0.5)
CLEAR = CollisionEstimate(True, False, False, 2.0, 5.0)


def run(h, flags, track_id=1, dt=0.1, t0=0.0):
    return [h.update(track_id, t0 + i * dt, e).on_course for i, e in enumerate(flags)]


def test_short_flicker_is_not_raised():
    h = CourseHysteresis(raise_s=0.3, clear_s=1.0, imminent_s=1.0)
    assert run(h, [ON, ON, CLEAR, ON, CLEAR]) == [False] * 5


def test_raised_after_holding_then_held_until_clear_long_enough():
    h = CourseHysteresis(raise_s=0.3, clear_s=0.5, imminent_s=1.0)
    out = run(h, [ON] * 5 + [CLEAR] * 7)
    assert out == [False, False, False, True, True] + [True] * 5 + [False, False]


def test_imminent_contact_raises_at_once():
    h = CourseHysteresis(raise_s=0.3, clear_s=1.0, imminent_s=1.0)
    assert run(h, [ON_SOON]) == [True]


def test_unknown_frames_pass_through_and_dont_break_a_run():
    h = CourseHysteresis(raise_s=0.3, clear_s=1.0, imminent_s=1.0)
    out = [h.update(1, i * 0.1, e) for i, e in enumerate([ON, UNKNOWN, ON, ON])]
    assert not out[1].valid and not out[1].on_course
    assert [e.on_course for e in out] == [False, False, False, True]
    # a long gap of unknown frames starts the track over
    assert h.update(1, 2.0, CLEAR).on_course is False


def test_hysteresis_merge_keeps_a_flag_and_prune_forgets():
    h = CourseHysteresis(raise_s=0.0, clear_s=1.0, imminent_s=0.0)
    run(h, [ON], track_id=7)
    run(h, [CLEAR], track_id=2)
    h.merge(7, 2)
    assert h.update(2, 0.1, CLEAR).on_course  # survivor inherits the raised flag, clears only after clear_s
    h.prune(set())
    assert not h.update(2, 0.2, CLEAR).on_course
