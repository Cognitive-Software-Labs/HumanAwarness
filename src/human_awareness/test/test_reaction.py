import math
import random

import pytest

from human_awareness.reaction import ReactionDetector, person_in_odometry_frame
from human_awareness.robot_motion import RobotMotion

FPS = 15.0


def simulate(person, robot_speed=0.3, robot_start=(0.0, 0.0), heading=0.0, duration=5.0, detector=None,
             noise=None, tag=lambda t: "ground_plane", track_id=1):
    """Robot drives in a straight line along `heading` (rad, odometry frame)
    from `robot_start`; `person(t)` gives the person's position in a world
    frame whose +x is the robot's heading. Returns the onsets reported."""
    det = detector or ReactionDetector()
    c, s = math.cos(heading), math.sin(heading)
    onsets = []
    for i in range(int(duration * FPS) + 1):
        t = i / FPS
        rx_w, ry_w = robot_start[0] + robot_speed * t, robot_start[1]
        motion = RobotMotion(c * rx_w - s * ry_w, s * rx_w + c * ry_w, heading, c * robot_speed, s * robot_speed)
        px_w, py_w = person(t)
        rel = (px_w - rx_w, py_w - ry_w)  # robot frame (the world is rotated with the robot)
        if noise is not None:
            d, b = math.hypot(*rel), math.atan2(rel[1], rel[0])
            d *= 1.0 + noise.gauss(0.0, 0.05)
            b += math.radians(noise.gauss(0.0, 1.0))
            rel = (d * math.cos(b), d * math.sin(b))
        onset = det.update(track_id, t, rel, motion, tag(t))
        if onset is not None:
            onsets.append(onset)
    return onsets


def walk_then_stop(t):  # walking toward the robot at 1 m/s, stops at t = 2 s (2.4 m from it)
    return (5.0 - min(t, 2.0), 0.0)


def step_aside(t):  # standing in the robot's path, steps 0.6 m aside at t = 2-2.5 s
    return (2.8, 0.1 + 0.6 * min(max(t - 2.0, 0.0) / 0.5, 1.0))


@pytest.mark.parametrize("heading", [0.0, math.radians(90.0), math.radians(-135.0)])
def test_slow_down_is_a_reaction_from_when_it_started(heading):
    onsets = simulate(walk_then_stop, heading=heading)
    assert len(onsets) == 1  # one per episode
    # The stop is at 2.0; the onset is the start of the window's second half,
    # up to half a window (1 s) earlier: never later than the real change.
    assert 1.0 <= onsets[0] <= 2.0 + 1 / FPS


def test_sidestep_is_a_reaction():
    onsets = simulate(step_aside)
    assert len(onsets) == 1
    assert 1.0 <= onsets[0] <= 2.0 + 1 / FPS


@pytest.mark.parametrize(
    "person",
    [
        lambda t: (5.0 - 0.8 * t, 0.0),  # walking toward the robot, never slowing
        lambda t: (2.8, 0.1),  # standing in the path
        lambda t: (2.5, -2.0 + 0.8 * t),  # crossing the robot's path at a steady pace
        lambda t: (3.0, 1.5),  # standing beside the path
        lambda t: (5.0 - 1.2 * min(max(t - 1.8, 0.0), 0.5), 0.0),  # one quick step toward it, then standing
        lambda t: (2.8, 1.0 + 0.6 * min(max(t - 2.0, 0.0) / 0.5, 1.0)),  # steps aside, but wasn't in the path
    ],
)
def test_no_reaction_without_a_change(person):
    assert simulate(person, duration=4.0) == []


def test_robot_must_be_moving_close_and_approaching():
    assert simulate(walk_then_stop, robot_speed=0.05) == []  # robot (almost) still
    assert simulate(walk_then_stop, robot_speed=-0.3) == []  # driving away from the person
    assert simulate(lambda t: (walk_then_stop(t)[0] + 4.0, 0.0)) == []  # too far (6.4 m when stopping)


def test_missing_input_clears_history():
    det = ReactionDetector()
    onsets = []
    for i in range(int(5.0 * FPS) + 1):
        t = i / FPS
        motion = RobotMotion(0.3 * t, 0.0, 0.0, 0.3, 0.0)
        px, py = walk_then_stop(t)
        rel = (px - 0.3 * t, py)
        if abs(t - 2.5) < 0.5 / FPS:
            onsets.append(det.update(1, t, rel, None))  # one frame without odometry
        else:
            onsets.append(det.update(1, t, rel, motion))
    # The stop itself (t = 2) and its window were cut by the gap at 2.5 s.
    assert [o for o in onsets if o is not None] == []


def test_gap_and_distance_method_change_restart():
    assert simulate(walk_then_stop, tag=lambda t: "ground_plane" if t < 2.3 else "shoulder_width") == []
    det = ReactionDetector(max_gap_s=0.5)
    motion = RobotMotion(0.0, 0.0, 0.0, 0.3, 0.0)
    for i in range(16):
        det.update(1, i / FPS, (4.0 - i / FPS, 0.0), motion)
    det.update(1, 2.0, (3.0, 0.0), motion)  # 1 s gap
    assert len(det._tracks[1].samples) == 1


def test_standing_person_with_noisy_distance_never_reacts():
    for seed in range(20):
        noise = random.Random(seed)
        onsets = simulate(lambda t: (2.5, 0.0), robot_speed=0.15, robot_start=(-1.5, 0.0), duration=12.0,
                          noise=noise)
        assert onsets == [], f"seed {seed}"


def test_person_in_odometry_frame():
    m = RobotMotion(1.0, 2.0, math.pi / 2, 0.0, 0.0)
    x, y = person_in_odometry_frame((1.0, 0.0), m)  # 1 m ahead of a robot facing +y
    assert (x, y) == (pytest.approx(1.0), pytest.approx(3.0))


def test_prune_and_reset():
    det = ReactionDetector()
    motion = RobotMotion(0.0, 0.0, 0.0, 0.3, 0.0)
    det.update(1, 0.0, (2.0, 0.0), motion)
    det.update(2, 0.0, (2.0, 0.0), motion)
    det.prune({2})
    assert set(det._tracks) == {2}
    det.reset()
    assert det._tracks == {}


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        ReactionDetector(min_samples_per_half=1)
    with pytest.raises(ValueError):
        ReactionDetector(slow_down_ratio=1.0)
