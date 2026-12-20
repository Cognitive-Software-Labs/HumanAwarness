import math

import numpy as np
import pytest

from human_trajectory.trajectory import (
    STAMP_ADVANCE,
    STAMP_REORDERED,
    STAMP_RESTART,
    ConstantVelocityFilter,
    Measurement,
    TrajectoryTracker,
    classify_stamp,
)

DT = 1.0 / 15.0


def meas(x: float, y: float, sigma: float = 0.1, range_m: float = 3.0) -> Measurement:
    return Measurement(np.array([x, y]), np.eye(2) * sigma**2, "ground_plane", range_m)


def walk(tracker, track_id, start, velocity, n, t0=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    est = None
    for i in range(n):
        t = t0 + i * DT
        x = start[0] + velocity[0] * t + rng.normal(0, noise)
        y = start[1] + velocity[1] * t + rng.normal(0, noise)
        est = tracker.update(track_id, t, meas(x, y, max(noise, 0.05)))
    return est


def test_first_frame_has_position_but_no_velocity():
    est = TrajectoryTracker().update(1, 0.0, meas(2.0, 1.0))
    assert est.position_valid and (est.x, est.y) == (2.0, 1.0)
    assert not est.velocity_valid and not est.heading_valid


def test_no_measurement_is_unknown_and_keeps_state():
    tracker = TrajectoryTracker()
    tracker.update(1, 0.0, meas(2.0, 1.0))
    assert not tracker.update(1, DT, None).position_valid
    assert 1 in tracker


def test_constant_walk_velocity_and_heading():
    est = walk(TrajectoryTracker(), 1, (0.0, 0.0), (0.0, 1.2), 30)
    assert est.velocity_valid
    assert (est.vx, est.vy) == (pytest.approx(0.0, abs=0.05), pytest.approx(1.2, abs=0.05))
    assert est.heading_valid and math.degrees(est.heading_rad) == pytest.approx(90.0, abs=3.0)


def test_velocity_needs_min_window():
    tracker = TrajectoryTracker(min_velocity_window_s=0.5)
    assert not walk(tracker, 1, (0, 0), (1, 0), 7).velocity_valid  # 0.4 s
    assert tracker.update(1, 8 * DT, meas(8 * DT, 0.0)).velocity_valid


def test_standing_person_has_no_heading():
    est = walk(TrajectoryTracker(), 1, (3.0, 0.0), (0.0, 0.0), 45, noise=0.05)
    assert est.velocity_valid and est.speed < 0.15
    assert not est.heading_valid


def test_noisy_walk_speed_within_tolerance():
    est = walk(TrajectoryTracker(), 1, (5.0, 0.0), (-1.0, 0.0), 60, noise=0.15, seed=3)
    assert est.speed == pytest.approx(1.0, abs=0.2)


def test_jump_rejected_then_track_continues():
    tracker = TrajectoryTracker(max_jump_m=2.0)
    walk(tracker, 1, (0, 0), (0, 0), 10)
    t = 10 * DT
    assert not tracker.update(1, t, meas(5.0, 0.0)).position_valid
    est = tracker.update(1, t + DT, meas(0.05, 0.0))
    assert est.position_valid and est.x == pytest.approx(0.0, abs=0.1)


def test_consistent_rejections_restart_filter():
    tracker = TrajectoryTracker(max_jump_m=2.0, reset_after_rejections=3)
    walk(tracker, 1, (0, 0), (0, 0), 10)
    t = 10 * DT
    assert not tracker.update(1, t, meas(5.0, 0.0)).position_valid
    assert not tracker.update(1, t + DT, meas(5.1, 0.0)).position_valid
    est = tracker.update(1, t + 2 * DT, meas(5.0, 0.1))
    assert est.position_valid and (est.x, est.y) == (5.0, 0.1)
    assert not est.velocity_valid  # history restarted


def test_scattered_outliers_never_restart():
    tracker = TrajectoryTracker(max_jump_m=2.0, reset_after_rejections=3)
    walk(tracker, 1, (0, 0), (0, 0), 10)
    t = 10 * DT
    for i, x in enumerate([5.0, 9.0, 5.0, 9.0]):
        assert not tracker.update(1, t + i * DT, meas(x, 0.0)).position_valid


def test_too_far_rejected():
    tracker = TrajectoryTracker(max_distance_m=15.0)
    assert not tracker.update(1, 0.0, meas(16.0, 0.0, range_m=16.0)).position_valid
    assert 1 not in tracker


def test_long_gap_restarts():
    tracker = TrajectoryTracker(max_gap_s=1.0)
    walk(tracker, 1, (0, 0), (1, 0), 20)
    est = tracker.update(1, 20 * DT + 1.5, meas(10.0, 0.0))  # far away, but after a gap: not a jump
    assert est.position_valid and est.x == 10.0 and not est.velocity_valid


def test_reordered_same_stamp_ignored():
    tracker = TrajectoryTracker()
    tracker.update(1, 1.0, meas(0.0, 0.0))
    assert not tracker.update(1, 1.0, meas(0.5, 0.0)).position_valid


def test_measurement_trusted_less_along_its_ray():
    f = ConstantVelocityFilter(np.zeros(2), np.eye(2) * 0.25, 1.0)
    f.update(np.array([0.5, 0.5]), np.diag([1.0, 0.01]))  # ray along x: x uncertain
    x, y = f.position
    assert y > 0.45 and x < 0.2


def test_merge_keeps_most_recent():
    tracker = TrajectoryTracker()
    tracker.update(1, 0.0, meas(0.0, 0.0))  # old identity, last seen at t=0
    tracker.update(2, 0.5, meas(4.0, 0.0))  # young track, newer
    assert tracker.merge(2, 1)
    assert 2 not in tracker
    est = tracker.update(1, 0.5 + DT, meas(4.0, 0.0))
    assert est.position_valid and est.x == pytest.approx(4.0)
    assert not tracker.merge(2, 1)  # already merged


def test_merge_keeps_survivor_when_newer():
    tracker = TrajectoryTracker()
    tracker.update(2, 0.0, meas(4.0, 0.0))
    tracker.update(1, 0.5, meas(0.0, 0.0))
    tracker.merge(2, 1)
    assert tracker.update(1, 0.5 + DT, meas(0.0, 0.0)).x == pytest.approx(0.0)


def test_prune_and_reset():
    tracker = TrajectoryTracker()
    tracker.update(1, 0.0, meas(0.0, 0.0))
    tracker.update(2, 0.0, meas(1.0, 0.0))
    tracker.prune({2})
    assert 1 not in tracker and 2 in tracker
    tracker.reset()
    assert 2 not in tracker


def test_classify_stamp():
    assert classify_stamp(1.0, None) == STAMP_ADVANCE
    assert classify_stamp(1.0, 1.0) == STAMP_ADVANCE
    assert classify_stamp(0.9, 1.0) == STAMP_REORDERED
    assert classify_stamp(0.0, 5.0) == STAMP_RESTART


# --- found on the R1 footage (2026-12-14): noise read as motion ---


def test_velocity_needs_a_one_second_window():
    tracker = TrajectoryTracker()
    est = walk(tracker, 1, (2.0, 0.0), (1.0, 0.0), 12)  # 0.73 s
    assert est.position_valid and not est.velocity_valid
    est = walk(tracker, 2, (2.0, 0.0), (1.0, 0.0), 17)  # 1.07 s
    assert est.velocity_valid and est.heading_valid


def test_noisy_standing_person_has_no_heading():
    tracker = TrajectoryTracker()
    moving = []
    rng = np.random.default_rng(3)
    for i in range(150):
        x, y = 4.0 + rng.normal(0, 0.2), 1.0 + rng.normal(0, 0.2)
        est = tracker.update(1, i * DT, meas(x, y, 0.2))
        if est.velocity_valid:
            moving.append(est.moving)
    assert moving and sum(moving) / len(moving) < 0.1
    assert est.velocity_std_mps > 0.0


def test_slow_real_walk_still_counts_as_moving():
    est = walk(TrajectoryTracker(), 1, (4.0, 0.0), (0.0, 0.4), 40, noise=0.05)
    assert est.moving and est.heading_rad == pytest.approx(math.pi / 2, abs=0.2)


def test_keypoint_drift_faster_than_a_person_is_not_a_velocity():
    # ankle point sliding 1 m a frame (each step under max_jump_m)
    tracker = TrajectoryTracker()
    for i in range(20):
        tracker.update(1, i * DT, meas(4.0, 0.0))
    for i in range(20, 26):
        est = tracker.update(1, i * DT, meas(4.0 + 0.9 * (i - 19), 0.0, 0.6))
    assert est.position_valid and not est.velocity_valid and not est.moving


def test_faster_than_max_speed_is_not_a_velocity():
    tracker = TrajectoryTracker()
    est = walk(tracker, 1, (2.0, 0.0), (5.0, 0.0), 20)  # 0.33 m a frame, each step passes the jump gate
    assert est.position_valid and not est.velocity_valid
    assert tracker.rejections["too_fast"] > 0
    assert walk(TrajectoryTracker(), 1, (2.0, 0.0), (2.5, 0.0), 20).velocity_valid  # a run is still a person


def test_switching_distance_tier_is_not_motion():
    tracker = TrajectoryTracker()
    for i in range(30):  # ankles say 4.0 m
        tracker.update(1, i * DT, meas(4.0, 0.0))
    for i in range(30, 40):  # shoulders say 4.6 m for the same standing person
        m = Measurement(np.array([4.6, 0.0]), np.eye(2) * 0.3**2, "shoulder_width", 4.6)
        est = tracker.update(1, i * DT, m)
    assert est.position_valid and not est.moving


def test_jump_gate_scales_with_measurement_uncertainty():
    def jump(sigma):
        tracker = TrajectoryTracker()
        for i in range(10):
            tracker.update(1, i * DT, meas(9.0, 0.0, sigma))
        return tracker.update(1, 10 * DT, meas(11.5, 0.0, sigma))

    assert not jump(0.1).position_valid  # 2.5 m against 0.1 m noise: rejected
    assert jump(1.3).position_valid  # 2.5 m against a far shoulder-width range: ordinary noise


# --- seated people are not walking (posture gate) ---


def legs_walk(tracker, posture_of, n, velocity=(0.4, 0.0), track_id=1):
    """A walk whose frames carry posture_of(i) as leg evidence."""
    est = []
    for i in range(n):
        t = i * DT
        est.append(tracker.update(track_id, t, meas(2.0 + velocity[0] * t, velocity[1] * t, 0.05), posture_of(i)))
    return est


def test_seated_person_shifting_legs_is_not_moving():
    # ankles slide 0.4 m/s toward the camera while the legs say seated
    est = legs_walk(TrajectoryTracker(), lambda i: "seated", 30)[-1]
    assert est.velocity_valid and est.speed == pytest.approx(0.4, abs=0.05)  # velocity still reported
    assert est.seated and not est.moving and not est.heading_valid


def test_standing_up_and_walking_is_moving_again():
    tracker = TrajectoryTracker()
    legs_walk(tracker, lambda i: "seated", 20, velocity=(0.0, 0.0))
    # stands up: standing evidence outnumbers seated within the window
    est = [tracker.update(1, (20 + i) * DT, meas(2.0 - 0.8 * i * DT, 0.0, 0.05), "standing") for i in range(25)]
    first_unseated = next(i for i, e in enumerate(est) if not e.seated)
    assert first_unseated <= 8  # < 0.6 s at 15 Hz
    assert est[-1].moving and est[-1].speed == pytest.approx(0.8, abs=0.1)


def test_sporadic_seated_evidence_with_hidden_legs_does_not_gate():
    # legs mostly unknown (occluded), an odd hallucinated "seated" frame: a walker stays a walker
    est = legs_walk(TrajectoryTracker(), lambda i: "seated" if i % 4 == 0 else "", 30)[-1]
    assert not est.seated and est.moving


def test_posture_gate_off():
    est = legs_walk(TrajectoryTracker(seated_min_frames=0), lambda i: "seated", 30)[-1]
    assert not est.seated and est.moving
