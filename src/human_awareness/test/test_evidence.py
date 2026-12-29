"""AW-12..15 in the aggregator: fusion_weights file, proximity prior, events
(gesture, reaction; retroactive), the last-evidence report, and merges
carrying all of them."""

import math
import os
from types import SimpleNamespace

import pytest

from human_awareness.adapters import gesture_inputs, person_position_robot, proximity_prior
from human_awareness.awareness import (
    SOURCE_GESTURE,
    SOURCE_HEAD,
    SOURCE_IRIS,
    SOURCE_REACTION,
    AwarenessAggregator,
    AwarenessCue,
    AwarenessEvent,
)
from human_awareness.fusion_weights import FUSION_WEIGHT_KEYS, load_fusion_weights, parse_fusion_weights
from human_awareness.robot_motion import RobotMotion

SEES_HEAD = AwarenessCue(True, SOURCE_HEAD, clear=True)
SEES_IRIS = AwarenessCue(True, SOURCE_IRIS, clear=True)
AWAY_HEAD = AwarenessCue(False, SOURCE_HEAD)
AWAY_IRIS = AwarenessCue(False, SOURCE_IRIS)

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "fusion_weights.yaml")


def feed(agg, track_id, cue, t_start, t_end, fps, prior=None):
    n = round((t_end - t_start) * fps)
    est = None
    for i in range(n + 1):
        est = agg.observe(track_id, t_start + i / fps, cue, prior)
    return est


# --- AW-14: fusion_weights ---


def test_installed_fusion_weights_file_loads_every_source():
    weights = load_fusion_weights(CONFIG)
    assert set(weights) == set(FUSION_WEIGHT_KEYS.values())
    AwarenessAggregator(**weights)  # all in range


def test_fusion_weights_file_keeps_head_and_iris_behaviour():
    from_file, default = AwarenessAggregator(**load_fusion_weights(CONFIG)), AwarenessAggregator()
    for agg in (from_file, default):
        feed(agg, 1, SEES_HEAD, 0.0, 1.0, 30)
        feed(agg, 1, AWAY_IRIS, 1.1, 10.0, 30)
        feed(agg, 1, SEES_IRIS, 10.1, 10.5, 30)
    assert from_file.get(1) == default.get(1)


@pytest.mark.parametrize(
    "data",
    [
        {"iris": 1.0, "head": 0.5, "reaction": 0.1, "gesture": 0.5},  # missing proximity_prior
        {"iris": 1.0, "head": 0.5, "reaction": 0.1, "gesture": 0.5, "proximity_prior": 0.1, "body": 0.3},
        {"iris": 1.0, "head": "0.5", "reaction": 0.1, "gesture": 0.5, "proximity_prior": 0.1},
        {"iris": True, "head": 0.5, "reaction": 0.1, "gesture": 0.5, "proximity_prior": 0.1},
        [1.0, 0.5],
        None,
    ],
)
def test_fusion_weights_rejects_bad_files(data):
    with pytest.raises(ValueError):
        parse_fusion_weights(data)


def test_fusion_weights_maps_keys_to_aggregator_arguments():
    kwargs = parse_fusion_weights({"iris": 1, "head": 0.4, "reaction": 0.2, "gesture": 0.7, "proximity_prior": 0.0})
    assert kwargs == {"weight_iris": 1.0, "weight_head": 0.4, "weight_reaction": 0.2, "weight_gesture": 0.7,
                      "weight_prior": 0.0}


@pytest.mark.parametrize(
    "kwargs",
    [{"weight_reaction": -0.1}, {"weight_gesture": 1.5}, {"weight_prior": 2.0}, {"prior_max_value": 0.5},
     {"prior_max_value": 1.1}],
)
def test_rejects_bad_evidence_parameters(kwargs):
    with pytest.raises(ValueError):
        AwarenessAggregator(**kwargs)


# --- AW-13: proximity prior ---


def test_prior_alone_rises_slowly_to_its_ceiling():
    agg = AwarenessAggregator(weight_prior=0.1, prior_max_value=0.55, rise_time_s=0.5, tau_s=20.0)
    est = feed(agg, 1, None, 0.0, 5.0, 30, prior=True)
    # Pulled toward 0.55 at 0.2/s and back toward 0.5 at 0.05/s.
    k = 0.2 + 0.05
    target = (0.2 * 0.55 + 0.05 * 0.5) / k
    assert est.value == pytest.approx(target + (0.5 - target) * math.exp(-k * 5.0))
    assert 0.5 < est.value < 0.55
    assert est.confidence == 0.0  # not an observation of the person
    assert feed(agg, 1, None, 5.0, 600.0, 2, prior=True).value < 0.55


def test_prior_with_seen_not_looking():
    head, iris = AwarenessAggregator(), AwarenessAggregator()
    head_est = feed(head, 1, AWAY_HEAD, 0.0, 60.0, 30, prior=True)
    iris_est = feed(iris, 1, AWAY_IRIS, 0.0, 60.0, 30, prior=True)
    assert head_est.value == pytest.approx((0.05 * 0.25 + 0.2 * 0.55) / 0.25, abs=1e-3)  # 0.49
    assert iris_est.value == pytest.approx(0.2 * 0.55 / 0.25, abs=1e-3)  # 0.44: unknown, not aware
    no_prior = feed(AwarenessAggregator(), 1, AWAY_HEAD, 0.0, 60.0, 30)
    assert head_est.confidence == pytest.approx(no_prior.confidence)


def test_prior_never_lowers_the_value():
    def run(prior):
        agg = AwarenessAggregator(forget_delay_s=1.0)
        feed(agg, 1, SEES_IRIS, 0.0, 2.0, 30)
        return [feed(agg, 1, AWAY_HEAD, 2.0 + 1 / 30, t, 30, prior=prior).value for t in (5.0,)] + [
            feed(agg, 1, AWAY_HEAD, 5.0 + 1 / 30, 40.0, 30, prior=prior).value
        ]

    with_prior, without = run(True), run(False)
    assert with_prior[0] == pytest.approx(without[0])  # above the ceiling: no effect
    assert with_prior[0] > 0.55
    assert with_prior[1] > without[1]  # below it, it slows the fall
    assert with_prior[1] < 0.55


def test_prior_adds_nothing_while_seeing_the_robot():
    with_prior, without = AwarenessAggregator(), AwarenessAggregator()
    assert feed(with_prior, 1, SEES_HEAD, 0.0, 3.0, 30, prior=True) == feed(without, 1, SEES_HEAD, 0.0, 3.0, 30)


def test_prior_frame_rate_independent_across_the_ceiling():
    def run(fps):
        agg = AwarenessAggregator(forget_delay_s=0.5)
        feed(agg, 1, SEES_IRIS, 0.0, 1.0, fps)
        return feed(agg, 1, None, 1.1, 30.0, fps, prior=True)

    reference = run(10)
    for fps in (30, 60):
        assert run(fps).value == pytest.approx(reference.value, abs=1e-9)


def test_prior_holds_cue_max_age_and_false_ends_it():
    held = AwarenessAggregator(cue_max_age_s=0.5)
    held.observe(1, 0.0, None, True)
    held_est = held.observe(1, 2.0, None)
    ended = AwarenessAggregator(cue_max_age_s=0.5)
    ended.observe(1, 0.0, None, True)
    ended.observe(1, 0.1, None, False)
    ended_est = ended.observe(1, 2.0, None)
    assert held_est.value > ended_est.value > 0.5


def test_prior_weight_zero_is_off():
    agg = AwarenessAggregator(weight_prior=0.0)
    assert feed(agg, 1, None, 0.0, 10.0, 30, prior=True).value == pytest.approx(0.5)


def test_prior_is_not_reported_as_evidence():
    est = feed(AwarenessAggregator(), 1, AWAY_HEAD, 0.0, 5.0, 30, prior=True)
    assert (est.evidence_source, est.evidence_age_s) == ("", -1.0)


# --- AW-12: events (gesture, reaction) ---


def test_gesture_is_strong_evidence():
    agg = AwarenessAggregator(weight_gesture=0.6)
    feed(agg, 1, AWAY_HEAD, 0.0, 1.0, 30)
    before = agg.get(1)
    assert agg.add_event(1, AwarenessEvent(1.0, SOURCE_GESTURE))
    after = agg.get(1)
    assert after.value == pytest.approx(before.value + 0.6 * (1.0 - before.value))
    assert after.confidence == pytest.approx(before.confidence + 0.6 * (1.0 - before.confidence))
    assert (after.evidence_source, after.evidence_age_s) == (SOURCE_GESTURE, 0.0)


def test_reaction_is_weaker_than_gesture():
    gesture, reaction = AwarenessAggregator(), AwarenessAggregator()
    for agg, source in ((gesture, SOURCE_GESTURE), (reaction, SOURCE_REACTION)):
        agg.observe(1, 0.0, AWAY_HEAD)
        agg.add_event(1, AwarenessEvent(0.0, source))
    assert 0.5 < reaction.get(1).value < gesture.get(1).value


def test_event_restarts_the_forgetting_hold():
    agg = AwarenessAggregator(forget_delay_s=4.0)
    agg.observe(1, 0.0, AWAY_IRIS)
    agg.add_event(1, AwarenessEvent(0.0, SOURCE_GESTURE))
    raised = agg.get(1).value
    assert feed(agg, 1, AWAY_IRIS, 0.0, 4.0, 30).value == pytest.approx(raised)
    assert feed(agg, 1, AWAY_IRIS, 4.0, 8.0, 30).value < raised


def test_retroactive_event_equals_event_applied_at_the_time():
    # Reference: the reaction is known the moment it starts (t = 2.0).
    ref = AwarenessAggregator()
    feed(ref, 1, AWAY_HEAD, 0.0, 2.0, 30)
    ref.add_event(1, AwarenessEvent(2.0, SOURCE_REACTION))
    feed(ref, 1, AWAY_HEAD, 2.0 + 1 / 30, 3.0, 30)
    # Real case: only recognised at t = 3.0, stamped with its start.
    agg = AwarenessAggregator()
    feed(agg, 1, AWAY_HEAD, 0.0, 3.0, 30)
    agg.add_event(1, AwarenessEvent(2.0, SOURCE_REACTION))
    assert agg.get(1).value == pytest.approx(ref.get(1).value)
    assert agg.get(1).confidence == pytest.approx(ref.get(1).confidence)
    assert agg.get(1).evidence_age_s == pytest.approx(1.0)
    t = 3.0 + 1 / 30
    after, ref_after = agg.observe(1, t, AWAY_HEAD), ref.observe(1, t, AWAY_HEAD)
    assert (after.value, after.confidence) == (pytest.approx(ref_after.value), pytest.approx(ref_after.confidence))


def test_event_older_than_history_is_clamped_not_lost():
    agg = AwarenessAggregator(merge_history_s=1.0)
    feed(agg, 1, AWAY_HEAD, 0.0, 10.0, 30)
    before = agg.get(1).value
    assert agg.add_event(1, AwarenessEvent(2.0, SOURCE_REACTION))
    est = agg.get(1)
    assert est.value > before
    assert 0.0 < est.evidence_age_s <= 1.0 + 1 / 30


def test_event_on_unknown_track_or_unknown_source():
    agg = AwarenessAggregator()
    assert not agg.add_event(5, AwarenessEvent(0.0, SOURCE_GESTURE))
    agg.observe(1, 0.0, None)
    with pytest.raises(ValueError):
        agg.add_event(1, AwarenessEvent(0.0, SOURCE_HEAD))


def test_event_weight_zero_is_off():
    agg = AwarenessAggregator(weight_reaction=0.0)
    agg.observe(1, 0.0, AWAY_HEAD)
    agg.add_event(1, AwarenessEvent(0.0, SOURCE_REACTION))
    est = agg.get(1)
    assert (est.value, est.evidence_source) == (0.5, "")


# --- AW-15: source of and time since the last evidence ---


def test_last_evidence_source_and_age():
    agg = AwarenessAggregator()
    assert (agg.observe(1, 0.0, AWAY_HEAD).evidence_source, agg.get(1).evidence_age_s) == ("", -1.0)
    agg.observe(1, 1.0, SEES_HEAD)
    agg.observe(1, 1.5, SEES_IRIS)
    est = feed(agg, 1, None, 2.0, 5.0, 10)  # lost: the age keeps growing
    assert est.evidence_source == SOURCE_IRIS
    assert est.evidence_age_s == pytest.approx(3.5)
    agg.add_event(1, AwarenessEvent(5.0, SOURCE_GESTURE))
    assert (agg.get(1).evidence_source, agg.get(1).evidence_age_s) == (SOURCE_GESTURE, 0.0)
    agg.observe(1, 6.0, AWAY_IRIS)  # "not looking" isn't evidence of awareness: kept
    assert (agg.get(1).evidence_source, agg.get(1).evidence_age_s) == (SOURCE_GESTURE, 1.0)


# --- merges carry the new evidence (AW-7 with AW-12/13) ---


def test_merge_carries_events_and_prior():
    ref = AwarenessAggregator()
    feed(ref, 1, SEES_HEAD, 0.0, 1.0, 30)
    feed(ref, 1, None, 1.0 + 1 / 30, 3.0 - 1 / 30, 30)
    feed(ref, 1, AWAY_HEAD, 3.0, 4.0, 30, prior=True)
    ref.add_event(1, AwarenessEvent(3.5, SOURCE_REACTION))
    feed(ref, 1, AWAY_HEAD, 4.0 + 1 / 30, 4.5, 30, prior=True)
    ref.add_event(1, AwarenessEvent(4.5, SOURCE_GESTURE))

    agg = AwarenessAggregator()
    feed(agg, 1, SEES_HEAD, 0.0, 1.0, 30)
    feed(agg, 1, None, 1.0 + 1 / 30, 3.0 - 1 / 30, 30)
    for i in range(round(1.5 * 30) + 1):
        t = 3.0 + i / 30
        agg.observe(1, t, None)
        agg.observe(2, t, AWAY_HEAD, True)
        if i == 30:
            agg.add_event(2, AwarenessEvent(3.5, SOURCE_REACTION))  # recognised late, retroactive
    agg.add_event(2, AwarenessEvent(4.5, SOURCE_GESTURE))
    assert agg.merge(2, 1)
    merged, expected = agg.get(1), ref.get(1)
    assert merged.value == pytest.approx(expected.value)
    assert merged.confidence == pytest.approx(expected.confidence)
    assert (merged.evidence_source, merged.evidence_age_s) == (SOURCE_GESTURE, pytest.approx(0.0))


# --- adapters for the new inputs ---


def _det(**overrides):
    fields = dict(
        track_id=3, state="ACTIVE", head_pose_valid=True, distance_method="shoulder_width", distance_m=1.2,
        bearing_deg=0.0, gaze_source="head", sees_robot=False, theta_to_robot_deg=20.0,
        keypoints=[SimpleNamespace(x=float(i), y=float(2 * i), confidence=0.9) for i in range(17)],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


MOVING = RobotMotion(0.0, 0.0, 0.0, 0.3, 0.0)
STOPPED = RobotMotion(0.0, 0.0, 0.0, 0.05, 0.0)


def test_proximity_prior_needs_close_moving_robot_and_real_distance():
    assert proximity_prior(_det(), MOVING, 1.5, 0.1)
    assert not proximity_prior(_det(), None, 1.5, 0.1)  # no odometry: off, not guessed
    assert not proximity_prior(_det(), STOPPED, 1.5, 0.1)
    assert not proximity_prior(_det(distance_m=1.6), MOVING, 1.5, 0.1)
    assert not proximity_prior(_det(distance_m=0.0), MOVING, 1.5, 0.1)
    assert not proximity_prior(_det(state="LOST_KALMAN"), MOVING, 1.5, 0.1)
    assert not proximity_prior(_det(distance_method="none"), MOVING, 1.5, 0.1)
    assert not proximity_prior(_det(gaze_source=""), MOVING, 1.5, 0.1)


def test_person_position_robot_frame():
    x, y = person_position_robot(_det(distance_m=2.0, bearing_deg=30.0))  # image right = robot's right
    assert (x, y) == (pytest.approx(2.0 * math.cos(math.radians(30))), pytest.approx(-1.0))
    x, y = person_position_robot(_det(distance_m=2.0, bearing_deg=0.0), camera_yaw_deg=90.0)
    assert (x, y) == (pytest.approx(0.0, abs=1e-12), pytest.approx(2.0))
    assert person_position_robot(_det(), distance_methods=("ground_plane",)) is None  # shoulder_width not trusted
    assert person_position_robot(_det(distance_method="ground_plane"), distance_methods=("ground_plane",))
    assert person_position_robot(_det(distance_m=0.0)) is None
    assert person_position_robot(_det(state="LOST_GALLERY")) is None


def test_gesture_inputs():
    kps, theta = gesture_inputs(_det())
    assert len(kps) == 17 and kps[3] == (3.0, 6.0, pytest.approx(0.9)) and theta == 20.0
    assert gesture_inputs(_det(head_pose_valid=False)) == (None, None)
    assert gesture_inputs(_det(distance_m=0.0)) == (None, None)
