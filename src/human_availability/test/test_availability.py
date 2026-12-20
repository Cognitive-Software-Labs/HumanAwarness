import math

import pytest

from human_availability.availability import AvailabilityAggregator

WEIGHTS = {"phone_at_ear": 0.5, "phone_in_hand": 0.7}


def run(agg, track_id, factors, t0, t1, dt=0.1):
    est = None
    t = t0
    while t <= t1 + 1e-9:
        est = agg.observe(track_id, t, factors)
        t += dt
    return est


def test_new_person_starts_unknown():
    agg = AvailabilityAggregator(WEIGHTS)
    est = agg.observe(1, 0.0, ())
    assert est.value == 0.5 and est.confidence == 0.0


def test_phone_in_hand_lowers_it_over_about_tau():
    agg = AvailabilityAggregator(WEIGHTS, tau_s=4.0)
    est = run(agg, 1, ("phone_in_hand",), 0.0, 4.0)
    target = 0.3
    assert est.value == pytest.approx(target + (0.5 - target) * math.exp(-1.0), abs=1e-6)
    assert est.factors == ("phone_in_hand",) and est.confidence > 0.8
    est = run(agg, 1, ("phone_in_hand",), 4.1, 30.0)
    assert est.value == pytest.approx(target, abs=1e-3)


def test_no_factor_rises_to_free_value_not_one():
    est = run(AvailabilityAggregator(WEIGHTS), 1, (), 0.0, 40.0)
    assert est.value == pytest.approx(0.8, abs=1e-3)


def test_factors_add_up_and_clip():
    agg = AvailabilityAggregator(WEIGHTS)
    assert agg.target(("phone_at_ear", "phone_in_hand")) == 0.0
    assert agg.target(("phone_at_ear",)) == 0.5
    assert agg.target(("unknown_factor",)) == 1.0  # an unweighted factor lowers nothing


def test_unobservable_drifts_back_to_unknown_never_to_free():
    agg = AvailabilityAggregator(WEIGHTS, unknown_tau_s=20.0)
    run(agg, 1, ("phone_in_hand",), 0.0, 20.0)
    low = agg.get(1)
    est = run(agg, 1, None, 20.1, 40.0)
    assert low.value < est.value < 0.5
    assert est.confidence < low.confidence * 0.5
    assert est.factors == ()


def test_merge_keeps_the_better_backed_state():
    agg = AvailabilityAggregator(WEIGHTS)
    run(agg, 7, ("phone_in_hand",), 0.0, 10.0)
    agg.observe(2, 10.0, ())  # just re-identified, no observation yet
    assert agg.merge(7, 2)
    assert agg.get(2).factors == ("phone_in_hand",) and agg.get(2).value < 0.4
    assert not agg.merge(99, 2)


def test_prune_and_reset():
    agg = AvailabilityAggregator(WEIGHTS)
    agg.observe(1, 0.0, ())
    agg.observe(2, 0.0, ())
    agg.prune({2})
    assert agg.get(1).confidence == 0.0 and agg.get(1).value == 0.5
    agg.reset()
    assert agg.get(2).value == 0.5


def test_time_going_backwards_changes_nothing():
    agg = AvailabilityAggregator(WEIGHTS)
    run(agg, 1, ("phone_in_hand",), 0.0, 2.0)
    before = agg.get(1)
    after = agg.observe(1, 1.0, ("phone_in_hand",))
    assert after.value == pytest.approx(before.value)
