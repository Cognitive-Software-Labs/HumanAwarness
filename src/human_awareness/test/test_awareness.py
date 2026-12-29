import math
from types import SimpleNamespace

import pytest

from human_awareness.adapters import (
    STAMP_ADVANCE,
    STAMP_REORDERED,
    STAMP_RESTART,
    classify_stamp,
    person_detection_to_cue,
)
from human_awareness.awareness import SOURCE_HEAD, SOURCE_IRIS, AwarenessAggregator, AwarenessCue

SEES_HEAD = AwarenessCue(True, SOURCE_HEAD, clear=True)
SEES_IRIS = AwarenessCue(True, SOURCE_IRIS, clear=True)
AWAY_HEAD = AwarenessCue(False, SOURCE_HEAD)
IN_VIEW = AwarenessCue(True, SOURCE_HEAD)
AWAY_IRIS = AwarenessCue(False, SOURCE_IRIS)


def feed(agg, track_id, cue, t_start, t_end, fps):
    """One `observe` per frame at t_start, t_start + 1/fps, ... t_end (inclusive)."""
    n = round((t_end - t_start) * fps)
    est = None
    for i in range(n + 1):
        est = agg.observe(track_id, t_start + i / fps, cue)
    return est


def test_new_track_starts_unknown():
    est = AwarenessAggregator().observe(1, 10.0, SEES_HEAD)
    assert (est.value, est.confidence) == (0.5, 0.0)


def test_missing_cues_stay_unknown():
    agg = AwarenessAggregator()
    est = feed(agg, 1, None, 0.0, 30.0, fps=30)
    assert est.value == pytest.approx(0.5)
    assert est.confidence == 0.0


def test_looking_rises_with_head_time_constant():
    agg = AwarenessAggregator(rise_time_s=0.5, weight_head=0.5)
    est = feed(agg, 1, SEES_HEAD, 0.0, 1.0, fps=30)
    # 1 s of head-only evidence at rate 0.5 / 0.5 s = one time constant.
    assert est.value == pytest.approx(1.0 - 0.5 * math.exp(-1.0))
    assert est.confidence == pytest.approx(1.0 - math.exp(-0.5 * 1.0 / 2.0))


def test_iris_counts_more_than_head():
    head, iris = AwarenessAggregator(), AwarenessAggregator()
    assert feed(iris, 1, SEES_IRIS, 0.0, 0.5, 30).value > feed(head, 1, SEES_HEAD, 0.0, 0.5, 30).value
    head_away = feed(head, 2, AWAY_HEAD, 0.0, 200.0, 30)
    iris_away = feed(iris, 2, AWAY_IRIS, 0.0, 200.0, 30)
    # Watching someone not look: iris settles near 0, head pose only halfway to the prior.
    assert iris_away.value == pytest.approx(0.0, abs=0.01)
    assert head_away.value == pytest.approx(0.25, abs=0.01)
    assert iris_away.confidence > head_away.confidence


def test_one_frame_flicker_barely_moves_it():
    agg = AwarenessAggregator()
    before = feed(agg, 1, AWAY_HEAD, 0.0, 10.0, 30)
    agg.observe(1, 10.0 + 1 / 30, SEES_HEAD)
    peak = max(agg.observe(1, 10.0 + i / 30, AWAY_HEAD).value for i in range(2, 30))
    assert peak - before.value < 0.03


def test_fades_over_tau_after_looking():
    agg = AwarenessAggregator(tau_s=8.0, forget_delay_s=0.0)
    feed(agg, 1, SEES_HEAD, 0.0, 3.0, 30)
    start = agg.observe(1, 3.0 + 1 / 30, AWAY_HEAD)  # the held SEES cue ends here
    end = feed(agg, 1, AWAY_HEAD, 3.0 + 1 / 30, 11.0 + 1 / 30, 30)
    assert end.value - 0.25 == pytest.approx((start.value - 0.25) * math.exp(-1.0))
    assert end.value < start.value


def test_unseen_person_relaxes_to_unknown_not_to_zero():
    agg = AwarenessAggregator(tau_s=8.0, forget_delay_s=0.0, cue_max_age_s=0.5)
    feed(agg, 1, SEES_HEAD, 0.0, 3.0, 30)
    held = agg.observe(1, 3.5, None)  # last cue still holds for 0.5 s
    later = agg.observe(1, 11.5, None)
    assert later.value - 0.5 == pytest.approx((held.value - 0.5) * math.exp(-1.0))
    assert later.confidence == pytest.approx(held.confidence * math.exp(-1.0))
    assert feed(agg, 1, None, 11.5, 200.0, 1).value == pytest.approx(0.5, abs=1e-6)


def test_cue_counts_for_at_most_cue_max_age():
    agg = AwarenessAggregator(tau_s=8.0, forget_delay_s=0.0, cue_max_age_s=0.5, rise_time_s=0.5, weight_head=0.5)
    agg.observe(1, 0.0, SEES_HEAD)
    est = agg.observe(1, 2.0, None)
    after_hold = 1.0 - 0.5 * math.exp(-0.5 * 0.5 / 0.5)
    assert est.value == pytest.approx(0.5 + (after_hold - 0.5) * math.exp(-1.5 / 8.0))


def test_same_result_at_any_frame_rate():
    def run(fps):
        agg = AwarenessAggregator(forget_delay_s=1.5)  # short, so the fade after it is exercised too
        feed(agg, 1, SEES_HEAD, 0.0, 2.0, fps)
        feed(agg, 1, AWAY_HEAD, 2.1, 5.0, fps)
        feed(agg, 1, None, 5.1, 9.0, fps)
        return feed(agg, 1, SEES_IRIS, 9.1, 10.0, fps)

    reference = run(10)
    for fps in (30, 60):
        est = run(fps)
        assert est.value == pytest.approx(reference.value, abs=1e-9)
        assert est.confidence == pytest.approx(reference.confidence, abs=1e-9)


def test_no_forgetting_until_forget_delay_after_last_sighting():
    agg = AwarenessAggregator(tau_s=20.0, forget_delay_s=4.0, cue_max_age_s=0.5)
    feed(agg, 1, SEES_HEAD, 0.0, 3.0, 30)
    seen = agg.observe(1, 3.5, AWAY_IRIS)  # SEES held until 3.5: last sighting
    held = feed(agg, 1, AWAY_IRIS, 3.5, 7.5, 30)  # even a clear iris "not looking" doesn't erase it yet
    assert held.value == pytest.approx(seen.value)
    later = feed(agg, 1, AWAY_IRIS, 7.5, 27.5, 30)  # then fades toward 0 over tau
    assert later.value == pytest.approx(seen.value * math.exp(-1.0))


def test_forget_delay_also_holds_while_out_of_view():
    agg = AwarenessAggregator(tau_s=20.0, forget_delay_s=4.0, cue_max_age_s=0.5)
    feed(agg, 1, SEES_HEAD, 0.0, 3.0, 30)
    seen = agg.observe(1, 3.5, None)
    held = agg.observe(1, 7.5, None)
    assert held.value == pytest.approx(seen.value)
    assert held.confidence < seen.confidence  # confidence still fades: nobody is observing them
    later = agg.observe(1, 27.5, None)
    assert later.value - 0.5 == pytest.approx((seen.value - 0.5) * math.exp(-1.0))


def test_no_hold_for_someone_never_seen_looking():
    agg = AwarenessAggregator(tau_s=20.0, forget_delay_s=4.0)
    est = feed(agg, 1, AWAY_IRIS, 0.0, 4.0, 30)
    assert est.value == pytest.approx(0.5 * math.exp(-4.0 / 20.0), rel=1e-3)


def test_state_survives_lost_and_resumes():
    agg = AwarenessAggregator(tau_s=8.0, forget_delay_s=0.0)
    peak = feed(agg, 7, SEES_HEAD, 0.0, 2.0, 30)
    lost = feed(agg, 7, None, 2.0 + 1 / 30, 5.0, 30)  # LOST_KALMAN/LOST_GALLERY: published, no cue
    agg.prune({7})
    assert agg.get(7) == lost
    assert 0.5 < lost.value < peak.value
    assert 0.0 < lost.confidence < peak.confidence
    back = feed(agg, 7, SEES_HEAD, 5.0 + 1 / 30, 5.5, 30)
    assert back.value > lost.value


def test_prune_forgets_tracks_no_longer_published():
    agg = AwarenessAggregator()
    feed(agg, 1, SEES_HEAD, 0.0, 2.0, 30)
    feed(agg, 2, SEES_HEAD, 0.0, 2.0, 30)
    agg.prune({2})
    assert agg.get(1) is None
    est = agg.observe(1, 3.0, SEES_HEAD)
    assert (est.value, est.confidence) == (0.5, 0.0)
    assert agg.get(2).value > 0.5


def test_out_of_order_stamp_changes_nothing():
    agg = AwarenessAggregator()
    now = feed(agg, 1, SEES_HEAD, 0.0, 1.0, 30)
    assert agg.observe(1, 0.5, AWAY_IRIS) == now
    assert agg.observe(1, 1.0 + 1 / 30, SEES_HEAD).value > now.value  # the stale AWAY cue wasn't recorded


def test_unknown_source_rejected():
    with pytest.raises(ValueError):
        AwarenessAggregator().observe(1, 0.0, AwarenessCue(True, "body"))


@pytest.mark.parametrize(
    "kwargs",
    [{"tau_s": 0.0}, {"forget_delay_s": -1.0}, {"cue_max_age_s": 0.0}, {"rise_time_s": -1.0}, {"weight_head": 0.0}, {"weight_iris": 1.5},
     {"init_value": 1.2}],
)
def test_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        AwarenessAggregator(**kwargs)


def _det(**overrides):
    fields = dict(
        track_id=3, state="ACTIVE", head_pose_valid=True, distance_method="shoulder_width",
        gaze_source="head", sees_robot=True, direct_contact=True,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_adapter_builds_cue_from_a_fresh_decision():
    assert person_detection_to_cue(_det()) == SEES_HEAD
    assert person_detection_to_cue(_det(gaze_source="iris", sees_robot=False)) == AWAY_IRIS


@pytest.mark.parametrize(
    "overrides",
    [{"state": "LOST_KALMAN"}, {"state": "LOST_GALLERY"}, {"head_pose_valid": False}, {"distance_method": "none"},
     {"distance_method": ""}, {"gaze_source": ""}],
)
def test_adapter_treats_anything_else_as_unknown(overrides):
    assert person_detection_to_cue(_det(**overrides)) is None


@pytest.mark.parametrize(
    "stamp_s, newest_s, expected",
    [
        (5.0, None, STAMP_ADVANCE),  # first message
        (5.0, 5.0, STAMP_ADVANCE),  # same instant again
        (5.1, 5.0, STAMP_ADVANCE),
        (4.99, 5.0, STAMP_REORDERED),  # a few ms out of order: skip, don't reset
        (4.0, 5.0, STAMP_REORDERED),  # exactly restart_jump_s back is still a reorder
        (3.9, 5.0, STAMP_RESTART),
        (0.5, 600.0, STAMP_RESTART),  # a looping bag starting over
    ],
)
def test_classify_stamp(stamp_s, newest_s, expected):
    assert classify_stamp(stamp_s, newest_s, restart_jump_s=1.0) == expected


# --- merges (requirement AW-7): a young track folded into an older identity ---


def test_merge_equals_one_continuous_identity():
    # Reference: one track seen at 0-2 s, lost 2-6 s, sees the robot 6-7.5 s.
    ref = AwarenessAggregator()
    feed(ref, 1, SEES_HEAD, 0.0, 2.0, 30)
    feed(ref, 1, None, 2.0 + 1 / 30, 6.0 - 1 / 30, 30)
    expected = feed(ref, 1, SEES_HEAD, 6.0, 7.5, 30)

    # Same person, but the tracker gave the 6-7.5 s stretch a new id (2)
    # while id 1 stayed published as LOST, then reconciled 2 back into 1.
    agg = AwarenessAggregator()
    feed(agg, 1, SEES_HEAD, 0.0, 2.0, 30)
    feed(agg, 1, None, 2.0 + 1 / 30, 6.0 - 1 / 30, 30)
    for i in range(round(1.5 * 30) + 1):
        t = 6.0 + i / 30
        agg.observe(1, t, None)
        agg.observe(2, t, SEES_HEAD)
    assert agg.merge(2, 1)
    merged = agg.get(1)
    assert merged.value == pytest.approx(expected.value)
    assert merged.confidence == pytest.approx(expected.confidence)
    assert agg.get(2) is None
    # The merged state carries on exactly like the reference afterwards.
    t_next = 7.5 + 1 / 30
    assert agg.observe(1, t_next, AWAY_HEAD).value == pytest.approx(ref.observe(1, t_next, AWAY_HEAD).value)


def test_merge_keeps_evidence_that_pruning_would_lose():
    agg = AwarenessAggregator()
    feed(agg, 1, None, 0.0, 1.0, 30)
    for i in range(31):
        agg.observe(1, 1.0 + i / 30, None)
        agg.observe(2, 1.0 + i / 30, SEES_HEAD)
    young_value = agg.get(2).value
    assert young_value > 0.75
    agg.merge(2, 1)
    assert agg.get(1).value == pytest.approx(young_value)


def test_merge_is_one_shot_and_ignores_unknown_ids():
    agg = AwarenessAggregator()
    feed(agg, 1, SEES_HEAD, 0.0, 1.0, 30)
    feed(agg, 2, SEES_HEAD, 0.5, 1.0, 30)
    assert agg.merge(2, 1)
    after = agg.get(1)
    assert not agg.merge(2, 1)  # human_tracking keeps listing the merge every message
    assert not agg.merge(99, 1)
    assert not agg.merge(1, 1)
    assert agg.get(1) == after


def test_merge_into_unknown_survivor_moves_state():
    agg = AwarenessAggregator()
    young = feed(agg, 2, SEES_HEAD, 0.0, 1.0, 30)
    assert agg.merge(2, 7)
    assert agg.get(7) == young
    assert agg.get(2) is None


def test_merge_uses_only_merge_history_s_of_an_old_young_track():
    # A "young" track older than the history window: only its last
    # merge_history_s are replayed, the rest of its evidence is lost.
    agg = AwarenessAggregator(merge_history_s=1.0)
    feed(agg, 1, None, 0.0, 0.5, 30)
    feed(agg, 2, SEES_HEAD, 0.5, 3.0, 30)
    young_value = agg.get(2).value
    feed(agg, 1, None, 0.5 + 1 / 30, 3.0, 30)
    agg.merge(2, 1)
    merged = agg.get(1).value
    assert 0.5 < merged < young_value


def test_history_is_bounded():
    agg = AwarenessAggregator(merge_history_s=1.0)
    feed(agg, 1, SEES_HEAD, 0.0, 60.0, 30)
    assert len(agg._history[1]) <= 32


def test_prune_and_reset_drop_history():
    agg = AwarenessAggregator()
    feed(agg, 1, SEES_HEAD, 0.0, 1.0, 30)
    feed(agg, 2, SEES_HEAD, 0.0, 1.0, 30)
    agg.prune({1})
    assert set(agg._history) == {1}
    agg.reset()
    assert agg._history == {}


# --- robot only in view (no clear look) ------------------------------------------------------


def _hold(agg, cue, seconds, start=0.0, fps=30):
    for i in range(int(seconds * fps) + 1):
        est = agg.observe(1, start + i / fps, cue)
    return est


def test_in_view_rises_slowly_and_never_past_its_ceiling():
    agg = AwarenessAggregator(view_rise_time_s=10.0, view_max_value=0.7)
    assert _hold(agg, IN_VIEW, 1.0).value == pytest.approx(0.7 - 0.2 * math.exp(-0.1))
    assert _hold(AwarenessAggregator(), IN_VIEW, 5.0).value < 0.6
    assert _hold(AwarenessAggregator(), IN_VIEW, 300.0).value == pytest.approx(0.7, abs=1e-6)


def test_clear_look_is_far_faster_than_in_view():
    clear, view = _hold(AwarenessAggregator(), SEES_HEAD, 1.0), _hold(AwarenessAggregator(), IN_VIEW, 1.0)
    assert clear.value - 0.5 > 10 * (view.value - 0.5)


def test_in_view_after_a_clear_look_holds_the_value():
    agg = AwarenessAggregator()
    high = _hold(agg, SEES_HEAD, 3.0).value
    assert high > 0.9
    assert _hold(agg, IN_VIEW, 60.0, start=3.1).value == pytest.approx(high, abs=0.02)


@pytest.mark.parametrize("sees, contact, clear", [(True, True, True), (True, False, False), (False, True, False)])
def test_direct_contact_makes_the_cue_clear(sees, contact, clear):
    assert person_detection_to_cue(_det(sees_robot=sees, direct_contact=contact)).clear is clear
