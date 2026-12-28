import pytest

from human_availability.hurry import IN_HURRY, HurryDetector, HurryParams, hurry_frame, hurry_threshold_mps


def test_threshold_from_the_walking_norm_and_place_type():
    params = HurryParams(walking_norm_mps=1.3, hurry_ratio=1.4, place_walking_norms={"station": 1.5})
    assert hurry_threshold_mps(params) == pytest.approx(1.82)
    assert hurry_threshold_mps(params, "station") == pytest.approx(2.1)
    assert hurry_threshold_mps(params, "unknown place") == pytest.approx(1.82)  # falls back to the default


def test_frame_needs_the_lower_bound_above_the_threshold():
    assert hurry_frame(2.3, 0.1)  # 2.3 - 0.2 >= 1.82
    assert hurry_frame(2.0, 0.1) is False  # 2.0 - 0.2 < 1.82: could be a brisk walk plus noise
    assert hurry_frame(1.2, 0.05) is False  # normal walking
    assert hurry_frame(None, None) is None  # no valid speed
    assert hurry_frame(2.0, None)  # no standard error given: the estimate itself


def test_detector_holds_for_two_seconds():
    detector = HurryDetector()
    out = [detector.update(1, i * 0.1, 2.4, 0.1) for i in range(25)]
    assert out[15] == ()  # 1.5 s
    assert out[-1] == (IN_HURRY,)  # 2.4 s
    assert detector.update(1, 2.5, 1.3, 0.1) == (IN_HURRY,)  # one slow frame, within the gap
    assert detector.update(1, 3.1, 1.3, 0.1) == ()  # slow for 0.6 s: over


def test_unknown_speed_never_extends_a_run():
    detector = HurryDetector()
    for i in range(10):
        detector.update(1, i * 0.1, 2.4, 0.1)
    assert detector.update(1, 2.5, None, None) == ()  # 1.6 s with no speed: the run is gone


def test_merge_prune_reset():
    detector = HurryDetector()
    for i in range(25):
        detector.update(4, i * 0.1, 2.4, 0.1)
    detector.merge(4, 1)
    assert detector.update(1, 2.5, 2.4, 0.1) == (IN_HURRY,)
    detector.prune({9})
    assert detector.update(1, 2.6, 2.4, 0.1) == ()
    detector.reset()
