import pytest

from human_awareness.gestures import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    GestureDetector,
    raised_hand,
)


def pose(**moved):
    """A frontal person, arms down, shoulder width 100 px; `moved` overrides
    keypoints by index name, e.g. left_wrist=(x, y, conf)."""
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[NOSE] = (200.0, 100.0, 0.9)
    kps[LEFT_SHOULDER] = (250.0, 160.0, 0.9)
    kps[RIGHT_SHOULDER] = (150.0, 160.0, 0.9)
    kps[LEFT_ELBOW] = (260.0, 230.0, 0.9)
    kps[RIGHT_ELBOW] = (140.0, 230.0, 0.9)
    kps[LEFT_WRIST] = (262.0, 300.0, 0.9)
    kps[RIGHT_WRIST] = (138.0, 300.0, 0.9)
    names = {"nose": NOSE, "left_shoulder": LEFT_SHOULDER, "right_shoulder": RIGHT_SHOULDER,
             "left_elbow": LEFT_ELBOW, "right_elbow": RIGHT_ELBOW, "left_wrist": LEFT_WRIST,
             "right_wrist": RIGHT_WRIST}
    for name, kp in moved.items():
        kps[names[name]] = kp
    return kps


# Left arm up beside the head, as in a wave or a raised palm.
WAVE = dict(left_elbow=(300.0, 130.0, 0.9), left_wrist=(310.0, 60.0, 0.9))


def test_raised_hand_beside_the_head():
    assert raised_hand(pose(**WAVE))
    assert raised_hand(pose(right_elbow=(100.0, 130.0, 0.9), right_wrist=(90.0, 60.0, 0.9)))
    assert raised_hand(pose(left_elbow=(255.0, 90.0, 0.9), left_wrist=(255.0, 10.0, 0.9)))  # straight up


@pytest.mark.parametrize(
    "moved",
    [
        {},  # arms down
        dict(left_elbow=(270.0, 200.0, 0.9), left_wrist=(270.0, 150.0, 0.9)),  # wrist barely above shoulder
        dict(left_elbow=(300.0, 40.0, 0.9), left_wrist=(310.0, 60.0, 0.9)),  # forearm pointing down
        dict(left_elbow=(270.0, 150.0, 0.9), left_wrist=(240.0, 110.0, 0.9)),  # hand at the ear: phone
        dict(left_elbow=(260.0, 120.0, 0.9), left_wrist=(210.0, 50.0, 0.9)),  # hand on the head
        dict(WAVE, left_wrist=(310.0, 60.0, 0.3)),  # wrist not confident
        dict(WAVE, nose=(200.0, 100.0, 0.2)),  # face not confident
        dict(WAVE, right_shoulder=(245.0, 160.0, 0.9)),  # shoulders 5 px apart: no scale
    ],
)
def test_not_a_gesture(moved):
    assert not raised_hand(pose(**moved))


def test_too_few_keypoints():
    assert not raised_hand(pose(**WAVE)[:11])


def run(detector, frames, track_id=1, fps=10.0, t0=0.0, theta=10.0):
    return [detector.update(track_id, t0 + i / fps, kps, theta) for i, kps in enumerate(frames)]


def test_confirmed_after_min_frames_once_per_run():
    det = GestureDetector(min_frames=3)
    out = run(det, [pose(**WAVE)] * 6)
    assert out == [None, None, 0.0, None, None, None]  # reports the run's first frame, once


def test_interrupted_run_restarts():
    det = GestureDetector(min_frames=3)
    frames = [pose(**WAVE), pose(**WAVE), pose(), pose(**WAVE), pose(**WAVE), pose(**WAVE)]
    assert run(det, frames) == [None, None, None, None, None, pytest.approx(0.3)]


def test_needs_facing_the_robot():
    det = GestureDetector(min_frames=3, max_theta_deg=45.0)
    assert run(det, [pose(**WAVE)] * 5, theta=60.0) == [None] * 5  # waving at someone else
    assert run(det, [pose(**WAVE)] * 5, track_id=2, theta=None) == [None] * 5  # angle unknown
    assert run(det, [None] * 5, track_id=3) == [None] * 5  # no keypoints (LOST)


def test_facing_lost_mid_run_restarts():
    det = GestureDetector(min_frames=3)
    out = [det.update(1, 0.0, pose(**WAVE), 10.0), det.update(1, 0.1, pose(**WAVE), 80.0),
           det.update(1, 0.2, pose(**WAVE), 10.0), det.update(1, 0.3, pose(**WAVE), 10.0)]
    assert out == [None, None, None, None]


def test_gap_restarts_and_duplicates_dont_count():
    det = GestureDetector(min_frames=3, max_gap_s=0.5)
    assert det.update(1, 0.0, pose(**WAVE), 10.0) is None
    assert det.update(1, 0.1, pose(**WAVE), 10.0) is None
    assert det.update(1, 0.1, pose(**WAVE), 10.0) is None  # same stamp again
    assert det.update(1, 0.9, pose(**WAVE), 10.0) is None  # 0.8 s gap: new run
    assert det.update(1, 1.0, pose(**WAVE), 10.0) is None
    assert det.update(1, 1.1, pose(**WAVE), 10.0) == pytest.approx(0.9)


def test_prune_and_reset():
    det = GestureDetector(min_frames=3)
    run(det, [pose(**WAVE)] * 2, track_id=1)
    run(det, [pose(**WAVE)] * 2, track_id=2)
    det.prune({2})
    assert det.update(1, 0.2, pose(**WAVE), 10.0) is None  # track 1 starts over
    assert det.update(2, 0.2, pose(**WAVE), 10.0) == 0.0
    det.reset()
    assert det._runs == {}
