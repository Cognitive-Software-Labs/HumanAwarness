from types import SimpleNamespace

from human_availability.adapters import (
    STAMP_ADVANCE,
    STAMP_REORDERED,
    STAMP_RESTART,
    classify_stamp,
    head_pitch_deg,
    keypoints,
)


def det(**kw):
    fields = dict(state="ACTIVE", head_pose_valid=True, head_pitch_deg=-30.0,
                  keypoints=[SimpleNamespace(x=1.0, y=2.0, confidence=0.9)])
    fields.update(kw)
    return SimpleNamespace(**fields)


def test_only_active_tracks_are_evidence():
    assert keypoints(det()) == [(1.0, 2.0, 0.9)]
    assert keypoints(det(state="LOST_KALMAN")) is None
    assert head_pitch_deg(det()) == -30.0
    assert head_pitch_deg(det(head_pose_valid=False)) is None
    assert head_pitch_deg(det(state="LOST_GALLERY")) is None


def test_stamp_order():
    assert classify_stamp(1.0, None) == STAMP_ADVANCE
    assert classify_stamp(2.0, 1.0) == STAMP_ADVANCE
    assert classify_stamp(0.9, 1.0) == STAMP_REORDERED
    assert classify_stamp(0.0, 5.0) == STAMP_RESTART
