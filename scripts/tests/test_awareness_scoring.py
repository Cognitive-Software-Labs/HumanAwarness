"""AW-16 tooling: notice labels in _label_io and the awareness scoring in
score_predictions, on synthetic predictions (no video, no models).

    python3 -m pytest scripts/tests
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from _label_io import (  # noqa: E402
    NOTICE_NEVER,
    NOTICE_NOTICED,
    NOTICE_UNSURE,
    Labels,
    NoticeLabel,
    combine_notice,
    row_is_aware,
)
from score_predictions import (  # noqa: E402
    CORRECT_NEVER,
    DETECTED,
    EXCLUDED_UNSURE,
    FALSE_AWARE_EARLY,
    FALSE_AWARE_NEVER,
    MISSED,
    NOT_OBSERVED,
    score_awareness,
    score_awareness_person,
    summarize_awareness,
)

FPS = 10.0


def row(frame, track_id, value, confidence=1.0):
    return {"frame": frame, "timestamp_s": frame / FPS, "track_id": track_id, "bbox": [0, 0, 10, 10],
            "head_pose_valid": True, "is_looking": False,
            "awareness_value": value, "awareness_confidence": confidence}


def predictions(*tracks):
    """tracks: (track_id, first_frame, [value, ...]) or (..., [(value, conf), ...])."""
    by_frame = {}
    for track_id, first, values in tracks:
        for i, v in enumerate(values):
            value, conf = v if isinstance(v, tuple) else (v, 1.0)
            by_frame.setdefault(first + i, []).append(row(first + i, track_id, value, conf))
    return by_frame


def ramp(n_low, n_high, low=0.5, high=0.8):
    return [low] * n_low + [high] * n_high


def labels_for(by_frame, **notices):
    labels = Labels.load_or_init(Path("/nonexistent.labels.json"), by_frame, video="synthetic")
    for pid, notice in notices.items():
        status, frame = notice if isinstance(notice, tuple) else (notice, None)
        labels.set_notice(pid, status, frame)
    return labels


# --- row_is_aware --------------------------------------------------------

def test_row_is_aware_needs_value_and_confidence():
    assert row_is_aware(row(0, 1, 0.6, 0.3), 0.6, 0.3) is True
    assert row_is_aware(row(0, 1, 0.59, 1.0), 0.6, 0.3) is False
    assert row_is_aware(row(0, 1, 0.9, 0.29), 0.6, 0.3) is False
    assert row_is_aware({"frame": 0, "track_id": 1}, 0.6, 0.3) is None


# --- per-person outcomes -------------------------------------------------

def test_detected_latency_in_frames_and_seconds():
    by_frame = predictions((1, 0, ramp(15, 10)))  # aware from frame 15
    aw = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 10)))
    p = aw["people"]["P1"]
    assert p["outcome"] == DETECTED
    assert p["first_aware_frame"] == 15
    assert p["latency_frames"] == 5
    assert p["latency_s"] == pytest.approx(0.5)


def test_aware_before_noticed_moment_is_false_aware_with_ranges():
    by_frame = predictions((1, 0, [0.5] * 3 + [0.8] * 2 + [0.5] * 5 + [0.9] * 5))
    aw = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 12)))
    p = aw["people"]["P1"]
    assert p["outcome"] == FALSE_AWARE_EARLY
    assert p["latency_frames"] == -9
    assert p["false_aware_ranges"] == [[3, 4], [10, 11]]
    assert p["false_aware_frames"] == 4
    assert aw["summary"]["false_aware"] == 1


def test_early_tolerance_turns_a_slightly_early_crossing_into_detected():
    by_frame = predictions((1, 0, ramp(9, 10)))  # aware at frame 9, labeled 10 -> -0.1 s
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 10))
    assert score_awareness(by_frame, labels)["people"]["P1"]["outcome"] == FALSE_AWARE_EARLY
    lenient = score_awareness(by_frame, labels, early_tolerance_s=0.15)["people"]["P1"]
    assert lenient["outcome"] == DETECTED and lenient["latency_s"] == pytest.approx(-0.1)


def test_never_noticed_but_aware_is_false_aware():
    by_frame = predictions((1, 0, [0.5] * 5 + [0.7] * 3 + [0.4] * 5))
    p = score_awareness(by_frame, labels_for(by_frame, P1=NOTICE_NEVER))["people"]["P1"]
    assert p["outcome"] == FALSE_AWARE_NEVER
    assert p["false_aware_ranges"] == [[5, 7]]


def test_never_noticed_and_never_aware_is_correct():
    by_frame = predictions((1, 0, [0.5, 0.4, 0.3, 0.25]))
    p = score_awareness(by_frame, labels_for(by_frame, P1=NOTICE_NEVER))["people"]["P1"]
    assert p["outcome"] == CORRECT_NEVER and p["false_aware_frames"] == 0


def test_noticed_but_never_aware_is_missed():
    by_frame = predictions((1, 0, [0.5] * 20 + [0.58] * 10))
    p = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 5)))["people"]["P1"]
    assert p["outcome"] == MISSED
    assert p["max_awareness"] == pytest.approx(0.58)
    assert p["observed_after_notice_s"] == pytest.approx(2.4)


def test_low_confidence_keeps_a_high_value_from_counting():
    by_frame = predictions((1, 0, [(0.9, 0.1)] * 10 + [(0.9, 0.5)] * 5))
    aw = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 0)))
    assert aw["people"]["P1"]["first_aware_frame"] == 10
    aw = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 0)), min_confidence=0.0)
    assert aw["people"]["P1"]["first_aware_frame"] == 0


def test_threshold_is_configurable():
    by_frame = predictions((1, 0, [0.5] * 5 + [0.65] * 5 + [0.85] * 5))
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 2))
    assert score_awareness(by_frame, labels)["people"]["P1"]["first_aware_frame"] == 5
    assert score_awareness(by_frame, labels, threshold=0.8)["people"]["P1"]["first_aware_frame"] == 10


def test_unsure_is_excluded_and_unseen_people_are_not_observed():
    by_frame = predictions((1, 0, ramp(2, 5)), (2, 0, ramp(5, 1)))
    labels = labels_for(by_frame, P1=NOTICE_UNSURE, P9=(NOTICE_NOTICED, 3))
    aw = score_awareness(by_frame, labels)
    assert aw["people"]["P1"]["outcome"] == EXCLUDED_UNSURE
    assert aw["people"]["P9"]["outcome"] == NOT_OBSERVED
    assert aw["unlabeled_people"] == ["P2"]
    assert aw["summary"]["scored"] == 0


def test_noticed_after_the_person_left_is_not_observed():
    by_frame = predictions((1, 0, [0.5] * 5))
    p = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 20)))["people"]["P1"]
    assert p["outcome"] == NOT_OBSERVED


def test_rows_without_awareness_are_ignored():
    by_frame = predictions((1, 0, ramp(3, 3)))
    for rows in by_frame.values():
        for r in rows:
            r["awareness_value"] = None
    aw = score_awareness(by_frame, labels_for(by_frame, P1=(NOTICE_NOTICED, 1)))
    assert aw["has_awareness"] is False
    assert aw["people"]["P1"]["outcome"] == NOT_OBSERVED


def test_missing_timestamps_fall_back_to_frames():
    rows = [{"frame": f, "track_id": 1, "awareness_value": v, "awareness_confidence": 1.0}
            for f, v in enumerate(ramp(4, 3))]
    early = score_awareness_person(rows, NoticeLabel(NOTICE_NOTICED, 6), None, 0.6, 0.3)
    assert early["outcome"] == FALSE_AWARE_EARLY and early["latency_s"] is None
    late = score_awareness_person(rows, NoticeLabel(NOTICE_NOTICED, 2), None, 0.6, 0.3)
    assert late["outcome"] == DETECTED and late["latency_frames"] == 2


# --- identity: a person split across two track_ids -----------------------

def test_person_split_across_tracks_is_scored_as_one_person():
    # Track 1 never gets there; the tracker restarts them as track 2, which does.
    by_frame = predictions((1, 0, [0.5] * 10), (2, 12, [0.5] * 4 + [0.8] * 4))
    labels = labels_for(by_frame)
    labels.set_person_id(2, 12, "P1")
    labels.set_notice("P1", NOTICE_NOTICED, 5)
    p = score_awareness(by_frame, labels)["people"]["P1"]
    assert p["track_ids"] == [1, 2]
    assert p["outcome"] == DETECTED and p["first_aware_frame"] == 16 and p["latency_frames"] == 11


def test_false_merge_carries_awareness_into_the_next_person():
    # Track 1 is person A until frame 9, then person B (a false merge): the
    # awareness A built up shows as B being "aware" before B noticed.
    by_frame = predictions((1, 0, ramp(3, 12)))
    labels = labels_for(by_frame)
    labels.split_segment(1, 10, "B")
    labels.set_notice("P1", NOTICE_NOTICED, 2)
    labels.set_notice("B", NOTICE_NEVER)
    aw = score_awareness(by_frame, labels)
    assert aw["people"]["P1"]["outcome"] == DETECTED
    assert aw["people"]["B"]["outcome"] == FALSE_AWARE_NEVER
    assert aw["people"]["B"]["false_aware_ranges"] == [[10, 14]]


# --- summary -------------------------------------------------------------

def test_summary_counts_rates_and_latency():
    by_frame = predictions(
        (1, 0, ramp(10, 5)),                 # noticed @5 -> detected, +0.5 s
        (2, 0, ramp(13, 2)),                 # noticed @5 -> detected, +0.8 s
        (3, 0, ramp(2, 10)),                 # noticed @8 -> early false aware
        (4, 0, [0.5] * 15),                  # noticed @3 -> missed
        (5, 0, ramp(10, 2)),                 # never -> false aware
        (6, 0, [0.4] * 15),                  # never -> correct
        (7, 0, [0.5] * 3),                   # unsure
    )
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 5), P2=(NOTICE_NOTICED, 5), P3=(NOTICE_NOTICED, 8),
                        P4=(NOTICE_NOTICED, 3), P5=NOTICE_NEVER, P6=NOTICE_NEVER, P7=NOTICE_UNSURE)
    s = score_awareness(by_frame, labels)["summary"]
    assert s["counts"][DETECTED] == 2 and s["counts"][MISSED] == 1
    assert s["counts"][FALSE_AWARE_EARLY] == 1 and s["counts"][FALSE_AWARE_NEVER] == 1
    assert s["counts"][CORRECT_NEVER] == 1 and s["counts"][EXCLUDED_UNSURE] == 1
    assert s["scored"] == 6 and s["false_aware"] == 2
    assert s["false_aware_rate"] == pytest.approx(2 / 6)
    assert s["detection_rate"] == pytest.approx(2 / 4)
    assert s["latency_s"]["n"] == 2
    assert s["latency_s"]["mean"] == pytest.approx(0.65)
    assert s["latency_s"]["max"] == pytest.approx(0.8)


def test_summary_of_nothing():
    s = summarize_awareness([])
    assert s["scored"] == 0 and s["false_aware_rate"] is None and s["latency_s"] is None


# --- label file format -----------------------------------------------------

def test_notice_labels_round_trip(tmp_path):
    by_frame = predictions((1, 0, [0.5] * 5), (2, 0, [0.5] * 5))
    path = tmp_path / "clip.labels.json"
    labels = labels_for(by_frame)
    labels.set_gaze_label(1, 2, "looking")
    labels.set_notice("P1", NOTICE_NOTICED, 3, timestamp_s=0.3, stamp_ns=123)
    labels.set_notice("P2", NOTICE_NEVER, 4)  # frame dropped for non-"noticed"
    labels.save(path)
    raw = json.loads(path.read_text())
    assert raw["notice_labels"]["P1"] == {"status": "noticed", "frame": 3, "timestamp_s": 0.3, "stamp_ns": 123}
    assert raw["notice_labels"]["P2"]["frame"] is None
    again = Labels.load_or_init(path, by_frame, video="synthetic")
    assert again.notice_for("P1") == NoticeLabel(NOTICE_NOTICED, 3, 0.3, 123)
    assert again.gaze_label_for(1, 2) == "looking"


def test_old_label_files_without_notice_labels_still_load(tmp_path):
    path = tmp_path / "old.labels.json"
    path.write_text(json.dumps({
        "video": "v.mp4",
        "identity_segments": [{"track_id": 1, "start_frame": 0, "end_frame": 4, "person_id": "P1"}],
        "gaze_labels": {"1": [{"start_frame": 0, "end_frame": 4, "label": "looking"}]},
    }))
    labels = Labels.load_or_init(path, predictions((1, 0, [0.5] * 5)), video="v.mp4")
    assert labels.notice_labels == {} and labels.gaze_label_for(1, 3) == "looking"


def test_set_notice_validates():
    labels = Labels(video="v")
    with pytest.raises(ValueError):
        labels.set_notice("P1", NOTICE_NOTICED)
    with pytest.raises(ValueError):
        labels.set_notice("P1", "maybe", 3)
    assert labels.clear_notice("P1") is False
    labels.set_notice("P1", NOTICE_UNSURE)
    assert labels.clear_notice("P1") is True and labels.notice_for("P1") is None


def test_rename_moves_and_combines_notice_labels():
    by_frame = predictions((1, 0, [0.5] * 5), (2, 10, [0.5] * 5), (3, 20, [0.5] * 5))
    labels = labels_for(by_frame, P2=(NOTICE_NOTICED, 12), P1=NOTICE_NEVER, P3=(NOTICE_NOTICED, 21))
    labels.set_person_id(2, 12, "P1")  # P2 was really P1: noticed beats never
    assert "P2" not in labels.notice_labels
    assert labels.notice_for("P1") == NoticeLabel(NOTICE_NOTICED, 12)
    labels.set_person_id(3, 20, "Anna")  # plain rename: the label follows
    assert labels.notice_for("Anna") == NoticeLabel(NOTICE_NOTICED, 21)


def test_combine_notice_prefers_earliest_noticed_then_unsure_then_never():
    a, b = NoticeLabel(NOTICE_NOTICED, 30), NoticeLabel(NOTICE_NOTICED, 10)
    assert combine_notice(a, b) is b
    assert combine_notice(NoticeLabel(NOTICE_NEVER), NoticeLabel(NOTICE_UNSURE)).status == NOTICE_UNSURE


def test_split_moves_a_noticed_moment_after_the_split_to_the_new_person():
    by_frame = predictions((1, 0, [0.5] * 20))
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 15))
    labels.split_segment(1, 10, "B")
    assert labels.notice_for("B") == NoticeLabel(NOTICE_NOTICED, 15)
    assert labels.notice_for("P1") is None
    labels.set_notice("P1", NOTICE_NOTICED, 4)
    labels.split_segment(1, 7, "C")  # moment before the split stays
    assert labels.notice_for("P1").frame == 4 and labels.notice_for("C") is None


# --- CLI ---------------------------------------------------------------------

def test_cli_prints_false_aware_and_writes_csv_and_json(tmp_path):
    by_frame = predictions((1, 0, ramp(10, 5)), (2, 0, ramp(5, 5)))
    pred_path = tmp_path / "run.jsonl"
    pred_path.write_text("".join(json.dumps(r) + "\n" for f in sorted(by_frame) for r in by_frame[f]))
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 4), P2=NOTICE_NEVER)
    labels.save(tmp_path / "run.labels.json")
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "score_predictions.py"), str(pred_path),
         "--awareness-csv", str(tmp_path / "aw.csv"), "--report-json", str(tmp_path / "r.json")],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "!! FALSE AWARE: 1 of 2" in out
    assert "!! P2 [never]" in out and "P1 [noticed@4]" in out
    with open(tmp_path / "aw.csv") as f:
        rows = {r["person_id"]: r for r in csv.DictReader(f)}
    assert rows["P1"]["outcome"] == DETECTED and rows["P1"]["latency_frames"] == "6"
    assert rows["P2"]["outcome"] == FALSE_AWARE_NEVER and rows["P2"]["false_aware_ranges"] == "5-9"
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["run.jsonl"]["awareness"]["summary"]["false_aware"] == 1


# --- review tool helpers (no window) -------------------------------------

def test_review_tool_awareness_jumps_and_keys():
    pytest.importorskip("cv2")
    import label_review_tool as tool

    by_frame = predictions((1, 0, [0.5] * 5 + [0.8] * 5 + [0.5] * 5), (2, 0, [0.9] * 3))
    assert tool.find_next_awareness_crossing(by_frame, 1, 0, +1, 0.6, 0.3) == 5
    assert tool.find_next_awareness_crossing(by_frame, 1, 5, +1, 0.6, 0.3) == 10
    assert tool.find_next_awareness_crossing(by_frame, 1, 14, -1, 0.6, 0.3) == 10
    assert tool.find_next_awareness_crossing(by_frame, 1, 10, +1, 0.6, 0.3) is None
    assert tool.find_next_awareness_crossing(by_frame, 2, -1, +1, 0.6, 0.3) == 0  # aware from its first frame
    assert tool.letter_key(ord("U")) == ord("U")
    assert tool.letter_key(0xFF55) is None  # Page Up is not 'U'
    labels = labels_for(by_frame, P1=(NOTICE_NOTICED, 4), P2=NOTICE_NEVER)
    assert tool.notice_text(labels, "P1") == " | noticed@4"
    assert tool.notice_text(labels, "P2") == " | never noticed"
    assert tool.notice_text(labels, "P3") == ""
