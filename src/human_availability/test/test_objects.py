import pytest

from human_availability.objects import CELL_PHONE, DetectedObject, ObjectDetector, StampedBuffer, objects_near_person


def person(left_wrist=(235, 340), right_wrist=(365, 340), conf=0.9):
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[9] = (*left_wrist, conf)
    kps[10] = (*right_wrist, conf)
    return kps


PHONE_IN_RIGHT_HAND = DetectedObject(CELL_PHONE, 0.6, (355.0, 300.0, 385.0, 335.0))  # just above the wrist
FAR_PHONE = DetectedObject(CELL_PHONE, 0.8, (600.0, 100.0, 630.0, 140.0))
BAG = DetectedObject("handbag", 0.7, (340.0, 330.0, 400.0, 400.0))


def test_objects_near_the_hands():
    near = objects_near_person([PHONE_IN_RIGHT_HAND, FAR_PHONE, BAG], person(), scale=100.0)
    assert near == [PHONE_IN_RIGHT_HAND, BAG]
    assert objects_near_person([PHONE_IN_RIGHT_HAND, FAR_PHONE, BAG], person(), 100.0, class_name=CELL_PHONE) == [
        PHONE_IN_RIGHT_HAND
    ]


def test_reach_is_in_body_units():
    # the box's nearest edge is 5 px from the wrist: in reach at any sensible scale
    assert objects_near_person([PHONE_IN_RIGHT_HAND], person(), scale=20.0) == [PHONE_IN_RIGHT_HAND]
    # 80 px from the wrist: in reach for a big (close) person, not for a small (far) one
    box = DetectedObject(CELL_PHONE, 0.5, (445.0, 330.0, 470.0, 350.0))
    assert objects_near_person([box], person(), scale=250.0) == [box]
    assert objects_near_person([box], person(), scale=100.0) == []


def test_no_wrists_seen_is_unknown():
    assert objects_near_person([PHONE_IN_RIGHT_HAND], person(conf=0.1), scale=100.0) is None
    assert objects_near_person([], person(), scale=100.0) == []


def test_detector_never_downloads_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        ObjectDetector(str(tmp_path / "yolo26n.pt"))
    with pytest.raises(FileNotFoundError):
        ObjectDetector("")


def test_stamped_buffer_matches_exact_stamps_and_drops_older():
    buf = StampedBuffer(3)
    for stamp in (10, 20, 30, 40):  # 10 falls out
        buf.add(stamp, f"img{stamp}")
    assert buf.pop_match(10) is None
    assert buf.pop_match(25) is None  # no image with that stamp
    assert buf.pop_match(30) == "img30"
    assert buf.pop_match(20) is None  # dropped with the match
    assert buf.newest() == "img40"
