import math

import pytest

from human_availability.conversation import (
    IN_CONVERSATION,
    ConversationDetector,
    ConversationParams,
    Person,
    conversation_frame,
    engaged,
    person_from_view,
)


def facing(x, y, tx, ty):
    """A person at (x, y) facing the point (tx, ty)."""
    return Person(x, y, math.atan2(ty - y, tx - x))


def test_person_from_view_conventions():
    ahead = person_from_view(2.0, 0.0, 0.0)  # straight ahead, facing the camera
    assert (ahead.x, ahead.y) == pytest.approx((2.0, 0.0))
    assert math.degrees(ahead.facing_rad) % 360 == pytest.approx(180.0)
    right = person_from_view(2.0, 30.0, 0.0)  # bearing + = image right = robot -y
    assert right.y < 0
    turned = person_from_view(2.0, 0.0, 90.0)  # yaw + = turned toward image left = robot +y
    assert math.cos(turned.facing_rad) == pytest.approx(0.0, abs=1e-9)
    assert math.sin(turned.facing_rad) == pytest.approx(1.0)


def test_two_people_facing_each_other_from_the_camera_view():
    # A on the image right facing image left, B on the image left facing image right, 1 m apart
    a = person_from_view(3.0, 10.0, 80.0)
    b = person_from_view(3.0, -10.0, -80.0)
    assert engaged(a, b)


def test_pair_needs_mutual_facing_and_closeness():
    a, b = facing(2, 0, 2, 1), facing(2, 1, 2, 0)
    assert engaged(a, b)
    assert not engaged(a, facing(2, 1, 5, 1))  # B looks away
    assert not engaged(facing(2, 0, 2, 3), facing(2, 3, 2, 0))  # 3 m apart
    assert engaged(Person(2, 0, math.radians(90 + 55)), facing(2, 1, 2, 0))  # 55° off: within 60
    assert not engaged(Person(2, 0, math.radians(90 + 65)), facing(2, 1, 2, 0))


def test_circle_of_four_all_engaged():
    centre = (3.0, 0.0)
    people = {i: facing(3 + 0.8 * math.cos(a), 0.8 * math.sin(a), *centre)
              for i, a in enumerate(math.radians(d) for d in (0, 90, 180, 270))}
    assert conversation_frame(people) == {0: True, 1: True, 2: True, 3: True}


def test_side_by_side_walkers_are_not_a_conversation():
    people = {1: facing(2, 0, 10, 0), 2: facing(2, 0.6, 10, 0.6)}
    assert conversation_frame(people) == {1: False, 2: False}


def test_unknown_people_and_alone():
    people = {1: facing(2, 0, 2, 1), 2: None, 3: facing(8, 8, 2, 0)}
    assert conversation_frame(people) == {1: False, 2: None, 3: False}


def test_detector_holds_and_tolerates_a_glance_away():
    detector = ConversationDetector(ConversationParams(conversation_min_s=2.0, max_gap_s=1.0))
    talking = {1: facing(2, 0, 2, 1), 2: facing(2, 1, 2, 0)}
    glance = {1: facing(2, 0, 5, 0), 2: facing(2, 1, 2, 0)}
    out = [detector.update(i * 0.1, talking) for i in range(21)]
    assert out[10][1] == () and out[-1] == {1: (IN_CONVERSATION,), 2: (IN_CONVERSATION,)}
    assert detector.update(2.5, glance)[1] == (IN_CONVERSATION,)  # 0.5 s glance away
    assert detector.update(3.2, glance)[1] == ()  # over 1 s: over


def test_merge_prune_reset():
    detector = ConversationDetector()
    talking = {5: facing(2, 0, 2, 1), 2: facing(2, 1, 2, 0)}
    for i in range(21):
        detector.update(i * 0.1, talking)
    detector.merge(5, 1)
    assert detector.update(2.1, {1: talking[5], 2: talking[2]})[1] == (IN_CONVERSATION,)
    detector.prune({2})
    detector.reset()
    assert detector.update(2.2, talking)[2] == ()
