from collections import namedtuple

import pytest

from human_availability.carry import (
    CARRYING,
    PUSHING_CART,
    CarryDetector,
    carrying_frame,
    object_carry_frame,
    pushing_cart_frame,
)
from human_availability.phone import PhoneDetector

# A standing person facing the camera, image coordinates (y down): shoulders
# 100 px apart, torso 140 px, so one body unit = 0.77 * 140 = 107.8 px.
FRONT = {
    0: (300, 100), 1: (290, 92), 2: (310, 92), 3: (275, 100), 4: (325, 100),  # nose, eyes, ears
    5: (250, 180), 6: (350, 180),  # shoulders
    7: (240, 260), 8: (360, 260),  # elbows
    9: (235, 340), 10: (365, 340),  # wrists, hands hanging down at the sides
    11: (265, 320), 12: (335, 320),  # hips
    13: (265, 440), 14: (335, 440), 15: (265, 560), 16: (335, 560),
}

# The same person side-on, facing image-right: shoulders overlap, nose ahead.
SIDE = {
    0: (330, 100), 1: (325, 92), 2: (325, 92), 3: (305, 100), 4: (305, 100),
    5: (295, 180), 6: (305, 180),
    7: (298, 260), 8: (302, 260),
    9: (300, 340), 10: (302, 340),  # arms hanging
    11: (298, 320), 12: (302, 320),
    13: (300, 440), 14: (300, 440), 15: (300, 560), 16: (300, 560),
}


PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))


def person(moved=None, base=FRONT, facing=True):
    """Points as drawn above. Facing the camera, the person's left side is on
    the image's right, so COCO's left/right indices swap."""
    pts = dict(base)
    pts.update(moved or {})
    if base is FRONT and facing:
        for a, b in PAIRS:
            pts[a], pts[b] = pts[b], pts[a]
    return [(*pts[i], 0.9) for i in range(17)]


def side(moved=None):
    return person(moved, SIDE)


def hidden(kps, *indices):
    return [(x, y, 0.0 if i in indices else c) for i, (x, y, c) in enumerate(kps)]


# Facing the camera: upper arms hanging, forearms toward the camera (short
# in the image), wrists 80 px apart at waist height.
BOX = person({7: (245, 260), 8: (355, 260), 9: (260, 262), 10: (340, 262)})
# Side-on: elbows bent, both wrists ahead of the torso at waist height.
SIDE_BOX = side({7: (315, 262), 8: (317, 260), 9: (385, 250), 10: (380, 255)})
# Side-on: arms straight, reaching forward and down to a handle at hip height.
SIDE_PUSH = side({7: (345, 235), 8: (342, 238), 9: (390, 290), 10: (388, 295)})


def test_box_held_in_front_is_carrying():
    assert carrying_frame(BOX, 0.0, 1.0)
    assert carrying_frame(BOX, None, 1.0)  # head pose not needed


def test_ordinary_arm_poses_facing_the_camera_are_not_carrying():
    assert carrying_frame(person(), 0.0, 1.0) is False  # hands at the sides
    assert carrying_frame(person({9: (295, 290), 10: (305, 290)}), 0.0, 1.0) is False  # hands clasped in front
    crossed = person({7: (245, 250), 8: (355, 250), 9: (340, 240), 10: (260, 240)})
    assert carrying_frame(crossed, 0.0, 1.0) is False  # each wrist on the other side
    akimbo = person({7: (190, 250), 8: (410, 250), 9: (262, 290), 10: (338, 290)})
    assert carrying_frame(akimbo, 0.0, 1.0) is False  # elbows far out
    pockets = person({7: (235, 265), 8: (365, 265), 9: (262, 325), 10: (338, 325)})
    assert carrying_frame(pockets, 0.0, 1.0) is False  # wrists at the hip line


def test_turned_away_is_unknown():
    # the same pose seen from behind: hands in front would be hidden, wrists on the back are guesses
    back = person({7: (245, 260), 8: (355, 260), 9: (260, 262), 10: (340, 262)}, facing=False)
    assert carrying_frame(hidden(back, 0, 1, 2), 0.0, 1.0) is None
    assert carrying_frame(back, 0.0, 1.0) is None  # left shoulder on the image's left = back view


def test_seated_is_not_carrying():
    seated_legs = {13: (265, 345), 14: (335, 345), 15: (262, 450), 16: (338, 450)}  # thighs toward the camera
    on_lap = person({7: (245, 260), 8: (355, 260), 9: (260, 290), 10: (340, 290), **seated_legs})
    assert carrying_frame(on_lap, 0.0, 1.0) is False
    assert carrying_frame(hidden(BOX, 15, 16), 0.0, 1.0) is None  # legs not seen: can't tell
    assert pushing_cart_frame(side({13: (330, 330), 14: (330, 330), 15: (330, 440), 16: (330, 440),
                                    7: (345, 235), 8: (342, 238), 9: (390, 290), 10: (388, 295)}), 1.1) is False


def test_carrying_needs_both_arms_and_the_hips():
    assert carrying_frame(hidden(BOX, 10), 0.0, 1.0) is None
    assert carrying_frame(hidden(BOX, 8), 0.0, 1.0) is None
    assert carrying_frame(hidden(BOX, 11, 12), 0.0, 1.0) is None
    assert carrying_frame(hidden(BOX, 5), 0.0, 1.0) is None


def test_carrying_pose_standing_still_is_unknown():
    # hands on a desk, a bottle being opened, a lap: look the same when nobody walks
    assert carrying_frame(BOX, 0.0, 0.1) is None
    assert carrying_frame(BOX, 0.0, None) is None  # no velocity yet
    assert carrying_frame(person(), 0.0, 0.0) is False  # a clear "no" stays a no
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, BOX, 0.0, 0.0) for i in range(16)]
    assert out[-1] == ()


def test_head_down_over_both_hands_is_left_to_the_phone_factor():
    assert carrying_frame(BOX, -35.0, 1.0) is None


def test_side_on_box_is_carrying_but_hands_behind_or_swinging_are_not():
    assert carrying_frame(SIDE_BOX, 0.0, 1.0)
    behind = side({7: (290, 260), 8: (288, 262), 9: (250, 250), 10: (255, 255)})
    assert carrying_frame(behind, 0.0, 1.0) is False  # wrists on the side away from the nose
    swing = side({7: (310, 255), 8: (290, 255), 9: (350, 270), 10: (250, 270)})  # bent, opposite sides
    assert carrying_frame(swing, 0.0, 1.0) is False
    assert carrying_frame(hidden(SIDE_BOX, 0), 0.0, 1.0) is None  # can't tell which way is ahead
    clasped = side({7: (305, 262), 8: (307, 260), 9: (350, 262), 10: (348, 264)})  # hands together at the belly
    assert carrying_frame(clasped, 0.0, 1.0) is False  # 0.45 units ahead: not out far enough for a load


def test_side_on_push_while_walking_is_pushing_cart():
    assert pushing_cart_frame(SIDE_PUSH, 1.1)
    assert carrying_frame(SIDE_PUSH, 0.0, 1.0) is False  # straight arms: not a load held in front
    assert pushing_cart_frame(SIDE_BOX, 1.1) is False  # bent arms, close in


def test_pushing_cart_without_walking_or_from_the_front_is_unknown():
    assert pushing_cart_frame(SIDE_PUSH, 0.1) is None  # standing: could be a railing
    assert pushing_cart_frame(SIDE_PUSH, None) is None  # no velocity yet
    assert pushing_cart_frame(BOX, 1.1) is None  # facing the camera: "ahead" is along the ray
    assert pushing_cart_frame(side(), 1.1) is False  # walking, arms hanging


def test_detector_holds_carrying_after_its_time():
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, BOX, 0.0, 1.0) for i in range(16)]
    assert out[10] == ()
    assert out[-1] == (CARRYING,)
    assert detector.update(1, 2.2, person(), 0.0, 1.0) == ()  # put down, 0.7 s later: off


def test_detector_pushing_cart():
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, SIDE_PUSH, 0.0, 1.1) for i in range(16)]
    assert out[-1] == (PUSHING_CART,)
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, SIDE_PUSH, 0.0, 0.0) for i in range(16)]
    assert out[-1] == ()


def test_hands_moving_while_talking_are_not_a_held_object():
    wide = person({7: (245, 260), 8: (355, 260), 9: (240, 262), 10: (360, 262)})  # 1.1 units apart
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, BOX if i % 4 < 2 else wide, 0.0, 1.0) for i in range(30)]
    assert carrying_frame(wide, 0.0, 1.0)  # each frame alone looks like holding something
    assert CARRYING not in out[-1]
    steady = person({7: (245, 260), 8: (355, 260), 9: (256, 263), 10: (342, 261)})  # small jitter
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, BOX if i % 2 else steady, 0.0, 1.0) for i in range(16)]
    assert out[-1] == (CARRYING,)


Detected = namedtuple("Detected", "class_name confidence")


def test_objects_near_the_person():
    assert object_carry_frame([("suitcase", 0.8)])
    assert object_carry_frame([Detected("suitcase", 0.8)])
    assert object_carry_frame([("suitcase", 0.3)]) is False  # not confident
    assert object_carry_frame([("backpack", 0.9), ("handbag", 0.9)]) is False  # hands and eyes free
    assert object_carry_frame([]) is False
    assert object_carry_frame(None) is None  # no detector


def test_suitcase_counts_as_carrying_but_a_backpack_does_not():
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, person(), 0.0, 1.0, [("suitcase", 0.8)]) for i in range(16)]
    assert out[-1] == (CARRYING,)
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, person(), 0.0, 1.0, [("backpack", 0.9)]) for i in range(16)]
    assert out[-1] == ()
    detector = CarryDetector()
    out = [detector.update(1, i * 0.1, None, None, None, [("suitcase", 0.8)]) for i in range(16)]
    assert out[-1] == (CARRYING,)  # an object is evidence even without keypoints


def test_carrying_and_phone_in_hand_stay_distinct():
    texting = person({9: (290, 280), 10: (310, 285)})  # hands together, head down
    phones, carry = PhoneDetector(), CarryDetector()
    for i in range(16):
        phone_out = phones.update(1, i * 0.1, texting, -35.0)
        carry_out = carry.update(1, i * 0.1, texting, -35.0, 0.0)
    assert phone_out == ("phone_in_hand",)
    assert carry_out == ()
    assert carrying_frame(texting, 0.0, 1.0) is False  # even head up: hands too close for a load


def test_merge_prune_reset():
    detector = CarryDetector()
    for i in range(14):
        detector.update(5, i * 0.1, BOX, 0.0, 1.0)
    detector.merge(5, 2)
    assert detector.update(2, 1.5, BOX, 0.0, 1.0) == (CARRYING,)
    detector.prune({7})
    assert detector.update(2, 1.6, BOX, 0.0, 1.0) == ()
    for i in range(16):
        detector.update(3, i * 0.1, BOX, 0.0, 1.0)
    detector.reset()
    assert detector.update(3, 1.6, BOX, 0.0, 1.0) == ()


@pytest.mark.parametrize("gap_px,expected", [(60, False), (70, True)])
def test_min_wrist_gap(gap_px, expected):
    kps = person({7: (245, 260), 8: (355, 260), 9: (300 - gap_px / 2, 262), 10: (300 + gap_px / 2, 262)})
    assert carrying_frame(kps, 0.0, 1.0) is expected
