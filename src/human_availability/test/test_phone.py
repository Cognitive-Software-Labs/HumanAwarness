import pytest

from human_availability.phone import (
    PHONE_AT_EAR,
    PHONE_IN_HAND,
    CueTimer,
    PhoneDetector,
    phone_at_ear_frame,
    phone_in_hand_frame,
)

# A standing person facing the camera, image coordinates (y down), shoulder width 100 px.
BASE = {
    0: (300, 100), 1: (290, 92), 2: (310, 92), 3: (275, 100), 4: (325, 100),  # nose, eyes, ears
    5: (250, 180), 6: (350, 180),  # shoulders
    7: (240, 260), 8: (360, 260),  # elbows
    9: (235, 340), 10: (365, 340),  # wrists, hands hanging down at the sides
    11: (265, 320), 12: (335, 320),  # hips
    13: (265, 440), 14: (335, 440), 15: (265, 560), 16: (335, 560),
}


def person(moved=None):
    pts = dict(BASE)
    pts.update(moved or {})
    return [(*pts[i], 0.9) for i in range(17)]


def hidden(kps, *indices):
    return [(x, y, 0.0 if i in indices else c) for i, (x, y, c) in enumerate(kps)]


def test_hand_at_the_ear_is_phone_at_ear():
    assert phone_at_ear_frame(person({10: (335, 110)}))  # right hand at the right ear
    assert phone_at_ear_frame(person({9: (265, 118)}))  # left hand at the left ear
    assert phone_at_ear_frame(person()) is False  # hands down


def test_raised_wave_is_not_phone_at_ear():
    assert phone_at_ear_frame(person({10: (420, 60)})) is False  # hand well clear of the head
    assert phone_at_ear_frame(person({10: (330, 200)})) is False  # near the ear sideways but below the shoulder


def test_phone_at_ear_without_hands_or_shoulders_is_unknown():
    assert phone_at_ear_frame(hidden(person(), 9, 10)) is None
    assert phone_at_ear_frame(hidden(person({10: (335, 110)}), 5)) is None


def test_phone_at_ear_falls_back_to_the_nose_without_ears():
    assert phone_at_ear_frame(hidden(person({10: (335, 110)}), 3, 4))
    assert phone_at_ear_frame(hidden(person({10: (335, 110)}), 0, 3, 4)) is None  # no face at all


# A real call, frontal: wrist under the right ear at cheek/jaw height, elbow
# down in front of the chest, forearm close to vertical.
CALL = {10: (330, 135), 8: (345, 215)}


def test_real_call_pose_is_phone_at_ear():
    assert phone_at_ear_frame(person(CALL))
    assert phone_at_ear_frame(person({9: (268, 135), 7: (255, 215)}))  # left hand, mirrored
    assert phone_at_ear_frame(person({**CALL, 8: (380, 230)}))  # elbow out to the side


def test_stretch_and_hand_behind_head_are_not_phone_at_ear():
    # elbow raised far above the shoulder, hand behind / above the head
    assert phone_at_ear_frame(person({8: (380, 90), 10: (330, 70)})) is False
    # elbow raised, wrist at ear height: elbow too high, forearm level
    assert phone_at_ear_frame(person({8: (390, 120), 10: (335, 100)})) is False
    # hand at the back of the neck, wrist level with the ear, elbow at shoulder height
    assert phone_at_ear_frame(person({8: (365, 175), 10: (332, 100)})) is False
    # both hands on top of the head
    assert phone_at_ear_frame(person({7: (230, 80), 9: (285, 40), 8: (370, 80), 10: (315, 40)})) is False


def test_hand_on_chin_mouth_or_glasses_is_not_phone_at_ear():
    assert phone_at_ear_frame(person({10: (302, 145), 8: (330, 250)})) is False  # chin rest
    assert phone_at_ear_frame(person({10: (305, 92), 8: (335, 200)})) is False  # at the eyes / glasses


def test_both_hands_at_the_face_is_not_phone_at_ear():
    # hands over the mouth / face (laughing): each wrist alone would sit where a phone's would
    assert phone_at_ear_frame(person({**CALL, 9: (270, 135), 7: (255, 215)})) is False


def test_fist_raised_beside_the_head_is_not_phone_at_ear():
    # elbow down and forearm vertical like a call, but the wrist is out in the air beside the head
    assert phone_at_ear_frame(person({10: (370, 140), 8: (380, 240)})) is False


def test_arm_over_someone_s_shoulder_is_not_phone_at_ear():
    assert phone_at_ear_frame(person({8: (400, 140), 10: (335, 120)})) is False


def test_seen_from_behind_hidden_hands_at_the_shoulders_are_not_phone_at_ear():
    # head bent forward over a desk (ears low), wrists guessed just above the shoulders, out by the arms
    back = hidden(person({3: (285, 120), 4: (315, 120), 9: (255, 172), 10: (345, 172),
                          7: (230, 230), 8: (370, 230)}), 0, 1, 2)
    assert phone_at_ear_frame(back) is False


# Side-on, facing +x: nose ahead of the one visible (right) ear, narrow shoulders.
SIDE_ON = {0: (330, 100), 4: (300, 100), 5: (295, 180), 6: (305, 180)}


def test_side_on_call_vs_hand_behind_the_head():
    call = hidden(person({**SIDE_ON, 10: (305, 135), 8: (335, 210)}), 1, 2, 3)
    assert phone_at_ear_frame(call)
    behind = hidden(person({**SIDE_ON, 10: (285, 105), 8: (255, 170)}), 1, 2, 3)  # elbow behind the back
    assert phone_at_ear_frame(behind) is False


def test_hand_at_the_ear_on_an_unseen_arm_is_unknown():
    assert phone_at_ear_frame(hidden(person(CALL), 8)) is None  # elbow hidden: can't check the arm
    assert phone_at_ear_frame(hidden(person(), 8)) is False  # elbow hidden, but the wrist is down at the hip


def test_phone_in_hand_needs_hands_in_front_and_head_down():
    texting = person({9: (290, 280), 10: (310, 285)})
    assert phone_in_hand_frame(texting, -35.0)
    assert phone_in_hand_frame(texting, 0.0) is False  # head up: holding something, not using it
    assert phone_in_hand_frame(person(), -35.0) is False  # head down, hands at the sides
    assert phone_in_hand_frame(person({7: (240, 300), 9: (295, 330)}), -35.0)  # in the lap, elbow bent
    assert phone_in_hand_frame(person({7: (250, 270), 9: (262, 300)}), -35.0)  # forearm toward the camera
    assert phone_in_hand_frame(texting, None) is None  # no head pose
    assert phone_in_hand_frame(hidden(texting, 9, 10), -35.0) is None  # hands hidden


def test_side_on_person_uses_the_torso_for_scale():
    # shoulders 20 px apart in the image (turned side-on), torso 140 px: scale ~108 px
    side_on = person({5: (295, 180), 6: (315, 180), 10: (330, 112)})
    assert phone_at_ear_frame(side_on)


def test_timer_needs_the_cue_held_and_tolerates_short_gaps():
    timer = CueTimer(min_s=1.0, max_gap_s=0.5)
    assert not timer.update(0.0, True)
    assert not timer.update(0.4, True)
    assert not timer.update(0.6, None)  # a frame that can't tell: no reset, no extension
    assert not timer.update(0.8, True)
    assert timer.update(1.0, True)  # held 1.0 s
    assert timer.update(1.3, False)  # one frame without it, within the gap
    assert not timer.update(1.6, False)  # 0.6 s since the last sighting: off
    assert not timer.update(1.7, True)  # a new run starts from scratch


def test_detector_holds_phone_in_hand_after_a_second():
    detector = PhoneDetector()
    texting = person({9: (290, 280), 10: (310, 285)})
    out = [detector.update(1, i * 0.1, texting, -35.0) for i in range(15)]
    assert out[5] == ()
    assert out[-1] == (PHONE_IN_HAND,)
    assert detector.update(1, 2.2, person(), 0.0) == ()  # head up, hands down, 0.8 s later: off


def test_phone_box_shortens_the_hold_but_never_vetoes():
    detector = PhoneDetector()
    call = person(CALL)
    out = [detector.update(1, i * 0.1, call, 0.0, phone_seen=(i == 2)) for i in range(8)]
    assert out[4] == ()
    assert out[-1] == (PHONE_AT_EAR,)  # 0.7 s, confirmed by a box once
    out = [detector.update(2, i * 0.1, call, 0.0, phone_seen=False) for i in range(20)]
    assert out[10] == () and out[-1] == (PHONE_AT_EAR,)  # no box: the usual 1.5 s, not vetoed
    out = [detector.update(3, i * 0.1, person(), 0.0, phone_seen=True) for i in range(20)]
    assert out[-1] == ()  # a box without the pose is not a call


def test_brief_scratch_is_not_a_call():
    detector = PhoneDetector()
    at_ear = person(CALL)
    out = [detector.update(1, i * 0.1, at_ear, 0.0) for i in range(10)]  # 0.9 s
    assert PHONE_AT_EAR not in out[-1]
    out = [detector.update(2, i * 0.1, at_ear, 0.0) for i in range(20)]  # 1.9 s
    assert out[-1] == (PHONE_AT_EAR,)


def test_merge_and_prune():
    detector = PhoneDetector()
    texting = person({9: (290, 280), 10: (310, 285)})
    for i in range(12):
        detector.update(5, i * 0.1, texting, -35.0)
    detector.merge(5, 2)
    assert detector.update(2, 1.2, texting, -35.0) == (PHONE_IN_HAND,)
    detector.prune({7})
    assert detector.update(2, 1.3, texting, -35.0) == ()


@pytest.mark.parametrize("pitch", [-19.0, -20.0])
def test_head_down_threshold(pitch):
    texting = person({9: (290, 280), 10: (310, 285)})
    assert phone_in_hand_frame(texting, pitch) is (pitch <= -20.0)


def test_side_on_far_arm_at_the_face_is_unknown():
    # right ear seen, left (far) ear hidden: a left hand at the face could be at the hidden ear
    far = hidden(person({**SIDE_ON, 9: (305, 135), 7: (335, 210)}), 1, 2, 3)
    assert phone_at_ear_frame(far) is None
    # ...unless that far wrist is only a low-confidence guess: then just the hands seen count
    guess = [(x, y, 0.5) if i == 9 else (x, y, c) for i, (x, y, c) in enumerate(far)]
    assert phone_at_ear_frame(guess) is False


def test_seen_from_behind_wrist_guessed_on_the_shoulder_is_not_phone_at_ear():
    back = hidden(person({3: (275, 125), 4: (325, 125), 10: (338, 170), 8: (360, 240)}), 0, 1, 2, 9)
    assert phone_at_ear_frame(back) is False


def test_head_turned_away_one_ear_no_nose_still_judged():
    away = hidden(person({4: (325, 100), **CALL}), 0, 1, 2, 3)
    assert phone_at_ear_frame(away)
