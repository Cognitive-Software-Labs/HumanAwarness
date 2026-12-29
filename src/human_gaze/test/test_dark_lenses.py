"""Sunglasses hide the eyes, so MediaPipe's iris there is a guess and must
never confirm a clear look (`mediapipe_gate`, dark_lens_max_ratio)."""

from types import SimpleNamespace

import numpy as np
import pytest

from human_gaze import mediapipe_gate as gate_module

SIZE = 200
SKIN = 180


def _face(eye_px=20.0):
    """478 landmarks: open eyes with centred irises, under-eye and cheek points in place."""
    points = [(100.0, 100.0)] * 478

    def put(indices, x, y):
        for i in indices:
            points[i] = (x, y)

    for ear, iris, cx in ((gate_module._RIGHT_EYE_EAR, 468, 60.0), (gate_module._LEFT_EYE_EAR, 473, 140.0)):
        outer, up1, up2, inner, low1, low2 = ear
        put([outer], cx - eye_px / 2, 80.0)
        put([inner], cx + eye_px / 2, 80.0)
        put([up1, up2], cx, 80.0 - eye_px / 5)
        put([low1, low2], cx, 80.0 + eye_px / 5)
        put([iris], cx, 80.0)
    for eye, cheek, cx in zip(gate_module._UNDER_EYES, gate_module._CHEEKS, (60.0, 140.0)):
        put(eye, cx, 95.0)
        put(cheek, cx, 140.0)
    return [SimpleNamespace(x=x / SIZE, y=y / SIZE) for x, y in points]


def _image(right=SKIN, left=SKIN, right_cheek=SKIN, left_cheek=SKIN):
    img = np.full((SIZE, SIZE, 3), SKIN, np.uint8)
    img[:120, :100], img[:120, 100:] = right, left
    img[120:, :100], img[120:, 100:] = right_cheek, left_cheek
    return img


@pytest.fixture
def make_gate(monkeypatch):
    def make(eye_px=20.0, **kwargs):
        landmarker = SimpleNamespace(detect=lambda image: SimpleNamespace(face_landmarks=[_face(eye_px)]))
        monkeypatch.setattr(gate_module, "_ensure_model", lambda path: "unused")
        monkeypatch.setattr(gate_module.mp_vision.FaceLandmarker, "create_from_options", lambda options: landmarker)
        monkeypatch.setattr(gate_module.mp_vision, "FaceLandmarkerOptions", lambda **kwargs: None)
        return gate_module.MediaPipeGate(**kwargs)

    return make


@pytest.mark.parametrize(
    "image, hidden",
    [
        (_image(), False),
        (_image(right=120, left=120), False),  # shadowed eyes or clear glasses: ratio 0.67
        (_image(right=50, left=50), True),
        (_image(right=50, left=200), True),  # mirrored lenses, one side reflecting something bright
        (_image(right=50, right_cheek=60), False),  # half the face in shadow, eye and cheek alike
    ],
)
def test_dark_lenses_hide_the_eyes(make_gate, image, hidden):
    result = make_gate().process(image)
    assert result.passed is not hidden
    assert (result.reason == "eyes hidden (dark lenses)") is hidden
    assert (result.iris_horiz_pos is None) is hidden  # a guessed iris is not evidence either way


def test_zero_disables_the_check(make_gate):
    assert make_gate(dark_lens_max_ratio=0.0).process(_image(right=0, left=0)).passed


def test_eyes_too_small_is_still_reported_as_such(make_gate):
    assert make_gate(eye_px=8.0).process(_image(right=50, left=50)).reason == "eyes too small"
