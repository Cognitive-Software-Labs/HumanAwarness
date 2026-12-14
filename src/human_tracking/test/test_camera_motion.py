"""Camera-motion compensation (G5): the camera's rotation, not the person,
moves the boxes; the tracker should keep one ID through a fast turn."""

import math

import numpy as np
import pytest

from human_head_pose.camera_model import EQUIDISTANT, CameraIntrinsics, intrinsics_from_hfov
from human_tracking.camera_motion import PixelWarp, rotation_angle_deg, rotation_delta, rotation_from_quaternion
from human_tracking.tracker import Detection, Tracker

PINHOLE = intrinsics_from_hfov(1280, 720, 70.0)
FISHEYE = CameraIntrinsics(380.0, 380.0, 640.0, 360.0, EQUIDISTANT, (0.03, -0.01, 0.0, 0.0), width=1280, height=720)


def yaw(deg: float) -> np.ndarray:
    """World-from-camera rotation for a camera panned by `deg` about its own
    y axis (optical frame: x right, y down, z forward); + = turning right."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def pixel_of(direction_world: np.ndarray, world_from_camera: np.ndarray, intr) -> np.ndarray:
    return intr.project((world_from_camera.T @ direction_world)[None])[0]


def test_quaternion_and_angle():
    half = math.radians(10.0) / 2
    r = rotation_from_quaternion(0.0, math.sin(half), 0.0, math.cos(half))
    assert np.allclose(r, yaw(10.0))
    assert rotation_angle_deg(rotation_delta(yaw(0.0), yaw(10.0))) == pytest.approx(10.0)


@pytest.mark.parametrize("intr", [PINHOLE, FISHEYE], ids=["pinhole", "fisheye"])
def test_static_point_follows_the_rotation(intr):
    direction = np.array([0.3, 0.1, 1.0])
    before, after = yaw(0.0), yaw(12.0)
    warp = PixelWarp(rotation_delta(before, after), intr)
    moved = warp.points([pixel_of(direction, before, intr)])[0]
    assert moved == pytest.approx(pixel_of(direction, after, intr), abs=1e-6)
    # turning right moves the scene left
    assert moved[0] < pixel_of(direction, before, intr)[0]


def test_box_keeps_its_size_near_the_centre_and_drops_behind_the_camera():
    warp = PixelWarp(rotation_delta(yaw(0.0), yaw(5.0)), PINHOLE)
    x1, y1, x2, y2 = warp.bbox((600.0, 200.0, 680.0, 520.0))
    assert x2 - x1 == pytest.approx(80.0, rel=0.02)
    assert y2 - y1 == pytest.approx(320.0, rel=0.02)
    assert PixelWarp(rotation_delta(yaw(0.0), yaw(180.0)), PINHOLE).bbox((600.0, 200.0, 680.0, 520.0)) is None


def _det(center_u: float) -> Detection:
    box = (center_u - 40.0, 200.0, center_u + 40.0, 520.0)
    kps = [(center_u, 200.0 + 320.0 * (i + 0.5) / 17.0, 0.9) for i in range(17)]
    return Detection(bbox_xyxy=box, confidence=0.9, keypoints=kps, embedding=None)


@pytest.mark.parametrize("compensate", [True, False])
def test_fast_turn_keeps_the_person_only_with_compensation(compensate):
    """A person standing still while the robot turns 60 deg/s at 10 fps:
    the box jumps ~100 px a frame, more than its 80 px width. Without
    compensation the track is lost and no new one ever confirms."""
    tracker = Tracker()
    person = np.array([0.0, 0.0, 1.0])
    previous = None
    active_per_frame = []
    for i in range(12):
        camera = yaw(-15.0 + 6.0 * max(0, i - 4))  # still for 5 frames, then turning
        u = pixel_of(person, camera, PINHOLE)[0]
        warp = None
        if compensate and previous is not None:
            warp = PixelWarp(rotation_delta(previous, camera), PINHOLE)
        previous = camera
        published = tracker.update([_det(u)], 1280.0 * 720.0, 0.1, (1280, 720), camera_motion=warp)
        active_per_frame.append({t.track_id for t in published if t.state == "ACTIVE"})
    first_id = active_per_frame[2]
    assert len(first_id) == 1
    turning = active_per_frame[5:]
    if compensate:
        assert all(ids == first_id for ids in turning)
    else:
        assert all(not ids for ids in turning)
