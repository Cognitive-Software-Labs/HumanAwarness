"""Gaze geometry through a real lens model (AW-11): the distance tiers and
the angle to the robot stay right off-centre on a fisheye image, and the
camera_hfov_deg pinhole fallback gives exactly what it gave before."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from human_gaze import gaze_pipeline as gaze_pipeline_module
from human_gaze.camera_model import (
    intrinsics_from_camera_info,
    intrinsics_from_hfov,
    pixel_ray_camera_frame,
)
from human_gaze.distance_estimator import estimate_distance_m, ground_plane_distance_m
from human_head_pose.geometry import angle_between_deg

W, H, HFOV = 1280, 1080, 146.0
F = (W / 2.0) / math.radians(HFOV / 2.0)
D = (0.03, -0.008, 0.001, -0.0002)
FISHEYE = intrinsics_from_camera_info(
    SimpleNamespace(
        k=[F, 0.0, W / 2, 0.0, F, H / 2, 0.0, 0.0, 1.0], d=list(D), distortion_model="equidistant",
        p=[0.0] * 12, width=W, height=H,
    )
)


def project(point):
    """Analytic equidistant (Kannala-Brandt) projection of a 3D camera-frame point."""
    x, y, z = point
    theta = math.atan2(math.hypot(x, y), z)
    phi = math.atan2(y, x)
    theta_d = theta * (1 + D[0] * theta**2 + D[1] * theta**4 + D[2] * theta**6 + D[3] * theta**8)
    return W / 2 + F * theta_d * math.cos(phi), H / 2 + F * theta_d * math.sin(phi)


def person_keypoints(nose, shoulder_half_width=0.2):
    """COCO-17 with nose, eyes and both shoulders, shoulders level with each
    other at the nose's depth (so the shoulder-width tier's depth is exact)."""
    x, y, z = nose
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0] = (*project((x, y, z)), 0.9)
    kps[1] = (*project((x - 0.03, y - 0.03, z)), 0.9)
    kps[2] = (*project((x + 0.03, y - 0.03, z)), 0.9)
    kps[5] = (*project((x - shoulder_half_width, y + 0.25, z)), 0.9)
    kps[6] = (*project((x + shoulder_half_width, y + 0.25, z)), 0.9)
    return kps


def facing_keypoints(nose, shoulder_half_width=0.2):
    """Shoulders perpendicular to the line of sight to their midpoint (the
    person faces the camera), 0.25 m below the nose."""
    x, y, z = nose
    mid = np.array([x, y + 0.25, z])
    sideways = np.cross([0.0, 1.0, 0.0], mid)
    sideways /= np.linalg.norm(sideways)
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0] = (*project((x, y, z)), 0.9)
    kps[5] = (*project(mid - sideways * shoulder_half_width), 0.9)
    kps[6] = (*project(mid + sideways * shoulder_half_width), 0.9)
    return kps, float(np.linalg.norm(mid))


@pytest.mark.parametrize("nose", [(0.0, 0.0, 3.0), (2.5, 0.3, 3.0), (-4.0, -1.0, 2.0), (6.0, 1.5, 2.5)])
def test_shoulder_width_range_on_a_fisheye_image(nose):
    """A person facing the camera, up to ~70 deg off-axis: the range to the
    shoulders is exact. The old z = 1 plane span read it cos(theta) short,
    and a pinhole reading of the same pixels is far off."""
    kps, true_range = facing_keypoints(nose)
    distance_m, method = estimate_distance_m(kps, FISHEYE, 1.1, 0.0)
    assert method == "shoulder_width"
    assert distance_m == pytest.approx(true_range, rel=1e-6)
    if nose[0] > 2.0:
        pinhole_m, _ = estimate_distance_m(kps, intrinsics_from_hfov(W, H, HFOV), 1.1, 0.0)
        assert abs(pinhole_m - true_range) > 0.2 * true_range


@pytest.mark.parametrize("nose", [(2.5, 0.3, 3.0), (6.0, 1.5, 2.5)])
def test_shoulder_width_is_never_too_close(nose):
    """Shoulders parallel to the image plane (the person turned away from
    the camera): the range comes out too long, never too short - a smaller
    robot cone, not a false "aware"."""
    x, y, z = nose
    true_range = math.dist((0, 0, 0), (x, y + 0.25, z))
    distance_m, _ = estimate_distance_m(person_keypoints(nose), FISHEYE, 1.1, 0.0)
    assert true_range <= distance_m <= true_range * 3.5


@pytest.mark.parametrize("depth_m", [1.5, 3.0, 6.0])
def test_ground_plane_distance_on_a_fisheye_image(depth_m):
    camera_height_m = 1.1
    u, v = project((0.0, camera_height_m, depth_m))
    d = ground_plane_distance_m(v, FISHEYE, camera_height_m, 0.0, ankle_u=u)
    assert d == pytest.approx(math.hypot(camera_height_m, depth_m), rel=1e-6)


def test_height_tier_on_a_fisheye_image():
    depth_m = 2.0
    _, top = project((0.0, -0.6, depth_m))
    _, bottom = project((0.0, 1.1, depth_m))
    d, method = estimate_distance_m([], FISHEYE, 1.1, 0.0, bbox_xyxy=(W / 2 - 50, top, W / 2 + 50, bottom))
    assert method == "height"
    assert d == pytest.approx(depth_m, rel=1e-6)


@pytest.fixture
def make_pipeline(monkeypatch):
    monkeypatch.setattr(gaze_pipeline_module, "GazeEstimator", lambda **kwargs: None)
    monkeypatch.setattr(gaze_pipeline_module, "MediaPipeGate", lambda **kwargs: None)

    def make(**rig):
        return gaze_pipeline_module.GazePipeline(mp_min_head_px=1e9, **rig)

    return make


def run(pipeline, kps, yaw, pitch, camera_model, width=W, height=H, hfov=70.0):
    us, vs = [k[0] for k in kps if k[2] > 0], [k[1] for k in kps if k[2] > 0]
    return pipeline.process_track(
        track_id=1, frame=np.zeros((int(height), int(width), 3), np.uint8), keypoints=kps,
        head_yaw_deg=yaw, image_width=width, camera_hfov_deg=hfov, timestamp_s=0.0, dt_seconds=1 / 30,
        head_pitch_deg=pitch, bbox_xyxy=(min(us) - 20, min(vs) - 20, max(us) + 20, max(vs) + 300),
        image_height=height, camera_model=camera_model,
    )


@pytest.mark.parametrize("nose", [(2.5, 0.2, 2.5), (-3.0, 0.5, 1.5)])
def test_angle_to_an_offset_robot_off_centre_on_a_fisheye_image(make_pipeline, nose):
    """Person 45-63 deg off-axis, facing the lens (ray-relative yaw = pitch = 0);
    robot centre 0.5 m below the camera. theta is the true 3D angle between
    'toward the camera' and 'toward the robot' at the person's real position."""
    pipeline = make_pipeline(camera_offset_down_m=0.5)
    kps, shoulder_range = facing_keypoints(nose)
    result = run(pipeline, kps, 0.0, 0.0, FISHEYE)
    # placed along the nose's ray at the shoulders' range
    p = np.array(nose) / np.linalg.norm(nose) * shoulder_range
    robot = np.array([0.0, 0.5, 0.0])
    expected = angle_between_deg(-p, robot - p)
    assert result.gaze_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert result.geometric.distance_m == pytest.approx(np.linalg.norm(robot - p), rel=1e-6)
    assert result.geometric.theta_to_robot_deg == pytest.approx(expected, abs=1e-5)
    np.testing.assert_allclose(pixel_ray_camera_frame(*project(nose), FISHEYE), p / np.linalg.norm(p), atol=1e-8)


def test_no_camera_model_hfov_model_and_zero_distortion_camera_info_agree(make_pipeline):
    """The fallback (camera_model=None) is the camera_hfov_deg pinhole, and a
    camera_info with that K and D = 0 is the same camera."""
    width, height, hfov = 640.0, 480.0, 70.0
    hfov_model = intrinsics_from_hfov(width, height, hfov)
    info_model = intrinsics_from_camera_info(
        SimpleNamespace(
            k=[hfov_model.fx, 0.0, width / 2, 0.0, hfov_model.fy, height / 2, 0.0, 0.0, 1.0], d=[0.0] * 5,
            distortion_model="plumb_bob", p=[0.0] * 12, width=640, height=480,
        )
    )
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0], kps[1], kps[2] = (500.0, 120.0, 0.9), (490.0, 112.0, 0.9), (510.0, 112.0, 0.9)
    kps[5], kps[6] = (450.0, 180.0, 0.9), (550.0, 180.0, 0.9)
    kps[15] = (470.0, 450.0, 0.9)  # ankle: ground-plane tier
    pipeline = make_pipeline(camera_offset_down_m=0.3, camera_offset_right_m=0.1, camera_pitch_deg=10.0)
    results = [
        run(pipeline, kps, 25.0, -15.0, model, width, height, hfov) for model in (None, hfov_model, info_model)
    ]
    for other in results[1:]:
        assert other.gaze_robot_deg == results[0].gaze_robot_deg
        assert other.geometric.distance_method == results[0].geometric.distance_method == "ground_plane"
        assert other.geometric.distance_m == pytest.approx(results[0].geometric.distance_m, rel=1e-12)
        assert other.geometric.theta_to_robot_deg == pytest.approx(results[0].geometric.theta_to_robot_deg, abs=1e-9)


def test_hfov_fallback_distance_tiers_equal_the_old_pinhole_formulas():
    width, height, hfov = 640.0, 480.0, 70.0
    model = intrinsics_from_hfov(width, height, hfov)
    fx = model.fx

    # Ground plane, old formula: atan((v - cy) / fy) - still exact for an ankle
    # at the principal point's column (an ankle to the side is now farther,
    # see test_ground_plane_distance_includes_the_sideways_offset).
    v, h, pitch = 400.0, 1.2, 5.0
    old = h / math.sin(math.radians(pitch + math.degrees(math.atan((v - height / 2) / fx))))
    assert ground_plane_distance_m(v, model, h, pitch, ankle_u=width / 2) == pytest.approx(old, rel=1e-12)
    assert ground_plane_distance_m(v, model, h, pitch) == pytest.approx(old, rel=1e-12)

    # Shoulder width: now the range from the angle between the two rays
    # (was prior * fx / pixel width, a depth) - same thing for a small span
    # near the image centre.
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[5], kps[6] = (width / 2 - 40.0, height / 2, 0.9), (width / 2 + 40.0, height / 2, 0.9)
    d, method = estimate_distance_m(kps, model, h, pitch)
    assert method == "shoulder_width"
    assert d == pytest.approx(0.40 * fx / 80.0, rel=1e-3)

    # Height, old formula: prior * fy / bbox height - with or without the box corners.
    d_xyxy, _ = estimate_distance_m([], model, h, pitch, bbox_height_px=300.0, bbox_xyxy=(50.0, 90.0, 150.0, 390.0))
    d_px, _ = estimate_distance_m([], model, h, pitch, bbox_height_px=300.0)
    assert d_xyxy == pytest.approx(1.70 * fx / 300.0, rel=1e-12)
    assert d_px == 1.70 * fx / 300.0


@pytest.mark.parametrize("lateral_m", [0.0, 1.0, -2.5, 5.0])
@pytest.mark.parametrize("pitch_deg", [0.0, 8.0, 20.0])
def test_ground_plane_distance_includes_the_sideways_offset(lateral_m, pitch_deg):
    """A foot on the ground beside the optical axis, camera pitched down:
    the distance is the true straight-line distance, not just its vertical-
    plane part (which read ~2x short at 60 deg to the side)."""
    width, height, hfov = 1280.0, 720.0, 120.0
    model = intrinsics_from_hfov(width, height, hfov)
    h, forward_m = 1.1, 3.0
    # World: x right, y down, z forward (level); camera pitched down by pitch_deg.
    p = math.radians(pitch_deg)
    wx, wy, wz = lateral_m, h, forward_m
    cx_, cy_, cz_ = wx, wy * math.cos(p) - wz * math.sin(p), wy * math.sin(p) + wz * math.cos(p)
    u = model.cx + model.fx * cx_ / cz_
    v = model.cy + model.fy * cy_ / cz_
    d = ground_plane_distance_m(v, model, h, pitch_deg, ankle_u=u)
    assert d == pytest.approx(math.sqrt(wx**2 + wy**2 + wz**2), rel=1e-9)


@pytest.mark.parametrize("lateral_m", [1.0, 3.0])
def test_ground_plane_distance_off_axis_on_a_fisheye_image(lateral_m):
    camera_height_m, depth_m = 1.1, 2.0
    u, v = project((lateral_m, camera_height_m, depth_m))
    d = ground_plane_distance_m(v, FISHEYE, camera_height_m, 0.0, ankle_u=u)
    assert d == pytest.approx(math.sqrt(lateral_m**2 + camera_height_m**2 + depth_m**2), rel=1e-6)
