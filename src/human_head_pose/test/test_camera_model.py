"""Pixel -> ray through camera_info K/D (AW-11): fisheye and plumb_bob
lenses, and the camera_hfov_deg pinhole fallback staying what it was."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from human_head_pose.camera_model import (
    EQUIDISTANT,
    PINHOLE,
    STANDARD,
    CameraIntrinsics,
    bearing_deg_at,
    intrinsics_from_camera_info,
    intrinsics_from_hfov,
    load_camera_info_yaml,
    pixel_ray_camera_frame,
)
from human_head_pose.geometry import angle_between_deg, bearing_deg

OPTICAL_AXIS = np.array([0.0, 0.0, 1.0])

# A 146 deg wide equidistant lens on a 1280x1080 image: r = f * theta.
W, H, HFOV = 1280, 1080, 146.0
F_EQUI = (W / 2.0) / math.radians(HFOV / 2.0)


def camera_info(k, d=(), model="plumb_bob", p=None, width=W, height=H):
    return SimpleNamespace(
        k=list(k), d=list(d), distortion_model=model, p=list(p) if p is not None else [0.0] * 12,
        width=width, height=height,
    )


def k_matrix(fx, fy, cx, cy):
    return [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]


def fisheye(d=(0.0, 0.0, 0.0, 0.0)):
    return intrinsics_from_camera_info(camera_info(k_matrix(F_EQUI, F_EQUI, W / 2, H / 2), d, "equidistant"))


def test_fisheye_ray_at_the_image_edge_is_the_equidistant_angle():
    model = fisheye()
    assert model.distortion_model == EQUIDISTANT and model.has_distortion
    ray = pixel_ray_camera_frame(W, H / 2, model)
    assert angle_between_deg(ray, OPTICAL_AXIS) == pytest.approx(HFOV / 2, abs=1e-6)
    assert bearing_deg_at(W, H / 2, model) == pytest.approx(HFOV / 2, abs=1e-6)
    assert bearing_deg_at(0.0, H / 2, model) == pytest.approx(-HFOV / 2, abs=1e-6)


@pytest.mark.parametrize("theta_deg, phi_deg", [(20.0, 0.0), (45.0, 30.0), (60.0, 135.0), (70.0, -100.0)])
def test_fisheye_with_coefficients_matches_the_analytic_angle(theta_deg, phi_deg):
    """theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8),
    pixel = c + f * theta_d * (cos phi, sin phi)."""
    d = (0.05, -0.01, 0.002, -0.0005)
    model = fisheye(d)
    t = math.radians(theta_deg)
    t_d = t * (1 + d[0] * t**2 + d[1] * t**4 + d[2] * t**6 + d[3] * t**8)
    phi = math.radians(phi_deg)
    u, v = W / 2 + F_EQUI * t_d * math.cos(phi), H / 2 + F_EQUI * t_d * math.sin(phi)
    expected = np.array([math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi), math.cos(t)])
    np.testing.assert_allclose(pixel_ray_camera_frame(u, v, model), expected, atol=1e-8)


def test_pinhole_from_hfov_is_20_deg_off_halfway_on_a_wide_lens():
    """Why AW-11 exists: pinhole maths on the 146 deg equidistant image."""
    u = W * 0.75
    wrong = bearing_deg(u, W, HFOV)
    right = bearing_deg_at(u, H / 2, fisheye())
    assert right == pytest.approx(HFOV / 4, abs=1e-6)
    assert wrong - right > 19.0


@pytest.mark.parametrize(
    "model_name, d",
    [
        ("plumb_bob", (-0.28, 0.07, 0.001, -0.0005, -0.008)),
        ("rational_polynomial", (0.4, -0.1, 0.0005, 0.0002, 0.01, 0.75, -0.05, 0.03)),
    ],
)
def test_plumb_bob_round_trip(model_name, d):
    """Rays projected with OpenCV's own distortion model come back exactly."""
    model = intrinsics_from_camera_info(camera_info(k_matrix(600.0, 605.0, 655.0, 530.0), d, model_name))
    assert model.distortion_model == STANDARD and model.has_distortion
    rng = np.random.default_rng(0)
    rays = np.column_stack((rng.uniform(-0.8, 0.8, 50), rng.uniform(-0.6, 0.6, 50), np.ones(50)))
    pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), model.camera_matrix(), np.array(d))
    np.testing.assert_allclose(model.normalized_points(pixels.reshape(-1, 2)), rays[:, :2], atol=1e-9)
    for (u, v), ray in zip(pixels.reshape(-1, 2)[:5], rays[:5]):
        np.testing.assert_allclose(pixel_ray_camera_frame(u, v, model), ray / np.linalg.norm(ray), atol=1e-9)


@pytest.mark.parametrize("u, v", [(320.0, 240.0), (0.0, 0.0), (600.0, 60.0), (33.3, 470.0)])
def test_hfov_fallback_equals_the_old_pinhole_formulas(u, v):
    width, height, hfov = 640.0, 480.0, 70.0
    model = intrinsics_from_hfov(width, height, hfov)
    assert model.distortion_model == PINHOLE and not model.has_distortion
    fx = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)
    old = np.array([(u - width / 2) / fx, (v - height / 2) / fx, 1.0])
    assert np.array_equal(pixel_ray_camera_frame(u, v, model), old / np.linalg.norm(old))
    assert bearing_deg_at(u, v, model) == pytest.approx(bearing_deg(u, width, hfov), abs=1e-12)


def test_zero_distortion_camera_info_is_a_plain_pinhole():
    k = k_matrix(500.0, 510.0, 320.0, 240.0)
    model = intrinsics_from_camera_info(camera_info(k, (0.0,) * 5, "plumb_bob", width=640, height=480))
    assert not model.has_distortion
    x, y = model.normalized(100.0, 400.0)
    assert (x, y) == ((100.0 - 320.0) / 500.0, (400.0 - 240.0) / 510.0)


def test_uncalibrated_or_unknown_camera_info_is_rejected():
    with pytest.raises(ValueError):
        intrinsics_from_camera_info(camera_info([0.0] * 9))
    with pytest.raises(ValueError):
        intrinsics_from_camera_info(camera_info(k_matrix(500, 500, 320, 240), (0.1,), "some_new_model"))


def test_rectified_image_uses_p_without_distortion():
    p = [700.0, 0.0, 640.0, -42.0, 0.0, 700.0, 540.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    info = camera_info(k_matrix(F_EQUI, F_EQUI, W / 2, H / 2), (0.1, 0.0, 0.0, 0.0), "equidistant", p=p)
    model = intrinsics_from_camera_info(info, image_is_rectified=True)
    assert (model.fx, model.fy, model.cx, model.cy) == (700.0, 700.0, 640.0, 540.0)
    assert not model.has_distortion


def test_scaled_to_a_half_size_stream_keeps_the_rays():
    model = fisheye((0.05, -0.01, 0.0, 0.0))
    half = model.scaled_to(W // 2, H // 2)
    np.testing.assert_allclose(
        pixel_ray_camera_frame(200.0, 100.0, half), pixel_ray_camera_frame(400.0, 200.0, model), atol=1e-9
    )
    assert intrinsics_from_hfov(640, 480, 70.0).scaled_to(320, 240).fx == intrinsics_from_hfov(640, 480, 70.0).fx


def test_load_calibration_yaml(tmp_path):
    path = tmp_path / "cam.yaml"
    path.write_text(
        "image_width: 1280\nimage_height: 1080\ncamera_name: cam\n"
        "camera_matrix: {rows: 3, cols: 3, data: [400.0, 0.0, 641.0, 0.0, 401.0, 539.0, 0.0, 0.0, 1.0]}\n"
        "distortion_model: equidistant\n"
        "distortion_coefficients: {rows: 1, cols: 4, data: [0.01, -0.002, 0.0, 0.0]}\n"
        "rectification_matrix: {rows: 3, cols: 3, data: [1, 0, 0, 0, 1, 0, 0, 0, 1]}\n"
        "projection_matrix: {rows: 3, cols: 4, data: [300, 0, 640, 0, 0, 300, 540, 0, 0, 0, 1, 0]}\n"
    )
    model = load_camera_info_yaml(str(path))
    assert isinstance(model, CameraIntrinsics)
    assert (model.fx, model.fy, model.cx, model.cy) == (400.0, 401.0, 641.0, 539.0)
    assert model.distortion_model == EQUIDISTANT and model.distortion == (0.01, -0.002, 0.0, 0.0)
    assert (model.width, model.height) == (1280, 1080)
    assert load_camera_info_yaml(str(path), image_is_rectified=True).fx == 300.0


def test_sibling_camera_info_topic():
    pytest.importorskip("rclpy")
    from human_head_pose.camera_info_source import sibling_camera_info_topic

    assert sibling_camera_info_topic("/camera/image_raw") == "/camera/camera_info"
    assert sibling_camera_info_topic("/r1/head/right/image_rect") == "/r1/head/right/camera_info"
    assert sibling_camera_info_topic("image") == "camera_info"


def test_fisheye_matches_opencv_inside_90_deg():
    model = fisheye((0.05, -0.01, 0.002, -0.0005))
    rng = np.random.default_rng(1)
    pixels = np.column_stack((rng.uniform(0, W, 200), rng.uniform(0, H, 200)))
    pixels = pixels[np.hypot(pixels[:, 0] - W / 2, pixels[:, 1] - H / 2) < F_EQUI * 1.4]  # theta < ~80 deg
    d = np.array(model.distortion)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-14)
    expected = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), model.camera_matrix(), d, criteria=criteria)
    np.testing.assert_allclose(model.normalized_points(pixels), expected.reshape(-1, 2), atol=1e-8)


def test_fisheye_corner_past_90_deg_keeps_its_ray():
    """A 146 x 124 deg equidistant image's corner is ~96 deg off-axis:
    OpenCV clamps that to 90; the ray here stays right, and there is no
    point on the z = 1 plane for it."""
    model = fisheye()
    theta = math.hypot(W / 2, H / 2) / F_EQUI
    assert math.degrees(theta) > 90.0
    ray = pixel_ray_camera_frame(W, H, model)
    assert angle_between_deg(ray, OPTICAL_AXIS) == pytest.approx(math.degrees(theta), abs=1e-6)
    assert ray[0] > 0 and ray[1] > 0 and ray[2] < 0
    assert all(math.isnan(c) for c in model.normalized(W, H))


@pytest.mark.parametrize(
    "intr",
    [
        intrinsics_from_hfov(1280, 720, 70.0),
        CameraIntrinsics(500.0, 500.0, 640.0, 360.0, STANDARD, (-0.2, 0.05, 0.001, -0.001, 0.0), width=1280, height=720),
        CameraIntrinsics(400.0, 400.0, 640.0, 360.0, EQUIDISTANT, (0.05, -0.01, 0.002, 0.0), width=1280, height=720),
    ],
    ids=["pinhole", "plumb_bob", "equidistant"],
)
def test_project_inverts_rays(intr):
    pixels = np.array([[10.0, 20.0], [640.0, 360.0], [1200.0, 700.0], [100.0, 650.0]])
    assert intr.project(intr.rays(pixels)) == pytest.approx(pixels, abs=1e-6)


def test_project_behind_the_camera_is_nan():
    assert np.isnan(intrinsics_from_hfov(1280, 720, 70.0).project([[0.0, 0.0, -1.0]])).all()
