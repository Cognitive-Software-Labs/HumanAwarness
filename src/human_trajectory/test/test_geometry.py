import math

import numpy as np
import pytest

from human_head_pose.camera_model import CameraIntrinsics
from human_trajectory.geometry import (
    GROUND_PLANE,
    HEIGHT,
    SHOULDER_WIDTH,
    TORSO,
    NoiseModel,
    Transform,
    floor_hit,
    measure_floor_position,
    ray_covariance,
    rotation_from_quaternion,
    static_camera_pose,
)

# fx = fy = 500, principal point (320, 240): normalized x = (u - 320) / 500.
CAM = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


def kp(points: dict[int, tuple[float, float]], conf: float = 0.9) -> list[tuple[float, float, float]]:
    """COCO-17 keypoints, only the given indices confident."""
    out = [(0.0, 0.0, 0.0)] * 17
    for i, (u, v) in points.items():
        out[i] = (u, v, conf)
    return out


def px(x: float, y: float) -> tuple[float, float]:
    """Pixel of normalized point (x, y)."""
    return 320.0 + 500.0 * x, 240.0 + 500.0 * y


def test_static_camera_looks_forward_and_down():
    pose = static_camera_pose(1.2, 30.0)
    forward = pose.rotation @ np.array([0.0, 0.0, 1.0])
    assert forward == pytest.approx([math.cos(math.radians(30)), 0.0, -math.sin(math.radians(30))])
    assert pose.rotation @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, -1.0, 0.0])  # image right = robot right
    assert pose.translation == pytest.approx([0.0, 0.0, 1.2])


def test_ankle_below_centre_level_camera():
    # level camera 1 m up, ankle half a focal length below centre: 1 / 0.5 = 2 m ahead
    m = measure_floor_position(kp({15: px(0.0, 0.5)}), None, CAM, static_camera_pose(1.0, 0.0))
    assert m.method == GROUND_PLANE
    assert m.point == pytest.approx([2.0, 0.0, 0.0])
    assert m.range_m == pytest.approx(2.0)


def test_ankle_off_axis_uses_sideways_component():
    m = measure_floor_position(kp({16: px(0.5, 0.5)}), None, CAM, static_camera_pose(1.0, 0.0))
    assert m.point == pytest.approx([2.0, -1.0, 0.0])  # image right = -y (REP-103 left is +y)


def test_pitched_camera_matches_trig():
    h, pitch, y = 1.1, 15.0, 0.2
    m = measure_floor_position(kp({15: px(0.0, y)}), None, CAM, static_camera_pose(h, pitch))
    expected = h / math.tan(math.radians(pitch) + math.atan(y))
    assert m.range_m == pytest.approx(expected)


def test_both_ankles_averaged():
    m = measure_floor_position(kp({15: px(-0.1, 0.5), 16: px(0.1, 0.5)}), None, CAM, static_camera_pose(1.0, 0.0))
    assert m.point == pytest.approx([2.0, 0.0, 0.0])


def test_ankle_above_horizon_falls_back_to_shoulders():
    # ankle above the optical centre of a level camera never meets the floor
    keypoints = kp({15: px(0.0, -0.1), 5: px(-0.1, 0.0), 6: px(0.1, 0.0)})
    m = measure_floor_position(keypoints, None, CAM, static_camera_pose(1.0, 0.0), shoulder_width_prior_m=0.4)
    assert m.method == SHOULDER_WIDTH
    assert m.point == pytest.approx([2.0, 0.0, 0.0])  # 0.4 m over 0.2 normalized = 2 m deep


def test_height_tier_from_bbox():
    u0, v0 = px(-0.1, -0.5)
    u1, v1 = px(0.1, 0.5)
    m = measure_floor_position(kp({}), (u0, v0, u1, v1), CAM, static_camera_pose(1.0, 0.0), person_height_prior_m=1.7)
    assert m.method == HEIGHT
    assert m.point[:2] == pytest.approx([1.7, 0.0])


def test_nothing_usable():
    assert measure_floor_position(kp({}), None, CAM, static_camera_pose(1.0, 0.0)) is None
    # low-confidence keypoints don't count
    assert measure_floor_position(kp({15: px(0.0, 0.5)}, conf=0.1), None, CAM, static_camera_pose(1.0, 0.0)) is None


def test_floor_hit_rejects_level_ray_and_camera_below_floor():
    assert floor_hit(np.array([0.0, 0.0, 1.0]), static_camera_pose(1.0, 0.0)) is None
    assert floor_hit(np.array([0.0, 1.0, 1.0]), static_camera_pose(-0.5, 0.0)) is None


def test_quaternion_and_compose():
    half = math.radians(90.0) / 2
    yaw90 = rotation_from_quaternion(0.0, 0.0, math.sin(half), math.cos(half))
    assert yaw90 @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, 1.0, 0.0])
    ground_in_world = Transform(yaw90, np.array([5.0, 0.0, 0.0]))
    camera_in_world = ground_in_world.compose(static_camera_pose(1.0, 0.0))
    assert camera_in_world.translation == pytest.approx([5.0, 0.0, 1.0])
    assert ground_in_world.apply([2.0, 0.0, 0.0]) == pytest.approx([5.0, 2.0, 0.0])


def test_tf_pose_equals_static_pose():
    """A tf camera pose built the usual way (base -> camera_link pitched down
    -> optical frame rotation) gives the same floor position."""
    pitch = math.radians(20.0)
    half = pitch / 2  # +pitch about y = nose down
    link = Transform(rotation_from_quaternion(0.0, math.sin(half), 0.0, math.cos(half)), np.array([0.3, 0.1, 1.0]))
    # REP-103 optical frame: rpy (-pi/2, 0, -pi/2) from the camera link
    optical = Transform(rotation_from_quaternion(-0.5, 0.5, -0.5, 0.5), np.zeros(3))
    pose = link.compose(optical)
    static = static_camera_pose(1.0, 20.0)
    assert pose.rotation == pytest.approx(static.rotation)
    m = measure_floor_position(kp({15: px(0.2, 0.3)}), None, CAM, pose)
    ms = measure_floor_position(kp({15: px(0.2, 0.3)}), None, CAM, static)
    assert m.point[:2] == pytest.approx(ms.point[:2] + np.array([0.3, 0.1]))


def test_noise_model_wider_along_ray_and_grows_with_range():
    noise = NoiseModel({GROUND_PLANE: 0.05, SHOULDER_WIDTH: 0.15})
    near = measure_floor_position(kp({15: px(0.0, 0.5)}), None, CAM, static_camera_pose(1.0, 0.0))
    far = measure_floor_position(kp({15: px(0.0, 0.1)}), None, CAM, static_camera_pose(1.0, 0.0))
    along_near, across_near = noise.sigmas(near)
    along_far, across_far = noise.sigmas(far)
    assert along_near > across_near
    assert along_far > along_near and across_far > across_near
    assert along_far / far.range_m > along_near / near.range_m  # tilt error grows with range^2


def test_ray_covariance_orientation():
    cov = ray_covariance(1.0, 0.1, [0.0, 2.0])  # ray along +y
    assert cov == pytest.approx(np.diag([0.01, 1.0]))
    cov = ray_covariance(1.0, 0.1, [1.0, 1.0])
    values, vectors = np.linalg.eigh(cov)
    assert values == pytest.approx([0.01, 1.0])
    assert abs(vectors[:, 1] @ np.array([1.0, 1.0]) / math.sqrt(2)) == pytest.approx(1.0)


def test_static_rig_offset_axes_put_the_robot_where_robot_rig_yaml_says():
    """robot_rig.yaml's camera_offset_*: + = robot centre right of / below /
    in front of the camera, in the camera's optical axes. On the floor frame
    (x forward, y left) that is (forward, -right)."""
    pose = static_camera_pose(1.1, 0.0)
    right, down, forward = -0.03, 0.25, -0.08  # the R1 rig
    assert pose.apply([right, down, forward])[:2] == pytest.approx([-0.08, 0.03])
    assert pose.apply([right, down, forward])[2] == pytest.approx(1.1 - 0.25)


# An equidistant fisheye like the R1's estimated model (f 530 px, ~140 deg).
FISHEYE = CameraIntrinsics(
    fx=530.0, fy=530.0, cx=640.0, cy=360.0, distortion_model="equidistant", distortion=(-0.04, 0.0, 0.0, 0.0),
    width=1280, height=720,
)


def _pixel(intrinsics, pose: Transform, point_ground) -> tuple[float, float]:
    """Pixel of a ground-frame point seen by a camera at `pose`."""
    camera_point = pose.rotation.T @ (np.asarray(point_ground, dtype=np.float64) - pose.translation)
    u, v = intrinsics.project(camera_point)[0]
    return float(u), float(v)


@pytest.mark.parametrize("azimuth_deg", [0.0, 35.0, -55.0, 65.0])
@pytest.mark.parametrize("pitch_deg", [0.0, 12.0])
def test_shoulder_tier_exact_off_axis_in_a_fisheye(azimuth_deg, pitch_deg):
    """Shoulders facing the camera, far off-axis: the range must not shrink
    by cos(azimuth) (a z-depth from the span on the z = 1 plane did: 0.42x
    at 65 deg)."""
    pose = static_camera_pose(1.1, pitch_deg)
    a = math.radians(azimuth_deg)
    toward, across = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    centre = 3.0 * toward
    left = np.append(centre + 0.2 * across, 1.45)  # shoulders 1.45 m up, 0.40 m apart
    right = np.append(centre - 0.2 * across, 1.45)
    keypoints = kp({5: _pixel(FISHEYE, pose, left), 6: _pixel(FISHEYE, pose, right)})
    m = measure_floor_position(keypoints, None, FISHEYE, pose, shoulder_width_prior_m=0.4)
    assert m.method == SHOULDER_WIDTH
    assert m.point[:2] == pytest.approx(centre, abs=1e-6)


@pytest.mark.parametrize("azimuth_deg", [0.0, 50.0, -65.0])
@pytest.mark.parametrize("pitch_deg", [0.0, 20.0])
def test_height_tier_exact_off_axis_and_tilted(azimuth_deg, pitch_deg):
    """An upright 1.7 m person 4 m away: exact under fisheye and tilt (a
    tilted camera's image plane is not parallel to a standing person)."""
    from human_trajectory.geometry import height_point

    pose = static_camera_pose(1.1, pitch_deg)
    a = math.radians(azimuth_deg)
    foot = np.array([4.0 * math.cos(a), 4.0 * math.sin(a), 0.0])
    top = _pixel(FISHEYE, pose, foot + [0.0, 0.0, 1.7])
    bottom = _pixel(FISHEYE, pose, foot)
    assert height_point(top, bottom, 1.7, FISHEYE, pose) == pytest.approx(foot, abs=1e-6)


def test_height_tier_bbox_in_a_fisheye_far_off_axis():
    """Through measure_floor_position (bbox centre column): a fisheye bends
    a vertical person, so not exact, but within a few percent of 4 m."""
    pose = static_camera_pose(1.1, 0.0)
    a = math.radians(60.0)
    foot = np.array([4.0 * math.cos(a), 4.0 * math.sin(a), 0.0])
    (ut, vt), (ub, vb) = _pixel(FISHEYE, pose, foot + [0.0, 0.0, 1.7]), _pixel(FISHEYE, pose, foot)
    bbox = (min(ut, ub) - 20.0, vt, max(ut, ub) + 20.0, vb)
    m = measure_floor_position(kp({}), bbox, FISHEYE, pose, person_height_prior_m=1.7)
    assert m.method == HEIGHT
    assert m.range_m == pytest.approx(4.0, rel=0.05)


def _person_keypoints(pose, foot_xy, facing_sideways=False):
    """Shoulders 1.42 m and hips 0.90 m up over `foot_xy`; shoulders 0.40 m
    apart facing the camera, or edge-on (turned 90 deg: ~0.12 m in view)."""
    foot = np.asarray(foot_xy, dtype=np.float64)
    toward = foot / np.linalg.norm(foot)
    across = np.array([-toward[1], toward[0]])
    half = 0.06 if facing_sideways else 0.20
    points = {
        5: np.append(foot + half * across, 1.42), 6: np.append(foot - half * across, 1.42),
        11: np.append(foot + 0.6 * half * across, 0.90), 12: np.append(foot - 0.6 * half * across, 0.90),
    }
    return kp({i: _pixel(FISHEYE, pose, p) for i, p in points.items()})


@pytest.mark.parametrize("pitch_deg", [0.0, 25.0])
@pytest.mark.parametrize("foot_xy", [(3.0, 0.0), (2.0, 2.5), (5.0, -3.0)])
def test_torso_tier_exact_and_blind_to_turning(pitch_deg, foot_xy):
    """Shoulders and hips visible, ankles not: the torso's vertical span
    places the person, the same whether they face the camera or not."""
    pose = static_camera_pose(1.1, pitch_deg)
    for sideways in (False, True):
        m = measure_floor_position(_person_keypoints(pose, foot_xy, sideways), None, FISHEYE, pose, torso_length_prior_m=0.52)
        assert m.method == TORSO
        assert m.point[:2] == pytest.approx(foot_xy, abs=1e-6)
    # without hips, the shoulder span is used - and reads a turned person far too far away
    no_hips = [p if i not in (11, 12) else (0.0, 0.0, 0.0) for i, p in enumerate(_person_keypoints(pose, foot_xy, True))]
    m = measure_floor_position(no_hips, None, FISHEYE, pose)
    assert m.method == SHOULDER_WIDTH and m.range_m > 2.5 * math.hypot(*foot_xy)


def test_torso_tier_can_be_turned_off():
    pose = static_camera_pose(1.1, 0.0)
    m = measure_floor_position(_person_keypoints(pose, (3.0, 0.0)), None, FISHEYE, pose, torso_length_prior_m=0.0)
    assert m.method == SHOULDER_WIDTH
