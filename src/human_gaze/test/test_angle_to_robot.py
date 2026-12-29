"""The "facing the robot" angles as true 3D angles: head pose is relative to
the camera-to-head ray, so it is rotated out of that ray's frame before it
is compared with the robot's centre. Runs GazePipeline's real head-only
path with the two models stubbed out (the head crop is kept under
`mp_min_head_px`, so MediaPipe/MobileGaze are never reached)."""

import math

import numpy as np
import pytest

from human_gaze import gaze_pipeline as gaze_pipeline_module
from human_gaze.camera_model import intrinsics_from_hfov, pixel_ray_camera_frame, ray_frame_to_camera_frame
from human_gaze.fusion import SOURCE_HEAD, SOURCE_IRIS, fuse
from human_head_pose.geometry import angle_between_deg, angle_to_camera_deg, bearing_deg, yaw_pitch_to_vector

WIDTH, HEIGHT, HFOV = 640.0, 480.0, 70.0
INTRINSICS = intrinsics_from_hfov(WIDTH, HEIGHT, HFOV)
SHOULDER_PRIOR_M = 0.40


def keypoints(nose_u, nose_v, shoulder_px=100.0):
    """COCO-17, nose and eyes and both shoulders confident, nothing below
    them: the distance comes from the shoulder-width prior (see depth_m)."""
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0] = (nose_u, nose_v, 0.9)
    kps[1] = (nose_u - 10.0, nose_v - 8.0, 0.9)
    kps[2] = (nose_u + 10.0, nose_v - 8.0, 0.9)
    kps[5] = (nose_u - shoulder_px / 2.0, nose_v + 60.0, 0.9)
    kps[6] = (nose_u + shoulder_px / 2.0, nose_v + 60.0, 0.9)
    return kps


def _ray(u, v):
    r = np.array([(u - INTRINSICS.cx) / INTRINSICS.fx, (v - INTRINSICS.cy) / INTRINSICS.fy, 1.0])
    return r / np.linalg.norm(r)


def depth_m(nose_u=INTRINSICS.cx, nose_v=INTRINSICS.cy, shoulder_px=100.0):
    """Forward depth of the person keypoints() draws: the shoulder prior
    subtends the angle between the two shoulder rays, which gives the range,
    placed along the nose's ray."""
    left, right = _ray(nose_u - shoulder_px / 2.0, nose_v + 60.0), _ray(nose_u + shoulder_px / 2.0, nose_v + 60.0)
    angle = math.acos(float(np.dot(left, right)))
    return SHOULDER_PRIOR_M / (2.0 * math.tan(angle / 2.0)) * _ray(nose_u, nose_v)[2]


@pytest.fixture
def make_pipeline(monkeypatch):
    monkeypatch.setattr(gaze_pipeline_module, "GazeEstimator", lambda **kwargs: None)
    monkeypatch.setattr(gaze_pipeline_module, "MediaPipeGate", lambda **kwargs: None)

    def make(**rig):
        return gaze_pipeline_module.GazePipeline(mp_min_head_px=1e9, **rig)

    return make


def head_only(pipeline, nose_u, nose_v, yaw, pitch, shoulder_px=100.0):
    kps = keypoints(nose_u, nose_v, shoulder_px)
    return pipeline.process_track(
        track_id=1, frame=np.zeros((int(HEIGHT), int(WIDTH), 3), np.uint8), keypoints=kps,
        head_yaw_deg=yaw, image_width=WIDTH, camera_hfov_deg=HFOV, timestamp_s=0.0, dt_seconds=1 / 30,
        head_pitch_deg=pitch, bbox_xyxy=(nose_u - 80, nose_v - 40, nose_u + 80, nose_v + 400),
        image_height=HEIGHT,
    )


def test_frontal_face_at_image_centre_is_zero(make_pipeline):
    result = head_only(make_pipeline(), INTRINSICS.cx, INTRINSICS.cy, 0.0, 0.0)
    assert result.source == SOURCE_HEAD
    assert result.gaze_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert result.geometric.theta_to_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert result.geometric.sees_robot


@pytest.mark.parametrize("nose_u, nose_v", [(600.0, 240.0), (40.0, 60.0), (560.0, 430.0)])
def test_off_centre_person_facing_the_camera_is_zero(make_pipeline, nose_u, nose_v):
    """A face looking into the lens from the image edge reads yaw ~0 (the
    network only sees the crop). The old yaw - bearing called that the
    bearing (~33 deg at u=600) away from the robot."""
    assert abs(bearing_deg(nose_u, WIDTH, HFOV)) > 25.0
    result = head_only(make_pipeline(), nose_u, nose_v, 0.0, 0.0)
    assert result.gaze_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert result.geometric.theta_to_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert result.geometric.sees_robot


def test_pitch_only_tilt_changes_the_angle(make_pipeline):
    """yaw - bearing is 0 for both of these; the 3D angle isn't."""
    pipeline = make_pipeline(head_only_extra_deg=0.0)
    level = head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 0.0, 0.0)
    tilted = head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 0.0, -35.0)
    assert level.geometric.sees_robot
    assert tilted.gaze_robot_deg == pytest.approx(35.0)
    assert tilted.geometric.theta_to_robot_deg == pytest.approx(35.0)
    assert not tilted.geometric.sees_robot


def test_zero_offset_theta_matches_the_angle_to_the_camera(make_pipeline):
    result = head_only(make_pipeline(), 500.0, 120.0, 25.0, -15.0)
    assert result.geometric.theta_to_robot_deg == pytest.approx(result.gaze_robot_deg)
    assert result.gaze_robot_deg == pytest.approx(angle_to_camera_deg(25.0, -15.0))


def test_robot_below_the_camera(make_pipeline):
    """Person straight ahead at depth d; robot centre 0.5 m under the lens."""
    pipeline = make_pipeline(camera_offset_down_m=0.5)
    d = depth_m()
    down_to_robot_deg = math.degrees(math.atan2(0.5, d))

    facing_camera = head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 0.0, 0.0)
    assert facing_camera.gaze_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert facing_camera.geometric.theta_to_robot_deg == pytest.approx(down_to_robot_deg)
    assert facing_camera.geometric.distance_m == pytest.approx(math.hypot(d, 0.5))

    facing_robot = head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 0.0, -down_to_robot_deg)
    assert facing_robot.geometric.theta_to_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert facing_robot.gaze_robot_deg == pytest.approx(down_to_robot_deg)


@pytest.mark.parametrize("offset_right_m", [0.3, -0.3])
def test_robot_beside_the_camera_for_an_off_centre_person(make_pipeline, offset_right_m):
    """Person on the camera's right at bearing b, depth d, at the image's
    centre row; robot centre `offset_right_m` right of the lens. In the
    horizontal plane, measuring headings toward image-left: the camera is at
    heading b from the person, the robot at atan((d tan b - r) / d)."""
    nose_u = INTRINSICS.cx + 200.0
    tan_b = (nose_u - INTRINSICS.cx) / INTRINSICS.fx
    b_deg = math.degrees(math.atan(tan_b))
    d = depth_m(nose_u, INTRINSICS.cy)
    robot_heading_deg = math.degrees(math.atan2(d * tan_b - offset_right_m, d))
    yaw_to_robot = robot_heading_deg - b_deg  # ray-relative: 0 = toward the camera

    pipeline = make_pipeline(camera_offset_right_m=offset_right_m)
    facing_robot = head_only(pipeline, nose_u, INTRINSICS.cy, yaw_to_robot, 0.0)
    assert facing_robot.geometric.theta_to_robot_deg == pytest.approx(0.0, abs=1e-6)
    assert facing_robot.gaze_robot_deg == pytest.approx(abs(yaw_to_robot))

    facing_camera = head_only(pipeline, nose_u, INTRINSICS.cy, 0.0, 0.0)
    assert facing_camera.geometric.theta_to_robot_deg == pytest.approx(abs(yaw_to_robot))

    # Turning the other way by the same amount ends up twice as far off.
    facing_away = head_only(pipeline, nose_u, INTRINSICS.cy, -yaw_to_robot, 0.0)
    assert facing_away.geometric.theta_to_robot_deg == pytest.approx(2 * abs(yaw_to_robot))


def test_ray_frame_is_the_camera_frame_at_the_principal_point():
    ray = pixel_ray_camera_frame(INTRINSICS.cx, INTRINSICS.cy, INTRINSICS)
    v = yaw_pitch_to_vector(20.0, -10.0)
    np.testing.assert_allclose(ray_frame_to_camera_frame(v, ray), v, atol=1e-12)


def test_ray_frame_rotation_for_a_person_on_the_right():
    """At bearing +30 (right), facing the camera points 30 deg toward the
    camera's left of straight back (-z); turning the head a further 30 deg
    toward image-left makes it 60."""
    ray = np.array([math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))])
    toward_camera = ray_frame_to_camera_frame(yaw_pitch_to_vector(0.0, 0.0), ray)
    np.testing.assert_allclose(toward_camera, -ray, atol=1e-12)
    turned = ray_frame_to_camera_frame(yaw_pitch_to_vector(30.0, 0.0), ray)
    assert angle_between_deg(turned, np.array([0.0, 0.0, -1.0])) == pytest.approx(60.0)
    assert turned[0] < 0.0 and turned[1] == pytest.approx(0.0)


def test_ray_frame_rotation_keeps_angles():
    ray = pixel_ray_camera_frame(50.0, 420.0, INTRINSICS)
    a, b = yaw_pitch_to_vector(15.0, 5.0), yaw_pitch_to_vector(-40.0, 30.0)
    assert angle_between_deg(ray_frame_to_camera_frame(a, ray), ray_frame_to_camera_frame(b, ray)) == pytest.approx(
        angle_between_deg(a, b)
    )


def test_fuse_takes_the_iris_pitch_too():
    fused = fuse(10.0, 0.0, 12.0, -20.0, True, max_eye_head_deg=30.0)
    assert fused.source == SOURCE_IRIS
    assert (fused.yaw_deg, fused.pitch_deg) == (12.0, -20.0)
    assert fused.gaze_robot_deg == pytest.approx(angle_to_camera_deg(12.0, -20.0))


def test_fuse_falls_back_to_head_yaw_and_pitch():
    fused = fuse(10.0, 25.0, 50.0, 0.0, True, max_eye_head_deg=30.0)
    assert fused.source == SOURCE_HEAD
    assert (fused.yaw_deg, fused.pitch_deg) == (10.0, 25.0)
    assert fused.gaze_robot_deg == pytest.approx(angle_to_camera_deg(10.0, 25.0))
    assert fuse(10.0, 25.0, None, 0.0, False, 30.0) == fused


def test_head_turned_past_gaze_range_still_gets_a_3d_decision(make_pipeline):
    result = head_only(make_pipeline(), 100.0, 100.0, 60.0, 20.0)
    assert result.gate_reason == "head turned away from gaze range"
    assert result.gaze_robot_deg == pytest.approx(angle_to_camera_deg(60.0, 20.0))
    assert result.geometric.theta_to_robot_deg == pytest.approx(result.gaze_robot_deg)
    assert not result.geometric.sees_robot


def test_no_reference_pixel_still_reports_the_angle_to_the_camera(make_pipeline):
    pipeline = make_pipeline()
    kps = [(0.0, 0.0, 0.0)] * 17
    result = pipeline.process_track(
        track_id=1, frame=np.zeros((480, 640, 3), np.uint8), keypoints=kps, head_yaw_deg=0.0,
        image_width=WIDTH, camera_hfov_deg=HFOV, timestamp_s=0.0, dt_seconds=1 / 30,
        head_pitch_deg=30.0, image_height=HEIGHT,
    )
    assert result.geometric is None
    assert result.gaze_robot_deg == pytest.approx(30.0)


def test_no_face_on_a_big_head_crop_is_not_looking(monkeypatch):
    """MediaPipe got a crop big enough and found no face (head bent down,
    back of the head): a frontal head pose doesn't count as looking."""
    from human_gaze.mediapipe_gate import EyeGazeGateResult

    class NoFace:
        def process(self, crop):
            return EyeGazeGateResult(passed=False, reason="no face")

    monkeypatch.setattr(gaze_pipeline_module, "GazeEstimator", lambda **kwargs: None)
    monkeypatch.setattr(gaze_pipeline_module, "MediaPipeGate", lambda **kwargs: NoFace())

    def run(requires_face):
        pipeline = gaze_pipeline_module.GazePipeline(mp_min_head_px=1.0, head_only_requires_face=requires_face)
        return head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 0.0, 0.0)

    strict, lenient = run(True), run(False)
    assert strict.gate_reason == "no face"
    assert lenient.geometric.sees_robot  # facing the camera dead on...
    assert not strict.geometric.sees_robot and not strict.geometric.direct_contact  # ...but no face was seen


def test_face_too_small_for_the_eyes_is_in_view_but_never_a_clear_look(make_pipeline):
    result = head_only(make_pipeline(), INTRINSICS.cx, INTRINSICS.cy, 0.0, 0.0)
    assert result.gate_reason == "head crop too small for MediaPipe"
    assert result.geometric.sees_robot and not result.geometric.direct_contact


@pytest.mark.parametrize(
    "yaw, iris_pos, readable, contact",
    [
        (0.0, 0.50, True, True),
        (0.0, 0.54, True, True),
        (0.0, 0.60, True, False),  # eyes on a neighbour
        (0.0, 0.40, True, False),
        (0.0, 0.50, False, False),  # eyes too small or closed: not clear
        (25.0, 0.5675, True, True),  # head turned, eyes brought back to the camera
        (25.0, 0.50, True, False),  # head turned, eyes straight ahead of it
        (40.0, 0.608, True, False),  # past theta_contact_deg
    ],
)
def test_clear_look_needs_readable_centred_eyes(monkeypatch, yaw, iris_pos, readable, contact):
    from human_gaze.mediapipe_gate import EyeGazeGateResult

    class Gate:
        def process(self, crop):
            return EyeGazeGateResult(
                passed=readable, reason="ok" if readable else "eyes too small", eye_width_px=20.0,
                iris_horiz_pos=iris_pos, face_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
            )

    class Gaze:
        def estimate(self, crops):
            return [None]

    monkeypatch.setattr(gaze_pipeline_module, "GazeEstimator", lambda **kwargs: Gaze())
    monkeypatch.setattr(gaze_pipeline_module, "MediaPipeGate", lambda **kwargs: Gate())
    pipeline = gaze_pipeline_module.GazePipeline(mp_min_head_px=1.0)
    result = head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, yaw, 0.0)
    assert result.geometric.sees_robot  # in view either way
    assert result.geometric.direct_contact is contact


def test_head_past_the_field_of_view_is_not_looking(make_pipeline):
    pipeline = make_pipeline()
    assert head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 48.0, 0.0).geometric.sees_robot
    assert not head_only(pipeline, INTRINSICS.cx, INTRINSICS.cy, 53.0, 0.0).geometric.sees_robot
