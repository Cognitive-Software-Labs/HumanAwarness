#!/usr/bin/env python3
"""Run the full chain - detection, human_tracking's ReID tracker,
human_head_pose's head pose, human_gaze's iris/gaze, and human_awareness's
per-person awareness over time - on one video, and save a single annotated
copy. No ROS2 required.

Extends scripts/test_tracking_and_head_pose_on_video.py with the gaze stage:
per confirmed track, re-derives the same head crop for MediaPipe gating,
then MobileGaze, then fixation + One Euro filtering + fusion with head
pose - the same shape of adaptation gaze_node does for a track arriving
over ROS, just without the message round-trip. This is the primary way
human_gaze gets validated against real footage (see docs/context/gaze.md)
since fixation detection needs real consecutive frames, which a single
test image can't exercise. Awareness gets the same cue awareness_node builds
from a PersonDetection (an ACTIVE track's phase-2 sees_robot, tagged with its
gaze source), so the two give the same values for the same frames.

Usage:
    source .venv/bin/activate
    python3 scripts/test_tracking_head_pose_and_gaze_on_video.py path/to/video.mp4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "human_tracking"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_head_pose"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_gaze"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_perception"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_awareness"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_visualization"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_trajectory"))
sys.path.insert(0, str(REPO_ROOT / "src" / "human_availability"))

import cv2
import numpy as np
from ultralytics import YOLO

from _video_rotation import ensure_upright
from _yolo_tracking_adapter import yolo_result_to_detections
from human_availability.availability import AvailabilityAggregator
from human_availability.carry import CARRYING, PUSHING_CART, CarryDetector
from human_availability.conversation import IN_CONVERSATION, ConversationDetector, person_from_view
from human_availability.hurry import IN_HURRY, HurryDetector
from human_availability.phone import PHONE_AT_EAR, PHONE_IN_HAND, PhoneDetector, body_frame
from human_awareness.awareness import AwarenessAggregator, AwarenessCue
from human_gaze.gaze_pipeline import GazePipeline
from human_gaze.upscaler import CropUpscaler
from human_head_pose.adapters import extract_head_crop
from human_head_pose.camera_model import bearing_deg_at, intrinsics_from_hfov, load_camera_info_yaml
from human_head_pose.geometry import angle_to_camera_deg, bearing_deg
from human_head_pose.head_pose_estimator import HeadPoseEstimator
from human_tracking.reid_embedder import ReIDEmbedder
from human_tracking.track import ACTIVE, LOST_KALMAN
from human_tracking.tracker import Tracker
from human_trajectory import collision
from human_trajectory.adapters import keypoints_measurement
from human_trajectory.geometry import (
    GROUND_PLANE,
    HEIGHT,
    SHOULDER_WIDTH,
    TORSO,
    NoiseModel,
    Transform,
    static_camera_pose,
)
from human_trajectory.posture import PostureParams, leg_evidence
from human_trajectory.trajectory import TrajectoryTracker
from human_visualization.overlay import PersonOverlay, draw_person

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="path to a video file")
    parser.add_argument("--det-model", default="yolo26n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--reid-weights", default=None)
    parser.add_argument("--reid-device", default="cpu")
    parser.add_argument("--head-pose-weights", default=None)
    parser.add_argument("--head-pose-device", default="cpu")
    parser.add_argument("--gaze-weights", default=None)
    parser.add_argument("--gaze-device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--reid-threshold", type=float, default=0.65)
    parser.add_argument("--camera-hfov-deg", type=float, default=70.0)
    parser.add_argument(
        "--camera-info-file", default=None,
        help="camera calibration YAML (camera_calibration_parsers format, as camera_info_file in the nodes); "
        "used by gaze and trajectory instead of the --camera-hfov-deg pinhole",
    )
    parser.add_argument("--mp-min-head-px", type=float, default=80.0)
    parser.add_argument("--min-eye-px", type=float, default=12.0)
    parser.add_argument("--max-yaw-gaze-deg", type=float, default=45.0)
    parser.add_argument("--max-eye-head-deg", type=float, default=30.0)
    parser.add_argument(
        "--aware-threshold-deg",
        type=float,
        default=45.0,
        help="gaze_robot_deg (the 3D angle to the camera) at or under this is labeled 'LOOKING AT ROBOT' "
        "on frames where the phase-2 geometric decision has no distance estimate - the flat phase-1 "
        "fallback (see docs/context/gaze.md)",
    )
    parser.add_argument(
        "--camera-height-m", type=float, default=1.2,
        help="phase-2 geometric decision - placeholder, not a real calibration (see docs/context/gaze.md)",
    )
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0)
    parser.add_argument("--robot-radius-m", type=float, default=0.3)
    parser.add_argument("--theta-contact-deg", type=float, default=30.0)
    parser.add_argument("--peripheral-buffer-deg", type=float, default=45.0)
    parser.add_argument(
        "--head-only-extra-deg", type=float, default=5.0,
        help="widens sees_robot (not direct_contact) on head-only frames, up to --head-only-max-total-deg",
    )
    parser.add_argument(
        "--head-upscaler", default=None,
        help="super-resolution checkpoint (any spandrel-loadable .pth, e.g. ~/.cache/human_gaze/sr/"
        "SwinIR-M_x4_classical.pth) applied to the head crop before MediaPipe/MobileGaze; off by default",
    )
    parser.add_argument("--upscaler-device", default="cuda:0")
    parser.add_argument(
        "--no-trajectory", action="store_true",
        help="skip the trajectory stage (static rig: floor position, velocity, heading, collision course "
        "with a robot standing at the rig's position) - same code as trajectory_node",
    )
    parser.add_argument("--person-radius-m", type=float, default=0.25)
    parser.add_argument("--collision-margin-m", type=float, default=0.2)
    parser.add_argument("--collision-horizon-s", type=float, default=5.0)
    parser.add_argument(
        "--collision-raise-s", type=float, default=0.3,
        help="on_collision_course must hold this long before it is raised (trajectory_node's collision_raise_s)",
    )
    parser.add_argument("--collision-clear-s", type=float, default=0.5, help="...and be clear this long to clear")
    parser.add_argument("--collision-imminent-s", type=float, default=2.5, help="contact sooner than this: raised at once")
    parser.add_argument(
        "--torso-length-prior-m", type=float, default=0.52,
        help="shoulder-to-hip height for the trajectory's torso distance tier; 0 = tier off",
    )
    parser.add_argument(
        "--seated-min-frames", type=int, default=3,
        help="seated leg frames within the last second that stop a person counting as moving; 0 = posture gate off",
    )
    parser.add_argument(
        "--head-only-without-face", action="store_true",
        help="let head-only frames count as looking even when MediaPipe found no face (head_only_requires_face false)",
    )
    parser.add_argument(
        "--head-only-max-total-deg", type=float, default=50.0,
        help="cap on the whole head-only allowance (cone + buffer + extra) - see human_gaze.yaml",
    )
    parser.add_argument(
        "--head-only-max-below-deg", type=float, default=30.0,
        help="head-only frames looking more than this below the robot (phone, table) never count as "
        "sees_robot - see docs/context/gaze.md",
    )
    parser.add_argument(
        "--camera-offset-right-m", type=float, default=0.0,
        help="robot center's position relative to the camera, along the camera's own axes - "
        "see src/human_gaze/config/robot_rig.yaml",
    )
    parser.add_argument("--camera-offset-down-m", type=float, default=0.0)
    parser.add_argument("--camera-offset-forward-m", type=float, default=0.0)
    parser.add_argument(
        "--iris-veto-max-offset", type=float, default=0.05,
        help="no direct_contact (clear look) when the iris sits more than this many eye widths from where it "
        "would looking at the camera (>= 1.0 disables) - see docs/context/gaze.md",
    )
    parser.add_argument("--iris-shift-per-yaw-deg", type=float, default=0.0027)
    parser.add_argument(
        "--tau-awareness-s", type=float, default=20.0,
        help="awareness fades with this time constant once forgetting starts - "
        "see docs/context/awareness.md",
    )
    parser.add_argument(
        "--forget-delay-s", type=float, default=4.0,
        help="awareness doesn't fall at all for this long after the person last saw the robot",
    )
    parser.add_argument("--cue-max-age-s", type=float, default=0.5)
    parser.add_argument("--awareness-rise-time-s", type=float, default=0.5)
    parser.add_argument(
        "--awareness-view-rise-time-s", type=float, default=10.0,
        help="slow rise while the robot is only in view (no clear look), toward --awareness-view-max",
    )
    parser.add_argument("--awareness-view-max", type=float, default=0.7)
    parser.add_argument("--awareness-confidence-time-s", type=float, default=2.0)
    parser.add_argument("--awareness-weight-iris", type=float, default=1.0)
    parser.add_argument("--awareness-weight-head", type=float, default=0.5)
    parser.add_argument(
        "--no-awareness-merge", action="store_true",
        help="drop a merged-away track's awareness evidence instead of moving it to the surviving identity "
        "(the behavior before requirement AW-7), for comparison",
    )
    parser.add_argument("--output-dir", default="test_output")
    parser.add_argument(
        "--export-jsonl", default=None, metavar="PATH",
        help="also write one JSON record per visible track per frame (bbox, track_id/state, "
        "head pose, fused gaze, geometric decision, awareness) to PATH - the structured counterpart to the "
        "annotated video, consumed by scripts/label_review_tool.py and scripts/score_predictions.py. "
        "Omit to skip export entirely.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{video_path.stem}_tracking_head_pose_and_gaze.mp4"

    print("Loading detector + ReID embedder + head pose estimator + MediaPipe + MobileGaze...")
    detector = YOLO(args.det_model)
    reid_embedder = ReIDEmbedder(weights_path=args.reid_weights, device=args.reid_device)
    head_pose_estimator = HeadPoseEstimator(weights_path=args.head_pose_weights, device=args.head_pose_device)
    gaze_pipeline = GazePipeline(
        gaze_weights_path=args.gaze_weights,
        device=args.gaze_device,
        mp_min_head_px=args.mp_min_head_px,
        min_eye_px=args.min_eye_px,
        max_yaw_gaze_deg=args.max_yaw_gaze_deg,
        max_eye_head_deg=args.max_eye_head_deg,
        camera_height_m=args.camera_height_m,
        camera_pitch_deg=args.camera_pitch_deg,
        robot_radius_m=args.robot_radius_m,
        theta_contact_deg=args.theta_contact_deg,
        peripheral_buffer_deg=args.peripheral_buffer_deg,
        head_only_extra_deg=args.head_only_extra_deg,
        head_only_max_below_deg=args.head_only_max_below_deg,
        head_only_max_total_deg=args.head_only_max_total_deg,
        head_only_requires_face=not args.head_only_without_face,
        head_upscaler=(CropUpscaler(os.path.expanduser(args.head_upscaler), device=args.upscaler_device)
                       if args.head_upscaler else None),
        camera_offset_right_m=args.camera_offset_right_m,
        camera_offset_down_m=args.camera_offset_down_m,
        camera_offset_forward_m=args.camera_offset_forward_m,
        iris_veto_max_offset=args.iris_veto_max_offset,
        iris_shift_per_yaw_deg=args.iris_shift_per_yaw_deg,
    )
    tracker = Tracker(reid_threshold=args.reid_threshold)
    awareness = AwarenessAggregator(
        tau_s=args.tau_awareness_s,
        forget_delay_s=args.forget_delay_s,
        cue_max_age_s=args.cue_max_age_s,
        rise_time_s=args.awareness_rise_time_s,
        view_rise_time_s=args.awareness_view_rise_time_s,
        view_max_value=args.awareness_view_max,
        confidence_time_s=args.awareness_confidence_time_s,
        weight_iris=args.awareness_weight_iris,
        weight_head=args.awareness_weight_head,
    )
    # Same defaults as human_availability.yaml (AV-1..5).
    phones = PhoneDetector()
    carry = CarryDetector()  # AV-3, keypoints + speed (no object detector here)
    conversation = ConversationDetector()  # AV-4, everyone in the frame at once
    hurry = HurryDetector()  # AV-5, speed from the trajectory block
    availability = AvailabilityAggregator(
        weights={PHONE_AT_EAR: 0.5, PHONE_IN_HAND: 0.7, CARRYING: 0.3, PUSHING_CART: 0.4,
                 IN_CONVERSATION: 0.4, IN_HURRY: 0.5}
    )

    input_path = ensure_upright(video_path)

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = width * height
    dt_seconds = 1.0 / fps
    cap.release()

    # Trajectory (G1-G4) on a static rig, as trajectory_node with world_frame:=none.
    trajectory = None if args.no_trajectory else TrajectoryTracker(seated_min_frames=args.seated_min_frames)
    course_hysteresis = collision.CourseHysteresis(
        raise_s=args.collision_raise_s, clear_s=args.collision_clear_s, imminent_s=args.collision_imminent_s,
    )
    posture_params = PostureParams()
    camera_model = (
        load_camera_info_yaml(args.camera_info_file).scaled_to(width, height) if args.camera_info_file else None
    )
    traj_intrinsics = camera_model or intrinsics_from_hfov(width, height, args.camera_hfov_deg)
    traj_pose = static_camera_pose(args.camera_height_m, args.camera_pitch_deg)
    traj_noise = NoiseModel(range_sigma_frac={GROUND_PLANE: 0.05, TORSO: 0.12, SHOULDER_WIDTH: 0.15, HEIGHT: 0.20})
    static_robot = collision.RobotMotion(
        traj_pose.apply([args.camera_offset_right_m, args.camera_offset_down_m, args.camera_offset_forward_m])[:2],
        np.zeros(2), None, collision.STATIC,
    )
    collision_args = dict(
        horizon_s=args.collision_horizon_s,
        clearance_m=args.robot_radius_m + args.person_radius_m + args.collision_margin_m,
    )
    traj_merges = []

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    export_file = open(args.export_jsonl, "w") if args.export_jsonl else None

    stream = detector(source=str(input_path), conf=args.conf, imgsz=args.imgsz, stream=True, verbose=False)

    t_start = time.time()
    frame_count = 0
    looking_frames = 0
    tracked_pose_frames = 0
    iris_sourced_frames = 0
    fixating_frames = 0
    sees_robot_frames = 0
    direct_contact_frames = 0
    eyes_averted_frames = 0
    awareness_cue_frames = 0
    awareness_merges = []
    for result in stream:
        frame = result.orig_img
        detections = yolo_result_to_detections(result, reid_embedder)
        published = tracker.update(detections, frame_area=frame_area, dt_seconds=dt_seconds)
        visible_tracks = [t for t in published if t.state in (ACTIVE, LOST_KALMAN)]
        gaze_pipeline.prune({t.track_id for t in published})

        head_crops, crop_boxes = [], []
        for t in visible_tracks:
            if t.state == ACTIVE:
                crop, crop_bbox = extract_head_crop(frame, t.last_keypoints)
            else:
                crop, crop_bbox = None, None
            head_crops.append(crop)
            crop_boxes.append(crop_bbox)
        poses = head_pose_estimator.estimate(head_crops) if head_crops else []

        annotated = frame.copy()
        timestamp_s = frame_count * dt_seconds
        # Awareness needs every visible track's cue before it can be drawn or
        # exported, so people are drawn and rows written after this loop.
        awareness_cues: dict[int, AwarenessCue] = {}
        pending_rows = []
        for t, crop_bbox, pose in zip(visible_tracks, crop_boxes, poses):
            x1, y1, x2, y2 = (int(v) for v in t.kalman.bbox)
            overlay = PersonOverlay(
                bbox_xyxy=(x1, y1, x2, y2), track_id=t.track_id, predicted=t.state != ACTIVE,
                head_crop_bbox=crop_bbox, head_pose_valid=pose is not None,
            )

            if pose is None:
                pending_rows.append((t, overlay, {
                    "frame": frame_count, "timestamp_s": timestamp_s,
                    "track_id": t.track_id, "state": t.state,
                    "bbox": [x1, y1, x2, y2], "head_pose_valid": False,
                    "head_yaw_deg": None, "head_pitch_deg": None, "bearing_deg": None,
                    "head_only_gaze_robot_deg": None, "gaze_robot_deg": None, "gaze_source": None,
                    "iris_fixating": False, "distance_m": None, "theta_to_robot_deg": None,
                    "sees_robot": False, "direct_contact": False,
                    "iris_offset": None, "eyes_averted": False, "is_looking": False,
                    "gaze_gate_reason": None, "eye_width_px": None, "raw_iris_yaw_deg": None,
                }))
                continue

            tracked_pose_frames += 1
            pitch, yaw, _roll = pose
            # Same as head_pose_node: through the lens model when there is one
            # (a fisheye's edges are far wider than the pinhole formula says).
            if camera_model is not None:
                bearing = bearing_deg_at((x1 + x2) / 2.0, (y1 + y2) / 2.0, camera_model)
            else:
                bearing = bearing_deg((x1 + x2) / 2.0, width, args.camera_hfov_deg)
            head_only_gaze = angle_to_camera_deg(yaw, pitch)

            if t.state == ACTIVE:
                gaze_result = gaze_pipeline.process_track(
                    track_id=t.track_id, frame=frame, keypoints=t.last_keypoints, head_yaw_deg=yaw,
                    image_width=width, camera_hfov_deg=args.camera_hfov_deg, camera_model=camera_model,
                    timestamp_s=timestamp_s, dt_seconds=dt_seconds, head_pitch_deg=pitch,
                    bbox_xyxy=t.kalman.bbox, image_height=height,
                )
                gaze = gaze_result.gaze_robot_deg
                source = gaze_result.source
                if source == "iris":
                    iris_sourced_frames += 1
                iris_fixating = gaze_result.iris_fixating
                if iris_fixating:
                    fixating_frames += 1
                overlay.face_bbox = gaze_result.face_bbox_xyxy
                geometric = gaze_result.geometric
                iris_offset = gaze_result.iris_offset
                eyes_averted = gaze_result.eyes_averted
                gate_reason = gaze_result.gate_reason
                eye_width_px = gaze_result.eye_width_px
                raw_iris_yaw = gaze_result.raw_iris_yaw_deg
            else:
                # LOST_KALMAN: no fresh crop this frame, so no new gaze
                # attempt either - head-only fallback only, same reasoning
                # as the head-pose-only script for why this state skips it.
                gaze = head_only_gaze
                source = "head"
                iris_fixating = False
                geometric = None
                iris_offset = None
                eyes_averted = False
                gate_reason = eye_width_px = raw_iris_yaw = None

            sees_robot = geometric is not None and geometric.sees_robot
            direct_contact = geometric is not None and geometric.direct_contact
            has_geometric = geometric is not None and geometric.distance_m is not None
            # Phase 2 (the real geometric cone test) drives the label
            # whenever it has a distance estimate to work with - it's
            # strictly more accurate than the flat phase-1 threshold, which
            # is only a fallback for frames where phase 2 couldn't run at
            # all (no confident reference pixel/distance this frame).
            is_looking = sees_robot if has_geometric else gaze <= args.aware_threshold_deg
            if is_looking:
                looking_frames += 1
            if sees_robot:
                sees_robot_frames += 1
            if direct_contact:
                direct_contact_frames += 1
            if eyes_averted:
                eyes_averted_frames += 1

            overlay.is_looking = is_looking
            overlay.clear_look = direct_contact
            overlay.eyes_averted = eyes_averted

            # Same rule as human_awareness.adapters.person_detection_to_cue:
            # only an ACTIVE track whose phase-2 decision actually ran. The
            # flat-threshold fallback above stays a display-only label.
            if t.state == ACTIVE and has_geometric:
                awareness_cues[t.track_id] = AwarenessCue(
                    sees_robot=sees_robot, source=source, clear=sees_robot and direct_contact
                )
                awareness_cue_frames += 1

            pending_rows.append((t, overlay, {
                "frame": frame_count, "timestamp_s": timestamp_s,
                "track_id": t.track_id, "state": t.state,
                "bbox": [x1, y1, x2, y2], "head_pose_valid": True,
                "head_yaw_deg": yaw, "head_pitch_deg": pitch, "bearing_deg": bearing,
                "head_only_gaze_robot_deg": head_only_gaze, "gaze_robot_deg": gaze, "gaze_source": source,
                "iris_fixating": iris_fixating,
                "distance_m": geometric.distance_m if geometric is not None else None,
                "theta_to_robot_deg": geometric.theta_to_robot_deg if geometric is not None else None,
                "sees_robot": sees_robot, "direct_contact": direct_contact,
                "iris_offset": iris_offset, "eyes_averted": eyes_averted, "is_looking": is_looking,
                "gaze_gate_reason": gate_reason, "eye_width_px": eye_width_px, "raw_iris_yaw_deg": raw_iris_yaw,
            }))

        # Every published track, LOST_GALLERY included (no cue), so its state
        # keeps decaying while it's gone and carries on if ReID brings it back.
        published_ids = {t.track_id for t in published}
        # Same as awareness_node with human_tracking's merged_track_ids.
        if not args.no_awareness_merge:
            for young_id, survivor_id in tracker.merged_ids.items():
                if young_id not in published_ids and awareness.merge(young_id, survivor_id):
                    awareness_merges.append((frame_count, young_id, survivor_id))
        estimates = {tid: awareness.observe(tid, timestamp_s, awareness_cues.get(tid)) for tid in published_ids}
        awareness.prune(published_ids)

        traj_rows = {}
        if trajectory is not None:
            for young_id, survivor_id in tracker.merged_ids.items():
                if young_id not in published_ids and trajectory.merge(young_id, survivor_id):
                    course_hysteresis.merge(young_id, survivor_id)
                    traj_merges.append((frame_count, young_id, survivor_id))
            for t, _overlay, _row in pending_rows:
                measurement, posture = None, ""
                if t.state == ACTIVE:
                    measurement = keypoints_measurement(
                        t.last_keypoints, t.kalman.bbox, traj_intrinsics, traj_pose, Transform.identity(),
                        traj_noise, 0.40, 1.70, 0.3, args.torso_length_prior_m,
                    )
                    posture = leg_evidence(t.last_keypoints, traj_intrinsics, traj_pose.rotation, posture_params)
                est = trajectory.update(t.track_id, timestamp_s, measurement, posture)
                raw_course = collision.assess_estimate(est, static_robot, **collision_args)
                course = course_hysteresis.update(t.track_id, timestamp_s, raw_course)
                traj_rows[t.track_id] = {
                    "position_xy": [round(est.x, 3), round(est.y, 3)] if est.position_valid else None,
                    "position_std_m": round(est.std_m, 3) if est.position_valid else None,
                    "position_method": est.method or None,
                    "velocity_xy": [round(est.vx, 3), round(est.vy, 3)] if est.velocity_valid else None,
                    "velocity_std_mps": round(est.velocity_std_mps, 3) if est.velocity_valid else None,
                    "heading_deg": round(float(np.degrees(est.heading_rad)), 1) if est.heading_valid else None,
                    "seated": est.seated if est.position_valid else None,
                    "on_collision_course": course.on_course if course.valid else None,
                    "raw_on_collision_course": raw_course.on_course if raw_course.valid else None,
                    "in_robot_path": course.in_path if est.position_valid else None,
                    "min_separation_m": round(course.min_separation_m, 2) if course.valid else None,
                    "time_to_min_separation_s": round(course.time_to_min_s, 1) if course.valid else None,
                }
            trajectory.prune(published_ids)
            course_hysteresis.prune(published_ids)

        # Same as availability_node: keypoints and head pitch of ACTIVE tracks only.
        avail_rows = {}
        for young_id, survivor_id in tracker.merged_ids.items():
            if young_id not in published_ids:
                phones.merge(young_id, survivor_id)
                carry.merge(young_id, survivor_id)
                conversation.merge(young_id, survivor_id)
                hurry.merge(young_id, survivor_id)
                availability.merge(young_id, survivor_id)
        in_conversation = conversation.update(timestamp_s, {
            t.track_id: person_from_view(row["distance_m"], row["bearing_deg"], row["head_yaw_deg"])
            if t.state == ACTIVE and row["head_pose_valid"] and row.get("distance_m") else None
            for t, _overlay, row in pending_rows
        })
        for t, _overlay, row in pending_rows:
            kps = t.last_keypoints if t.state == ACTIVE and len(t.last_keypoints) else None
            pitch = row["head_pitch_deg"] if t.state == ACTIVE else None
            factors = phones.update(t.track_id, timestamp_s, kps, pitch)
            velocity = traj_rows.get(t.track_id, {}).get("velocity_xy")
            speed = float(np.hypot(*velocity)) if velocity is not None else None
            factors += carry.update(t.track_id, timestamp_s, kps, pitch, speed)
            factors += in_conversation.get(t.track_id, ())
            factors += hurry.update(t.track_id, timestamp_s, speed, traj_rows.get(t.track_id, {}).get("velocity_std_mps"))
            judged = kps is not None and body_frame(kps, phones.params.min_keypoint_conf) is not None
            est = availability.observe(t.track_id, timestamp_s, factors if judged else None)
            avail_rows[t.track_id] = {
                "availability_value": round(est.value, 4),
                "availability_confidence": round(est.confidence, 4),
                "availability_factors": list(est.factors),
            }
        phones.prune(published_ids)
        carry.prune(published_ids)
        conversation.prune(published_ids)
        hurry.prune(published_ids)
        availability.prune(published_ids)

        for t, overlay, row in pending_rows:
            estimate = estimates[t.track_id]
            overlay.awareness = (estimate.value, estimate.confidence)
            draw_person(annotated, overlay)
            if export_file is not None:
                row["awareness_value"] = estimate.value
                row["awareness_confidence"] = estimate.confidence
                row.update(traj_rows.get(t.track_id, {}))
                row.update(avail_rows.get(t.track_id, {}))
                export_file.write(json.dumps(row) + "\n")

        writer.write(annotated)
        frame_count += 1

    if export_file is not None:
        export_file.close()
    writer.release()
    elapsed = time.time() - t_start
    print(f"Processed {frame_count} frames in {elapsed:.1f}s ({frame_count / elapsed:.1f} fps)")
    print(f"Track-frames with a valid head pose: {tracked_pose_frames}")
    print(f"Of those, iris was fixating: {fixating_frames}, iris actually sourced gaze: {iris_sourced_frames}")
    print(
        f"Labeled 'LOOKING AT ROBOT' (phase-2 sees_robot when a distance estimate was available, "
        f"else the flat phase-1 gaze_robot_deg <= {args.aware_threshold_deg}deg fallback): {looking_frames}"
    )
    print(f"sees_robot: {sees_robot_frames}, direct_contact: {direct_contact_frames}")
    print(f"Frames with eyes judged averted (iris-position veto): {eyes_averted_frames}")
    print(f"Track-frames that fed awareness a cue: {awareness_cue_frames}")
    print(f"Awareness merges (frame, young id -> surviving id): {awareness_merges}")
    if trajectory is not None:
        print(f"Trajectory merges (frame, young id -> surviving id): {traj_merges}")
        print(f"Trajectory rejections: {trajectory.rejections}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
