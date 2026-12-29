# CLAUDE.md

Context index for the HumanAwareness project. This file stays short — it only
tracks *what exists* and *where to read about it*. Detailed context for each
logical part lives in `docs/context/`.

## Project

A ROS2 system that estimates whether a human is aware of a robot's presence
(human awareness detection), built incrementally as a multi-package ROS2
workspace under `src/`.

## Reference

- **design doc** — full transcription of the project's design presentation
  (model candidates/pros/cons/decisions for every stage, the target
  pipeline architecture, parameter reference, and data-adapter contracts) —
  the source the "Parts" below were built from, including what isn't
  built yet ("C · Mediu"/environment, and everything in "D · Agregare"/
  aggregation except awareness and availability). See `docs/context/design_doc.md`.
- **requirements** — the thesis requirements list (AW awareness 1-16, then
  geometry/trajectory, availability, willingness, environment and
  cooperation score), each with its implementation status. See
  `docs/context/requirements.md`.

## Workflow (how this file is maintained)

- Each new logical part (a package, node, algorithm, or pipeline stage) gets
  its own context file at `docs/context/<part>.md` describing: what it does,
  why it exists, key design decisions, inputs/outputs, and dependencies.
- This file (`CLAUDE.md`) only gets a one-line entry per part, linking to its
  context file — never the full details inline.
- `README.md` gets updated alongside with a user-facing summary of what was
  added and how to launch/run it.

## Parts

- **bbox + keypoints detection** — monocular RGB person detection via
  YOLO26-pose (`human_perception` node, `human_awareness_msgs` interfaces).
  See `docs/context/bbox_keypoints.md`.
- **human tracking / ReID** — persistent identity across occlusion
  (Kalman motion + OSNet appearance matching, camera rotation from tf
  compensated), wired into a ROS2 node (`human_tracking` package,
  `human_tracking_node`). See `docs/context/human_tracking.md`.
- **head pose relative to the robot** — per-tracked-person head
  orientation via 6DRepNet360 (ray-relative), turned into a true 3D
  "facing the camera" angle (`human_head_pose` package,
  `head_pose_node`). See `docs/context/head_pose.md`.
- **iris / gaze relative to the robot** — MediaPipe Face Landmarker gates,
  MobileGaze estimates eye direction, fused with head pose (iris takes
  priority once fixating and plausible) into the final "facing the robot"
  angle; two levels: robot in view (`sees_robot`) and a clear look
  (`direct_contact`, eyes checked) (`human_gaze` package, `gaze_node`). See `docs/context/gaze.md`.
- **manual labeling / review tool** — frame-by-frame ground-truth labeling
  for the gaze/awareness "looking at the robot" signal (head-pose-only or
  full gaze/iris predictions), scored against exported predictions
  (`scripts/label_review_tool.py`, `scripts/score_predictions.py`). See
  `docs/context/labeling_tool.md`.
- **geometry + trajectory** — each tracked person's floor position in a
  world frame (`odom` via tf, or a static rig), Kalman-filtered per
  track_id with along-ray uncertainty, velocity/heading over a 2 s window,
  implausible jumps rejected, collision course vs. the robot's planned
  path (requirements G1-G4; `human_trajectory` package, `trajectory_node`,
  between gaze and awareness). See `docs/context/trajectory.md`. G5
  (camera-motion compensation from tf) is in tracking.
- **awareness over time** — first piece of stage D: a per-track_id value +
  confidence for "knows the robot is there", rising while `sees_robot`
  holds and fading over `tau_awareness_s` (`human_awareness` package,
  `awareness_node`). See `docs/context/awareness.md`.
- **availability over time** — second piece of stage D: a per-track_id
  value + confidence for "can react right now", lowered by named, weighted
  factors (phone at the ear / in hand, carrying, pushing a cart, in a
  conversation, in a hurry), changing over `tau_availability_s`; the pipeline's final
  output (`human_availability` package, `availability_node`, after
  awareness). See `docs/context/availability.md`.
- **live visualization** — annotated camera view for a live/ROS run: pairs
  the camera image with the final per-person output by exact stamp and
  publishes it with bbox/id/looking/awareness drawn on, sharing its drawing
  code with the full-chain video script (`human_visualization` package,
  `visualization_node`). See `docs/context/visualization.md`.

<!--
Template for new entries:
- **<part name>** — one-line description. See `docs/context/<part>.md`.
-->
- **bringup (whole pipeline in one launch)** — starts all eight stages plus
  an optional webcam and `rqt_image_view` window, with one `image_topic`
  remap for every stage (`human_awareness_bringup` package,
  `full_pipeline.launch.py`). See `docs/context/bringup.md`.
- **run recorder (debug logs from live runs)** — `record:=true` saves each
  live run to its own folder (processed frames, annotated video, per-person
  predictions in the review tool's format, /rosout, node params, git
  commit), a rosbag of tf/odom/plan/camera_info and every stage's output
  (for replaying trajectory and awareness), plus problem markers dropped
  live with `ros2 run human_run_recorder mark`; earlier runs are compressed (H.264, gzip),
  never deleted, when a new one starts (`human_run_recorder` package,
  `run_recorder_node`). See `docs/context/run_recorder.md`.
