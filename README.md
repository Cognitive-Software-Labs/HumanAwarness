# HumanAwareness

A ROS2 system that estimates whether a human is aware of a robot's presence
(human awareness), built as a multi-package ROS2 workspace.

See `CLAUDE.md` for a running index of what's been built, and
`docs/context/` for the detailed design notes behind each part.

## Status

- **bbox + keypoints detection** — monocular RGB person detection (bbox +
  COCO-17 keypoints) via YOLO26-pose. See `docs/context/bbox_keypoints.md`.
- **human tracking / ReID** — persistent identity across brief occlusion
  or leaving/re-entering frame (Kalman motion + OSNet appearance matching,
  fused with a keypoint-derived body-orientation signal so a reappearance
  at a different facing direction isn't missed), wired into a ROS2 node
  (`human_tracking_node`). See `docs/context/human_tracking.md`.
- **head pose relative to the robot** — per-tracked-person head
  orientation (6DRepNet360), turned into a single "facing the camera"
  angle: the true 3D angle (yaw and pitch) between the head and the
  direction to the camera, wired into a ROS2 node (`human_head_pose`
  package, `head_pose_node`). See `docs/context/head_pose.md`.
- **iris / gaze relative to the robot** — MediaPipe Face Landmarker gates
  (eye size, blink, blur, head-turn range), MobileGaze estimates eye
  direction, fused with head pose into the final "facing the robot" angle
  (iris takes over once a fixation is confirmed and plausible, head-only
  otherwise), wired into a ROS2 node (`human_gaze` package, `gaze_node`).
  See `docs/context/gaze.md`.
- **manual labeling / review tool** — frame-by-frame ground-truth labeling
  for gaze/awareness and ReID identity against real footage, scored
  against exported predictions for precision/recall and false-merge/
  ID-switch counts. See `docs/context/labeling_tool.md`.
- **geometry + trajectory** — each tracked person's position on the floor
  in `odom` (camera pose from tf, so the robot's own motion is taken out),
  Kalman-filtered per track_id, with velocity and heading over the last
  2 s, implausible jumps rejected, and a flag for people on a collision
  course with the robot's planned path (`human_trajectory` package,
  `trajectory_node`). Tracking compensates the camera's rotation (from tf)
  so a robot turn keeps IDs. See `docs/context/trajectory.md`.
- **awareness over time** — the first per-person state (stage D): for each
  track_id, a value + confidence for "knows the robot is there", rising
  within about a second while the gaze stage says the person sees the
  robot, held for 4 s afterwards and then fading with a ~14 s half-life
  (from memory research), and kept across LOST/ReID gaps
  (`human_awareness` package, `awareness_node`). See
  `docs/context/awareness.md`.
- **live visualization** — the live counterpart of `test_output/`'s
  annotated videos: the camera image with each person's bbox, id,
  looking label and awareness bar drawn on, published as a ROS image topic
  to watch in `rqt_image_view` / RViz2 / Foxglove (`human_visualization`
  package, `visualization_node`). See `docs/context/visualization.md`.
- **run recorder** — `record:=true` keeps each live run (video, per-person
  numbers, logs, params, problem markers, and a rosbag of tf/odometry/plan
  and every stage's output for replaying trajectory and awareness) in its
  own folder, ready for the review tool (`human_run_recorder` package). See
  `docs/context/run_recorder.md`.

## Setup

`human_perception` needs `ultralytics`/`torch`, which don't mix cleanly
with ROS2's apt-installed, NumPy-1.x-compiled `cv_bridge`/`python3-opencv`.
Use a venv built with `--system-site-packages` so it can still see those,
and build with `python3 -m colcon build` (not plain `colcon build`) so the
venv's interpreter — not the system one — ends up in the generated node
script. See `docs/context/bbox_keypoints.md` for why.

```bash
source /opt/ros/<distro>/setup.bash   # e.g. jazzy

# ROS2 deps for the custom message package
rosdep install --from-paths src --ignore-src -r -y

# venv for the Python deps human_perception + human_tracking need
# (ultralytics, gdown for OSNet weights, etc.)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r src/human_perception/requirements.txt
pip install -r src/human_tracking/requirements.txt
pip install -r src/human_head_pose/requirements.txt
# human_gaze's mediapipe dependency needs a non-standard install - see
# src/human_gaze/requirements.txt for why (a plain `pip install -r` would
# break cv_bridge the same way ultralytics/numpy did for human_perception):
pip install --no-deps mediapipe
pip install "protobuf>=4.25.3,<5"

# Build — must run via the venv's python so colcon bakes in the right
# interpreter (a bare `colcon build` always uses system Python here)
python3 -m colcon build --symlink-install
source install/setup.bash
```

Each new shell needs both `source /opt/ros/<distro>/setup.bash` and
`source .venv/bin/activate` (in that order) before `source
install/setup.bash`.

### Running offline (no wifi)

Every model is downloaded on first use and cached under `~/.cache/human_*`
(about 150 MB in total; the `.venv` with torch/CUDA is the big part, ~5.7 GB).
Fetch them all once while online:

```bash
python3 scripts/download_models.py            # add --extras for yolo26s-pose + OSNet-AIN
```

After that the whole pipeline runs with no network. To move it to a machine
that has never been online, copy `~/.cache/human_perception`,
`human_tracking`, `human_head_pose` and `human_gaze` over (same paths), plus
a `.venv` built with the same Python version. The detection node sets
`YOLO_OFFLINE=1` itself; for the no-ROS test scripts, `export YOLO_OFFLINE=1`
avoids Ultralytics' online check stalling on a network without internet.

## Launch

### Everything at once

```bash
ros2 launch human_awareness_bringup full_pipeline.launch.py viewer:=true
```

Starts all eight stages below plus, with `viewer:=true`, a window showing what
the robot sees with each person's box, id, LOOKING / NOT LOOKING and
awareness drawn on. Other arguments:
- `image_topic:=/your/camera/topic` if the robot's camera doesn't publish on
  `/camera/image_raw`.
- `webcam:=true` to use a laptop webcam (`webcam_device:=N` to pick one).
- `robot_rig_file:=...` for your robot's calibration.
- `world_frame:=odom|map|none` and `ground_frame:=...` for where people's
  positions go (default `odom` via tf; `none`, the default with
  `webcam:=true`, uses the static camera height/tilt instead).
- `record:=true` to save the run for debugging (see "Recording a live run"
  below).

The window needs a screen. On a robot without one, leave `viewer` off and
run the viewer on a laptop on the same network with the same
`ROS_DOMAIN_ID`:
`ros2 run rqt_image_view rqt_image_view /human_visualization/debug_image`.
To use a custom yaml for one stage, launch that stage's own launch file
below instead (details: `docs/context/bringup.md`).

### bbox + keypoints detection

```bash
ros2 launch human_perception bbox_keypoints.launch.py
```

Defaults to subscribing on `/camera/image_raw` and publishing
`human_perception/detections` (`human_awareness_msgs/PersonDetectionArray`).

Override all params with your own yaml file:

```bash
ros2 launch human_perception bbox_keypoints.launch.py \
  params_file:=/path/to/my_params.yaml
```

Or tweak a couple of params directly via `ros2 run` (bypasses the launch
file, useful for quick testing):

```bash
ros2 run human_perception bbox_keypoints_node --ros-args \
  -p image_topic:=/my_camera/image_raw -p device:=cuda:0
```

(Default params live in `src/human_perception/config/bbox_keypoints.yaml`.)
For multiple people close together (e.g. seated at a table, bodies
overlapping from the camera's angle), `model_path:=yolo26s-pose.pt` +
`imgsz:=1280` measurably helped detect/separate them on real test footage —
see `docs/context/human_tracking.md`'s multi-person validation for the
actual numbers and why that combination (not just "bigger is always
better") was the one that won. Not adopted as the default - it's a
compute/accuracy tradeoff only the target hardware's capability can decide.

### human tracking / ReID

```bash
ros2 launch human_tracking human_tracking.launch.py
```

Subscribes to the raw camera image (`image_topic`, default
`/camera/image_raw`) *and* `human_perception`'s detections
(`detections_topic`, default `human_perception/detections`) — run both
nodes together, since the tracker needs actual pixel crops for ReID, not
just boxes. Publishes `human_tracking/tracked_detections`
(`human_awareness_msgs/PersonDetectionArray`, reusing the same message
type `human_perception` uses, with `track_id`/`state` populated for every
currently-confirmed identity).

```bash
ros2 launch human_tracking human_tracking.launch.py \
  params_file:=/path/to/my_params.yaml
```

```bash
ros2 run human_tracking human_tracking_node --ros-args \
  -p device:=cuda:0 -p reid_threshold:=0.6
```

Camera-motion compensation: the camera's rotation between frames is read
from tf (`world_frame`, default `odom`, at each image stamp) and every
track's box is moved by it before matching, so a robot turn or head pan
doesn't lose people or mint new IDs. Without tf it warns once and runs
without; `world_frame:=none` (a launch argument) turns it off.

`device` controls the OSNet ReID embedder (`cpu` by default); `cuda:0`
gives a 5-7x speedup with identical tracking results if a GPU is
available. (Default params live in
`src/human_tracking/config/human_tracking.yaml`; see
`docs/context/human_tracking.md` for what each one trades off.)

### head pose relative to the robot

```bash
ros2 launch human_head_pose human_head_pose.launch.py
```

Subscribes to the raw camera image (`image_topic`, default
`/camera/image_raw`) *and* `human_tracking`'s tracked detections
(`detections_topic`, default `human_tracking/tracked_detections`) — run all
three nodes together. Publishes `human_head_pose/head_poses`
(`human_awareness_msgs/PersonDetectionArray` again, with
`head_yaw_deg`/`head_pitch_deg`/`head_roll_deg`/`bearing_deg`/
`gaze_robot_deg` populated per detection — see `docs/context/head_pose.md`
for what each means). `gaze_robot_deg` is the unsigned 3D angle, 0..180,
between where the head points (yaw and pitch) and the direction from the
head to the camera: 0 = facing the camera, wherever the person is in the
frame. (Until 2026-11-30 it was the signed 2D `head_yaw_deg -
bearing_deg`.) Only ACTIVE
tracks (and untracked detections) get a head pose: `LOST_KALMAN`/
`LOST_GALLERY` tracks carry their last match's keypoints, so they pass
through with `head_pose_valid` false.

```bash
ros2 launch human_head_pose human_head_pose.launch.py \
  params_file:=/path/to/my_params.yaml
```

```bash
ros2 run human_head_pose head_pose_node --ros-args \
  -p device:=cuda:0 -p camera_hfov_deg:=78.0
```

The lens model comes from the camera's `CameraInfo` (by default the
`camera_info` topic next to the image topic; `plumb_bob`,
`rational_polynomial` and `equidistant`/fisheye are supported), or from a
calibration YAML via `-p camera_info_file:=...`. Until one of those is
available, `camera_hfov_deg` (default 70°) is used as a plain pinhole, which
is wrong for wide or fisheye lenses; the node logs which model is in use.
Set `image_is_rectified:=true` if the image topic is already rectified. The
same parameters exist on `gaze_node`, and `full_pipeline.launch.py
camera_info_topic:=...` sets the topic for both. (Default params live in
`src/human_head_pose/config/human_head_pose.yaml`; see the "Camera model"
section of `docs/context/gaze.md`.)

### iris / gaze relative to the robot

```bash
ros2 launch human_gaze human_gaze.launch.py
```

Subscribes to the raw camera image *and* `human_head_pose`'s output
(`detections_topic`, default `human_head_pose/head_poses`) — run all four
nodes together; gaze is only attempted for a detection whose head pose is
already valid, and never for a `LOST_*` track. Publishes `human_gaze/gazes`
(`human_awareness_msgs/PersonDetectionArray` again, with `gaze_robot_deg`
now fused from iris whenever `gaze_source` is `"iris"`, plus
`iris_valid`/`iris_fixating`/`iris_yaw_deg` — see `docs/context/gaze.md`
for what each means and why iris only ever fully replaces head pose, never
partially blends with it).

Also publishes the phase-2 geometric decision (`distance_m`,
`distance_method`, `theta_to_robot_deg`, `sees_robot`, `direct_contact`) —
a real robot-sized cone test at the person's estimated distance, replacing
a flat threshold on `gaze_robot_deg`, and accounting for the camera not
necessarily being mounted exactly at the robot's own center.
`theta_to_robot_deg` is the 3D angle (yaw and pitch) between the fused
head/iris direction and the direction from the person to the robot's
centre; `gaze_robot_deg` is the same kind of angle to the camera, which is
what the flat `aware_threshold_deg` fallback uses when no distance can be
estimated.

The two booleans are two levels of looking. `sees_robot` means the robot is
in the person's field of view, peripheral vision included (head within about
50° of it). `direct_contact` means a clear look at it: within 30°, with eyes
that are open, big enough to read, not behind sunglasses
(`dark_lens_max_ratio`) and centred on the camera (`iris_veto_max_offset`,
lower is stricter). Awareness rises fast only on a
clear look. On 11 hand-labeled phone clips: looking 93% precision / 87%
recall, clear look 96% / 45% (small or far eyes can't be confirmed) — see
`docs/context/gaze.md`'s "Two levels".

Physical rig calibration (camera height/tilt/mounting offset, robot
radius) lives in its own file, `src/human_gaze/config/robot_rig.yaml` —
loaded automatically alongside `human_gaze.yaml` by the launch file above,
kept separate specifically so setting up a new robot only means filling in
that one small, heavily-commented file:

```bash
ros2 launch human_gaze human_gaze.launch.py \
  robot_rig_file:=/path/to/my_robot_rig.yaml
```

**Every value in `robot_rig.yaml` is a placeholder, not a real
calibration** — see `docs/context/gaze.md`'s "Design decisions: Phase 2"
before trusting `sees_robot`/`direct_contact` on anything but relative
comparisons.

```bash
ros2 launch human_gaze human_gaze.launch.py \
  params_file:=/path/to/my_params.yaml
```

```bash
ros2 run human_gaze gaze_node --ros-args \
  -p device:=cuda:0 -p min_eye_px:=15.0
```

`min_eye_px` (design doc's recommended default was 20px; this project's
own default is now 12px, lowered against real handheld footage — see
`docs/context/gaze.md`'s "Empirical validation") and `head_only_extra_deg`
(design doc's default 15°, this project's now 35° after scoring against
labeled footage) were
both measured stricter/looser in practice than they looked on paper —
check that section before trusting either default on your own camera.
A head-only frame looking more than 30° below the robot
(`head_only_max_below_deg`: a phone, the table) never counts as seeing it;
on the first labeled R1 clip that removed 59 of 158 false "looking" frames
at no cost on the phone clips.
Super-resolving the head crop before the eye stage (SwinIR / Real-ESRGAN via
`spandrel`) was tested and is off by default: it didn't make the eye stage
usable at 4-5 m, and the GAN model invents eye detail. To try it offline:
`pip install spandrel`, put a checkpoint in `~/.cache/human_gaze/sr/`, and
pass `--head-upscaler <path.pth>` to
`scripts/test_tracking_head_pose_and_gaze_on_video.py`.
(Default params live in `src/human_gaze/config/human_gaze.yaml`.)

### geometry + trajectory (position, velocity, heading)

```bash
ros2 launch human_trajectory human_trajectory.launch.py                    # positions in odom, via tf
ros2 launch human_trajectory human_trajectory.launch.py world_frame:=none  # no tf: static rig (webcam)
```

Subscribes to `gaze_node`'s output (`human_gaze/gazes`) and publishes
`human_trajectory/people`: the same messages with each tracked person's
position on the floor (`position_x/y`, in the array's `position_frame`),
`velocity_x/y`, `speed_mps` and `heading_deg`.

- The camera's pose comes from tf at each frame's stamp: camera ->
  `ground_frame` (`base_footprint`, on the floor) -> `world_frame`
  (`odom`). The robot's own motion is taken out, so a person standing still
  stays still while the robot drives.
- Distance comes from the ankles on the floor, else shoulder width, else
  bbox height.
- Each `track_id` has a Kalman filter that trusts the bearing far more
  than the range. Velocity and heading are taken over the last 2 s, and
  heading is only reported above 0.15 m/s.
- A measurement more than 15 m away, or more than 2 m from where the person
  was expected, is rejected.
- Fields are only valid on a frame where the person was actually measured.
- Collision course: each person's motion is run against the robot's
  planned path (`nav_msgs/Path` on `path_topic`, default Nav2's `/plan`)
  over the next 5 s, or against the robot's own motion from tf without a
  plan. Sets `on_collision_course`, `in_robot_path` (standing in the
  robot's way), `min_separation_m` and `time_to_min_separation_s`;
  `robot_motion_source` on the array says what the robot's motion came
  from. Unknown until the person has a velocity (1 s); a person only
  counts as moving when the speed clears its own noise (3 standard errors,
  `velocity_std_mps`) and stays under 3 m/s.

The full-chain video script runs this stage offline on a static rig and
exports positions, velocities and collision flags per row
(`--camera-info-file` for a calibrated or fisheye lens).

**R1 lens:** the R1 publishes no `camera_info`, and the 70° pinhole
fallback made every R1 distance about twice too long. Use the estimated
fisheye model (found from straight lines in its footage; replace with a
checkerboard calibration when possible):

```bash
ros2 launch human_awareness_bringup full_pipeline.launch.py \
    camera_info_file:=$(ros2 pkg prefix human_gaze)/share/human_gaze/config/r1_camera_info.yaml
```

Without tf (`world_frame:=none`) it uses `camera_height_m` /
`camera_pitch_deg` from `robot_rig.yaml`, positions in `camera_ground`.
Details and parameters: `docs/context/trajectory.md`
(`src/human_trajectory/config/human_trajectory.yaml`).

```bash
PYTHONPATH=src/human_trajectory python3 -m pytest src/human_trajectory/test -q
```

### awareness over time

```bash
ros2 launch human_awareness human_awareness.launch.py
```

Subscribes to `trajectory_node`'s output (`gazes_topic`, default
`human_trajectory/people`: gaze's output with positions added) — run it
after the five nodes above, or set `gazes_topic:=human_gaze/gazes` to skip
the trajectory stage. Publishes
`human_awareness/awareness`: the same `PersonDetectionArray`, one message
per input message with the same header, with `awareness_value` and
`awareness_confidence` (both 0..1) filled in for every tracked person,
LOST ones included.

- `awareness_value` rises fast during a clear look (`direct_contact`), and
  slowly, to at most 0.7, while the robot is only in view (`sees_robot`)
  and, after they stop, holds for `forget_delay_s` (4 s) and then fades
  over `tau_awareness_s` (20 s). A new person
  starts at 0.5 ("don't know"), and someone the camera can't see drifts
  back to 0.5, never to 0.
- `awareness_confidence` says how much recent observation backs the
  value: 0 for a new or long-unseen person. Ignore the value when it's low
  (the design doc uses 0.3).
- Iris-sourced decisions count double head-only ones.
- Only fresh observations count: an ACTIVE track with a valid head pose
  and a phase-2 decision.

The state is kept per `track_id` while `human_tracking` still publishes
it, so it carries on when ReID brings a person back. When tracking
merges a just-created ID into an older one (listed in the message's
`merged_track_ids`), the new ID's evidence moves onto the older identity
instead of being dropped. Time comes from the
message stamps, so a recorded bag gives the same result at any playback
speed. Unstamped input (stamp 0) is timed by arrival instead. A message
delivered out of order is dropped, and a jump back of more than 1 s (a
looping bag) resets the state. See `docs/context/awareness.md` for the
model, its parameters (`src/human_awareness/config/human_awareness.yaml`)
and how it behaves on the labeled clip.

Besides sightings, awareness also takes a raised-hand gesture toward the
robot (3 frames), a weak movement reaction (slowing down or stepping aside
while the robot approaches) and a weak "robot is close and moving" prior.
The last two need the robot's odometry (`odom_topic`, default `odom`; ""
turns them off). Each source's weight is in
`src/human_awareness/config/fusion_weights.yaml` (`fusion_weights_file`
to use another file). The output also carries
`awareness_evidence_source` and `awareness_evidence_age_s`.

```bash
ros2 run human_awareness awareness_node --ros-args -p tau_awareness_s:=30.0 -p forget_delay_s:=6.0
```

Unit tests for the core (no ROS needed):

```bash
PYTHONPATH=src/human_awareness python3 -m pytest src/human_awareness/test -q
```


### availability over time

```bash
ros2 launch human_availability human_availability.launch.py
```

Subscribes to `human_awareness/awareness` and publishes
`human_availability/people`: the same `PersonDetectionArray` with
`availability_value`, `availability_confidence` (both 0..1) and
`availability_factors` (the active factors by name) for every tracked
person. This is the pipeline's final output; the visualization and the run
recorder read it.

- Availability says whether the person can react right now: 0 = fully
  occupied, 1 = free. A new person starts at 0.5 / 0.
- Factors so far: `phone_at_ear` (one hand held against the side of the
  head at cheek/jaw height, elbow down, forearm roughly vertical, for
  1.5 s; a hand on the chin, a raised fist, a stretch or both hands at the
  head don't count) and `phone_in_hand` (a hand in front of the torso on a
  bent arm, head pitched down, for 1 s). Each one lowers the target by its
  weight (0.5 / 0.7).
- Optional phone-box confirmation: `object_detection:=true
  object_weights:=<path to a YOLO detect .pt>` subscribes to the camera
  image and runs a COCO detector; a "cell phone" box at the hand shortens
  the hold to 0.5 s. No box never vetoes. Off by default; the weights are
  never downloaded automatically.
- `carrying` (both hands holding a load in front, wrists apart and steady,
  while walking, for 1.5 s; or a suitcase at the hands, with the object
  detector on and `suitcase` added to its `object_classes`) lowers it by
  0.3; `pushing_cart` (side-on, both arms straight forward to hip height
  while walking, 1.5 s) by 0.4. A backpack or a handbag doesn't count.
  Standing still, seated or turned away is "can't tell", never carrying.
- `in_conversation` (two people within 2 m, each facing the other within
  60°, for 2 s) lowers it by 0.4; `in_hurry` (speed clearly above 1.82 m/s,
  1.4 × a 1.3 m/s walking norm, for 2 s) by 0.5.
- The value moves toward that target over `tau_availability_s` (4 s).
  With no factor it moves toward 0.8, not 1.0: every cue is "can't tell"
  on many frames, so "no factor seen" doesn't mean free.
- Someone who can't be judged (LOST, shoulders hidden) drifts back to 0.5.

Parameters: `src/human_availability/config/human_availability.yaml`.
Details: `docs/context/availability.md`.

```bash
cd src/human_availability && python -m pytest test
```

### live visualization (see what the robot sees)

```bash
ros2 launch human_visualization human_visualization.launch.py
```

Subscribes to the camera image (`image_topic`, default `/camera/image_raw`)
and the pipeline's final output (`detections_topic`, default
`human_availability/people`). It publishes `human_visualization/debug_image`:
the camera frame each result was computed on, with the same overlay as the
full-chain video script. That's the bbox and `id N` (green, or orange
"predicted" while the tracker coasts on Kalman), LOOKING AT ROBOT /
NOT LOOKING, the awareness value + bar, and a top-left people count and
pipeline lag. It runs no models.

Watch it live:

```bash
ros2 run rqt_image_view rqt_image_view /human_visualization/debug_image
```

(or add an Image display in RViz2, or open it in Foxglove through
`foxglove_bridge`). Record a session to look at or score later:

```bash
ros2 bag record /camera/image_raw /human_visualization/debug_image /human_availability/people
```

To see one stage alone, point it at that stage's topic, e.g.
`-p detections_topic:=human_tracking/tracked_detections -p show_gaze:=false
-p show_awareness:=false` for tracking ids only. If the chain is slow and the
node warns that detections are older than its buffer, raise
`image_buffer_size` (default 60 frames). Params:
`src/human_visualization/config/human_visualization.yaml`.

Unit tests (no ROS needed):

```bash
PYTHONPATH=src/human_visualization python3 -m pytest src/human_visualization/test -q
```

### Running on a live camera

Every node takes its frames from `/camera/image_raw`, so a live camera
just means running a camera driver that publishes there, e.g.:

```bash
ros2 run usb_cam usb_cam_node_exe --ros-args -r image_raw:=/camera/image_raw
```

Then start the five pipeline nodes above and the visualization. Notes:

- Raw `sensor_msgs/Image` only, not `CompressedImage`.
- The nodes subscribe with default (reliable) QoS. A driver that publishes
  best-effort (sensor-data QoS) is silently never received: check with
  `ros2 topic info -v /camera/image_raw`.
- At 30 fps, about 11% of frames are dropped along the chain (see
  `docs/context/visualization.md`). The design doc targets ~10-15 fps.
- Publish a calibrated `CameraInfo` for your camera (or set
  `camera_info_file`), and set `robot_rig.yaml` to your robot.
- Packages are installed as copies, not symlinks, even with
  `--symlink-install` here: rebuild after editing a node.

### Recording a live run (for debugging later)

```bash
ros2 launch human_awareness_bringup full_pipeline.launch.py record:=true viewer:=true
```

Saves the run to `~/human_awareness_runs/<date_time>/` (`runs_dir:=`,
`run_name:=` to change): `camera.mkv` (the frames the pipeline processed),
`annotated.mkv` (overlay + each person's head yaw, gaze source, angle to the
robot, distance, iris offset and why iris did or didn't run),
`predictions.jsonl`, `markers.jsonl`, `rosout.log`, `params.yaml`,
`meta.json` (git commit, fps, frame count) and `bag/`, a rosbag of tf,
odometry, the plan, camera_info and every stage's output (no images). Stop
with Ctrl+C; the videos stay readable even if the run crashes.

The bag lets a run be replayed through the stages after the image models,
e.g. trajectory with changed parameters, side by side with the live output:

```bash
ros2 run human_trajectory trajectory_node --ros-args \
    --params-file src/human_trajectory/config/human_trajectory.yaml \
    -p world_frame:=odom -r human_trajectory/people:=replay/people
ros2 bag play ~/human_awareness_runs/<run>/bag --topics /human_gaze/gazes /tf /tf_static /odom /plan
```

Old runs are compressed, never deleted: when a new run starts, every earlier
one is shrunk in the background at low CPU priority (videos to H.264, about
2.6x smaller; `predictions.jsonl` and `rosout.log` gzipped, about 7.5x). The
tools below read compressed runs with the same commands. To compress the
last run right away: `ros2 run human_run_recorder compress_runs`. Needs
`ffmpeg` for the videos (`sudo apt install ffmpeg`).

When you see a problem, mark it from a second terminal (Enter = mark now, or
type a note first):

```bash
ros2 run human_run_recorder mark
```

Afterwards, jump straight to the marked moments (`m`/`M`) in the review
tool, label them, and score:

```bash
python3 scripts/label_review_tool.py ~/human_awareness_runs/<run>/camera.mkv \
    --predictions ~/human_awareness_runs/<run>/predictions.jsonl
python3 scripts/score_predictions.py ~/human_awareness_runs/<run>/predictions.jsonl
```

To validate awareness itself, mark in the tool the moment each person
noticed the robot (select them, `o` at that frame, `O` never, `U` unsure);
the scorer then reports per-person latency, misses and false "aware"
(`--aware-threshold`, `--awareness-csv`). See `docs/context/labeling_tool.md`.

To re-run a recording with different parameters, give `camera.mkv` to
`scripts/test_tracking_head_pose_and_gaze_on_video.py`. That script doesn't
read `robot_rig.yaml`, so for the R1 add `--camera-height-m 1.10
--camera-offset-right-m -0.03 --camera-offset-down-m 0.25
--camera-offset-forward-m -0.08 --camera-pitch-deg 25 --camera-info-file
src/human_gaze/config/r1_camera_info.yaml`. Details: `docs/context/run_recorder.md`.

Unit tests:

```bash
PYTHONPATH=src/human_run_recorder:src/human_visualization python3 -m pytest src/human_run_recorder/test -q
```

## Testing on a static image (no ROS2 needed)

To quickly check detection quality on your own photo(s) — no camera, no
`ros2 launch`, just the model:

```bash
source .venv/bin/activate
python3 scripts/test_bbox_keypoints_on_image.py path/to/photo.jpg
# or a whole folder of images:
python3 scripts/test_bbox_keypoints_on_image.py path/to/folder/
```

Saves an annotated copy of each image to `test_output/` (bbox, keypoint
skeleton, confidence, and a per-image `id N` label per detected person),
and prints a per-image detection count to the terminal. `test_output/` is
gitignored — it's generated output, not something to commit.

## Testing on a video (no ROS2 needed)

All four video test scripts below auto-correct for phone-video rotation
metadata (e.g. a WhatsApp clip recorded in portrait but stored as
landscape pixels + a rotation tag) via `scripts/_video_rotation.py` - a
rotated copy is cached under `~/.cache/human_awareness_scripts/` on first
use. OpenCV and Ultralytics both ignore that metadata on their own, so
without this a rotated clip gets silently processed sideways and every
downstream result (bbox, keypoints, head pose) is meaningless - see
`docs/context/human_tracking.md` for a confirmed real case.

Same idea as testing on an image, but for a video file, with persistent
per-person tracking IDs (via Ultralytics' built-in tracker) instead of
per-frame numbering:

```bash
source .venv/bin/activate
python3 scripts/test_bbox_keypoints_on_video.py path/to/video.mp4
```

Saves an annotated copy to `test_output/<name>_annotated.mp4` and prints
the frame count + number of unique tracked people. Detection/tracking
quality depends a lot on camera angle and how large people are in frame —
see `docs/context/bbox_keypoints.md` for what was actually tested.

## Testing human tracking / ReID (no ROS2 needed)

One extra dependency beyond `human_perception`'s (`gdown`, to download
OSNet's weights on first use):

```bash
source .venv/bin/activate
pip install -r src/human_tracking/requirements.txt
python3 scripts/test_human_tracking_on_video.py path/to/video.mp4
```

Saves an annotated copy to `test_output/<name>_tracked.mp4` — only
`ACTIVE` tracks are drawn (a lost track has no reliable position to show),
with the pose skeleton overlaid — and prints the number of confirmed
identities (and how many were later reclaimed back into an older identity
by reconciliation — see below) plus how many were recovered via simple
motion re-match vs. via ReID. Useful flags:

```bash
# simulate a detection dropout (e.g. to force/demo a LOST_GALLERY -> ACTIVE
# ReID recovery) without needing footage with a real occlusion of the
# right duration - ignores real detections for COUNT frames from START:
python3 scripts/test_human_tracking_on_video.py path/to/video.mp4 \
  --blackout START:COUNT

# tune the lifecycle/matching parameters (see docs/context/human_tracking.md
# for what each one trades off, especially --reid-threshold)
python3 scripts/test_human_tracking_on_video.py path/to/video.mp4 \
  --reid-threshold 0.65 --kalman-timeout 2.5 --gallery-timeout 45 \
  --reconcile-window 1.5

# run the ReID embedder on a GPU instead of CPU (5-7x faster, verified
# identical tracking results - see docs/context/human_tracking.md)
python3 scripts/test_human_tracking_on_video.py path/to/video.mp4 \
  --reid-device cuda:0

# multiple people close together (bodies overlapping from the camera's
# angle) - a bigger detector + higher input resolution measurably helped
# separate them on real footage, see docs/context/human_tracking.md
python3 scripts/test_human_tracking_on_video.py path/to/video.mp4 \
  --det-model yolo26s-pose.pt --imgsz 1280
```

`--reconcile-window` controls how long (in seconds) a just-created track
can still lose its detection to an older lost identity via ReID instead of
staying a separate person — this is what lets a reappearance get
recognized a few frames late (e.g. once enough of the body becomes
visible again) instead of permanently splitting into two identities. See
`docs/context/human_tracking.md` for what was actually tested (including
real phone-recorded footage) and the known tradeoffs — in particular, the
default `--reid-threshold` was lowered from an initially more
conservative value after real testing, and that threshold choice plus the
reconciliation stage were both re-tested against a real crowded scene and
**confirmed to produce real false merges between different people** -
`--density-threshold-step`/`--density-margin-step` (raise the bar when
several people are simultaneously plausible candidates) are there as a
partial, no-regression mitigation, but testing found they don't fully fix
it - see `docs/context/human_tracking.md` for exactly why, and don't trust
this in a scene where several similarly-dressed people are likely.

## Testing head pose (no ROS2 needed)

```bash
source .venv/bin/activate
python3 scripts/test_head_pose_on_image.py path/to/photo.jpg
```

Saves an annotated copy to `test_output/<name>_head_pose.jpg` (person bbox
in green, the extracted head crop in orange) and prints the per-person
yaw/pitch/roll, bearing, and 3D angle to the camera. Downloads 6DRepNet360's
weights to `~/.cache/human_head_pose/` on first use. Useful for checking
6DRepNet360's output against a known head-turn direction before trusting it
in the live node — see `docs/context/head_pose.md`'s "Empirical validation"
section for what's been checked so far and what hasn't.

Same idea, but for a video file, with an on-screen "LOOKING AT ROBOT" /
"NOT LOOKING" label per person (green/red) based on `gaze_robot_deg` (the
3D angle to the camera):

```bash
python3 scripts/test_head_pose_on_video.py path/to/video.mp4 \
  --aware-threshold-deg 45
```

Saves an annotated copy to `test_output/<name>_head_pose.mp4` and prints
how many frames got a valid head pose and how many of those were labeled
"looking." `--aware-threshold-deg` is a provisional demo cutoff for this
script, not a validated awareness threshold.

## Testing human tracking + head pose together (no ROS2 needed)

The two scripts above each run their own independent detection pass, with
no shared identity between them. This instead runs one detection pass
through `human_tracking`'s tracker first, then feeds each confirmed track
into `human_head_pose`, so you see both logical parts together: a
persistent track id next to whether that person is currently looking at
the robot.

```bash
source .venv/bin/activate
python3 scripts/test_tracking_and_head_pose_on_video.py path/to/video.mp4 \
  --reid-device cuda:0 --head-pose-device cuda:0
```

Saves an annotated copy to
`test_output/<name>_tracking_and_head_pose.mp4` (green box + `id N` from
tracking, blue head crop, green/red "LOOKING AT ROBOT"/"NOT LOOKING" +
gaze angle from head pose, all on the same person). A track currently
`LOST_KALMAN` (no fresh detection this frame, but the motion model still
has a recent predicted position) is drawn too, in orange with
`id N (predicted)` and no head pose, rather than vanishing outright.

For multiple people close together, `--det-model yolo26s-pose.pt --imgsz
1280` measurably helped (see `docs/context/human_tracking.md`'s
multi-person validation) - not the default, since it's a compute/accuracy
tradeoff:

```bash
python3 scripts/test_tracking_and_head_pose_on_video.py path/to/video.mp4 \
  --det-model yolo26s-pose.pt --imgsz 1280 \
  --reid-device cuda:0 --head-pose-device cuda:0
```

## Testing iris / gaze (no ROS2 needed)

```bash
source .venv/bin/activate
python3 scripts/test_gaze_on_image.py path/to/photo.jpg
```

Saves an annotated copy to `test_output/<name>_gaze.jpg` (green person box,
orange head crop implied by head pose, magenta face crop from MediaPipe)
and prints, per person: the head-only vs. fused `[phase1]` gaze angle and
which source won, plus the `[phase2]` geometric decision (estimated
distance + method, the real angle to the robot, `sees`/`contact`). A single
image can't hold a real fixation, so `fixation_min_ms` is set to 0 here
specifically so you can still see a raw iris reading — real temporal
fixation behavior is what the combined video script below actually
exercises.

## Testing human tracking + head pose + gaze together (no ROS2 needed)

```bash
source .venv/bin/activate
python3 scripts/test_tracking_head_pose_and_gaze_on_video.py path/to/video.mp4 \
  --reid-device cuda:0 --head-pose-device cuda:0 --gaze-device cuda:0
```

Saves an annotated copy to
`test_output/<name>_tracking_head_pose_and_gaze.mp4` — same as the
tracking+head-pose script above, plus a magenta MediaPipe face crop, the
`[phase1]` flat gaze angle with `(iris)`/`(head)` showing which source won
that frame, and the `[phase2]` geometric decision (estimated distance +
method, angle to the robot, `sees`/`contact`) in a second line below it.
Prints how many track-frames reached a confirmed iris fixation, how many
actually had `gaze_robot_deg` sourced from iris (not always the same number
— a fixation can still fail the plausibility-vs-head check), and both the
`[phase1]` "LOOKING AT ROBOT" tally and the `[phase2]` `sees_robot`/
`direct_contact` tallies side by side. See `docs/context/gaze.md`'s
"Empirical validation" sections for real numbers on three different real
clips, including a case where the flat phase-1 threshold produced
visually-confirmed false positives that phase 2 correctly rejects, and
where `min_eye_px` turned out stricter in practice than expected.

Each person also gets their awareness over time, drawn above the box as
`aware 0.82 conf 0.61` plus a bar (red at 0, green at 1). It is computed
the same way `awareness_node` does it. `--export-jsonl` rows carry it as
`awareness_value` / `awareness_confidence`. Tune it with
`--tau-awareness-s`, `--cue-max-age-s`, `--awareness-rise-time-s`,
`--awareness-confidence-time-s` and `--awareness-weight-iris` /
`--awareness-weight-head` (see `docs/context/awareness.md`).

(ReID got a dedicated toggle-based labeling tool briefly, then it was
dropped — real ReID errors turned out visually obvious just watching the
tracked video, not worth a structured labeling pass for this project's
footage. `label_review_tool.py`'s `i`/`x` keys below still handle an
identity correction when you spot one by eye.)

## Manually labeling head-pose-only ground truth (no ROS2 needed)

For checking head pose's own "looking at the robot" signal specifically
(no iris/gaze/MediaPipe models to load, so this is faster to iterate on
than the combined tool below if gaze/iris isn't what you're validating
right now):

```bash
source .venv/bin/activate
python3 scripts/test_tracking_and_head_pose_on_video.py path/to/video.mp4 \
  --export-jsonl data/ground_truth/video_headpose.jsonl
python3 scripts/label_review_tool.py path/to/video.mp4 \
  --predictions data/ground_truth/video_headpose.jsonl
```

Same tool, same keys as below — `l`/`k`/`u` to label looking/not-looking/
unsure. `gaze_source` is always `"head"` (no iris fusion - that needs
MediaPipe, see the combined script below), but the phase-2 geometric
decision (distance estimate -> real 3D angle to the robot) still runs,
straight off head pose - it only needs keypoints + camera params, not
iris, so `sees_robot`/`direct_contact`/`distance_m` are real here too, not
placeholders. Tune its angular tolerance with `--head-only-extra-deg` if
recall looks too low for your footage - see `docs/context/gaze.md` for
what each geometric-decision parameter trades off.

## Manually labeling ground truth and scoring predictions (no ROS2 needed)

First export structured predictions alongside the usual annotated video —
one JSON record per visible track per frame (bbox, track_id/state, head
pose, fused gaze, geometric decision, the final `is_looking` call):

```bash
source .venv/bin/activate
python3 scripts/test_tracking_head_pose_and_gaze_on_video.py path/to/video.mp4 \
  --export-jsonl data/ground_truth/video.jsonl
```

(Use a tracked directory like `data/ground_truth/`, not `test_output/` —
the latter is gitignored, but your labels below are real manual work worth
keeping.) Then review it frame-by-frame and label ground truth:

```bash
python3 scripts/label_review_tool.py path/to/video.mp4 \
  --predictions data/ground_truth/video.jsonl
```

Click a person's box to select their track, then `l`/`k`/`u` to label the
current frame looking / not-looking / unsure (held until the next label),
`i` to correct an ID switch (merge two track_ids into one person_id), `x`
to correct a false merge (split a track into two person_ids from this
frame on), `]`/`[`/arrows to navigate, `n`/`N` to jump straight to the next
disagreement once some labels exist, `e`/`E` to jump to the next track
appearing/disappearing, `h` for the full key list, `s` to save. Labels
are saved to `data/ground_truth/video.labels.json`, and also on any exit:
`q`/Esc, closing the window, or the process being terminated.

Once you've labeled some frames (on one video or several), score the
predictions against them:

```bash
python3 scripts/score_predictions.py data/ground_truth/*.jsonl
```

Prints a gaze/awareness confusion matrix (precision, recall, false-positive
rate) plus ReID error counts (ID switches, false merges) per video and in
aggregate, with the exact frame ranges of every disagreement so you can
jump straight back into `label_review_tool.py` at an edge case instead of
re-scrubbing the whole clip. See `docs/context/labeling_tool.md` for the
on-disk label format and design rationale.
