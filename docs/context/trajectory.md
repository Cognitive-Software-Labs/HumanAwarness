# Geometry + trajectory (G1-G5)

## What it is

`human_trajectory` (`trajectory_node`) places every tracked person on the
floor in a world frame, filters that position per `track_id`, and reports
velocity and heading, and flags people on a collision course with the
robot. It covers requirements G1-G4 in `docs/context/requirements.md` (G5,
camera-motion compensation, lives in tracking - see
`docs/context/human_tracking.md`) and is stage 3 of the design doc's pipeline
("Geometry: radius, distance, position in odom"). Availability (hurry),
willingness (moving or standing, on or off the robot's path) and the
cooperation score all build on it. None of them is built yet.

```
human_gaze/gazes -> trajectory_node -> human_trajectory/people -> awareness_node -> ...
```

It republishes the same `PersonDetectionArray`, one message out per message
in, with the same header. It fills in `position_*`, `velocity_*`, `speed_mps`,
`heading_*` and the collision fields per person, and the array's
`position_frame` and `robot_motion_source`.

## How a position is made (G1)

1. **Camera pose at the frame's stamp**, two tf lookups:
   - the camera (`header.frame_id`, or `camera_frame`) in `ground_frame`
     (default `base_footprint`, z = 0 on the floor, z up). This gives the
     camera's height and full orientation, so a tilting head (R1) or a
     pitching base is handled every frame;
   - `ground_frame` in `world_frame` (default `odom`). This is how odometry
     is read: through tf, which every ROS2 odometry source publishes. The
     robot's own motion is taken out, so a standing person stays still
     while the robot drives.
2. **Distance tier**, the same chain human_gaze uses:
   - `ground_plane`: each confident ankle's ray (through the lens model)
     meets the floor; both ankles are averaged.
   - `shoulder_width`: depth = 0.40 m / undistorted shoulder span, at the
     shoulder midpoint, dropped onto the floor.
   - `height`: depth = 1.70 m / undistorted bbox height, at the bbox centre.
3. **World position**: the floor point goes through `ground_frame` ->
   `world_frame`. Only x, y are kept.

Without tf (`world_frame:=none`, the default with `webcam:=true`), the
camera pose is the static `camera_height_m` / `camera_pitch_deg` from
`robot_rig.yaml`. Positions are then in `camera_ground`, a floor frame under
the camera. Robot motion is not taken out there, so this mode is only
meaningful with a still camera.

Only ACTIVE tracks are measured. A `LOST_*` track carries the keypoints of
its last match, so measuring it would re-measure a stale position.

## Filter, velocity, heading (G2)

- **Constant-velocity Kalman filter per ID**, state `[x, y, vx, vy]`, with
  white-acceleration process noise (`accel_sigma_mps2`).
- **Measurement noise follows the camera ray.** The 1-sigma error along
  the ray is `range_sigma_frac[tier] * range`. For the ankle tier there is
  also a tilt term, `range^2 / camera_height * pitch_sigma`: a 1° tilt
  error moves a person 10 m away by ~1.6 m. Across the ray the error is
  `range * bearing_sigma_deg`. The covariance is rotated to the camera ->
  person direction in the world frame, so the filter trusts bearing far
  more than range.
- **Velocity is the least-squares slope of the accepted measurements over
  `traj_window_s` (2 s)**, not the filter's internal velocity. This keeps
  "speed over the window" literal, as the design doc defines it, and
  doesn't depend on how the process noise is tuned. Changed after the R1
  footage (see "Real footage"):
  - fitted to the raw accepted measurements (not the filtered positions),
    so the fit's residuals give an honest standard error,
    `velocity_std_mps`; one refit drops samples past 3x the median
    residual;
  - only samples from the **newest measurement's distance tier**: the
    ankle and shoulder tiers have different biases, and a switch inside
    the window read as a clean step - a fifth of the false collision flags;
  - needs `min_velocity_window_s` (**1.0 s**, was 0.5) and 5 samples: at
    0.5 s, +-0.25 m of position noise alone made +-0.8 m/s;
  - a window velocity over `max_speed_mps` (3 m/s) is not a person - an
    ankle keypoint sliding up a hidden leg moved one seated person's floor
    point 5.5 -> 8.3 m in 4 frames (9 m/s), each step under the 2 m jump
    limit - so velocity is reported unknown.
- **Heading, and "moving"** (what the collision check extrapolates) need
  `speed >= heading_min_speed_mps` (0.15, the design doc's
  `stop_speed_mps`) **and** `speed >= motion_z (3) * velocity_std_mps`. For
  a 2-D speed a 2-sigma bar still passes noise 13.5% of the time (Rayleigh
  tail); 3 sigma is ~1%. `heading_valid` is that "moving" flag.

## Plausibility (G3)

- More than `max_distance_m` (15 m) from the camera: rejected.
- More than `max_jump_m` (2 m) from where the filter predicted the person
  **and** statistically implausible there (Mahalanobis distance^2 >
  `jump_gate`, 13.8 = 0.1% for 2 dof, with the prediction's and the
  measurement's covariances): rejected. The check is against the
  prediction, so a person walking fast is not penalised. The statistical
  half was added after the R1 footage: at 8-9 m a shoulder-width range is
  +-1.3 m, so a fixed 2 m limit threw out ordinary noise for far people.
- **Recovery:** if `reset_after_rejections` (3) rejections in a row agree
  with each other (each within `max_jump_m` of the last), the filter was
  the one that was wrong, e.g. it started on a bad frame. It restarts
  there. Scattered outliers never restart it.
- After more than `max_gap_s` (1 s) without an accepted measurement, the
  next one restarts the filter. Extrapolating a velocity across a ReID gap
  would only produce a false "jump".

## Collision course (G4)

`collision.py`. For each person with a position **and** a velocity this
frame, the filtered position is extrapolated at the filtered velocity
(zero below `stop_speed_mps`, so filter noise on someone standing isn't
extrapolated) over `collision_horizon_s` (5 s, 0.1 s steps), and compared,
step by step, with where the robot will be:

| `robot_motion_source` | when | robot's future position |
|---|---|---|
| `path` | a `nav_msgs/Path` on `path_topic` (default `/plan`, Nav2's global plan) arrived within `path_timeout_s` and tf can put it in `world_frame` | along the plan, from the point on it nearest the robot, at the robot's speed from tf, never below `path_speed_floor_mps` (a robot with a plan that is still standing is about to move); it stops at the plan's end |
| `velocity` | tf, no fresh plan | straight line at the robot's own velocity (its displacement in tf over `robot_velocity_window_s`) |
| `static` | no tf (`world_frame:=none`) | stands still at the static rig's robot centre (camera position minus `camera_offset_*`) |
| `""` | no positions this frame | no check |

- `on_collision_course`: the predicted separation drops to or below
  `robot_radius_m + person_radius_m + collision_margin_m` (0.3 + 0.25 + 0.2
  = 0.75 m) **plus the person's `position_std_m`** at some step.
  `min_separation_m` and `time_to_min_separation_s` say how close and when.
- `in_robot_path`: the person is inside that same corridor around the part
  of the plan still ahead of the robot, right now, whatever the timing -
  someone standing in the robot's way, or crossing it. Needs a plan.
- `collision_valid` false = unknown (no position or no velocity yet, e.g.
  the first second of a track), never "clear". A person is extrapolated
  only when "moving" (above); otherwise they're treated as standing where
  they are.
- **Leans toward flagging.** A false "on course" only makes the robot
  cautious; a missed one doesn't. Hence the uncertainty added to the
  clearance and the speed floor along a plan.
- **Awareness is still decided** for an on-course person (the
  requirement's second sentence): the flag is a separate output, and
  `awareness_node` runs on every person as before.
- Robot-agnostic: any planner that publishes a `nav_msgs/Path`
  (`path_topic`), any odometry that reaches tf. Without a planner it falls
  back to the robot's own motion.

## Real footage (R1, 2026-12-14)

No tf or odometry was recorded on the R1 (the run folders hold video,
predictions and logs), so G1-G4 were run offline, on a static rig:
`scripts/test_tracking_head_pose_and_gaze_on_video.py` now runs the same
trajectory code (`TrajectoryTracker`, `keypoints_measurement`,
`collision.assess` with a standing robot) and exports `position_xy`,
`position_std_m`, `position_method`, `velocity_xy`, `velocity_std_mps`,
`heading_deg`, `on_collision_course`, `min_separation_m`,
`time_to_min_separation_s` per row (`--no-trajectory` to skip;
`--camera-info-file` for a lens model other than the `--camera-hfov-deg`
pinhole).

- **The R1 lens model was wrong, and it doubled every R1 distance.** The
  image is plainly fisheye (146° HFOV by spec), but the R1 publishes no
  camera_info, so everything ran on the 70° pinhole fallback. Two people
  seated ~2 m from the camera (feet near the bottom edge) came out at
  4.6-4.8 m. Fixed with an estimated lens model, see "R1 lens" below.
- Positions of seated people are stable (frame-to-frame step median
  1.5-3 cm).
- Velocity noise on seated people, clip `122231` (both seated
  throughout), before -> after the changes above (pinhole / fisheye
  model): heading frames 1306 -> 922 / 765 and 641 -> 518 / 262; collision
  flags 40 -> 25 / 35 and 0 -> 0 / 0; max speed 2.9 -> 1.9 / 1.1 m/s. The
  rest is real ankle motion (legs shifting) that no statistic separates
  from a slow step.
- Clip `122749`: most of track 3's flags are a man standing up and walking
  toward the camera (frames ~1395-1425, 1.05 m/s within 2 m) - real
  approaches.
- **Fixed on the way**: the static rig's robot position had the
  `camera_offset_*` signs backwards (robot_rig.yaml: + = robot centre
  right of / below / in front of the camera); it now goes through the
  static pose, pitch included.

## R1 lens (estimated, 2026-12-14)

`src/human_gaze/config/r1_camera_info.yaml`: equidistant fisheye, f = 530
px, k1 = -0.04, centre at the image centre, for the 1280x720 stream - about
141° horizontal FOV. Pass it as `camera_info_file:=` to
`full_pipeline.launch.py` (every stage gets it) or `--camera-info-file` to
the video scripts. It is an estimate, not a calibration: replace it with a
checkerboard calibration (`cameracalibrator --fisheye`) when the robot is
available.

How it was found (plumb-line method, no robot needed): 25 frames from 6 R1
runs were re-rendered as a perspective image under each candidate lens;
the right model makes the room's straight edges (walls, desks, monitors,
door frames) straight, so the candidate with the most long straight
segments (OpenCV LSD, > 80 px) wins.

| model | long straight lines per frame |
|---|---|
| 70° pinhole fallback (what ran live) | 1830 |
| equidistant f 520-560, k1 -0.08..0 | 8700-9130 |
| equisolid f 540 | 8917 |
| stereographic (best) | lower |

The optimum is flat over f 520-560 with k1 trading off against f (about
+-4% on angles near the edge), and moving the centre by up to 40 px
changes the score by < 1%. Checked by eye on the straightened frames.

Effect on the two labeled R1 clips (replayed with the same code, only the
lens changed):

| | pinhole 70° | estimated fisheye |
|---|---|---|
| seated people's floor distance (median) | 4.6-4.8 m | 2.3-2.4 m |
| background walkers positioned | 2-9% of frames | 9-50% |
| gaze `distance_m`, seated people | 4.5-5.0 m | 2.7-3.0 m |
| "far" (> 15 m) rejections | 2821 / 6366 | 1673 / 4308 |
| looking precision / recall, 122749 | 0.647 / 0.935 | 0.637 / 0.935 |
| looking precision / recall, 122231 | 0.083 / 0.692 | 0.078 / 0.769 |

**The R1 head is tilted ~25° down, not level.** `robot_rig.yaml` had
`camera_pitch_deg: 0`. Background walkers' ankle rays then sat only 1-4°
below the horizon (median 13.8 m, implied eye height 6.6 m). Where the
room's vertical edges converge in the straightened image gives the tilt
directly: 22.7-26.8° down in 7 of 8 runs (median ~25°, roll within +-2°;
one run 8.6° with 10° roll, so the head does move between runs), horizon
at rows ~110-150 of 720. The lens fit itself doesn't depend on tilt (a
tilted camera still sees straight lines straight); a principal point
~120 px above centre with no tilt would explain the walkers almost as
well, but would show as ~13° of convergence, not 25°. `robot_rig.yaml`
now says 25°; with tf the trajectory stage takes the live tilt from tf.
The distance/score tables above are at pitch 0 and so still too long:
see "Real footage, pitch 25°" below once rerun.

**The shoulder-width tier was wrong off-axis**, which the wide lens
exposed: it took depth = prior / (shoulder span on the z = 1 plane), exact
only for shoulders parallel to the image plane. A person facing the camera
at angle theta off-axis spans sec^2(theta) as much there, so the depth came
out cos(theta) short - 3x at 70°. A background walker at the image edge,
really ~8 m away, came out 0.5-1.3 m in front of the robot (192 of 2197
positioned frames of the walkers under 4 m, all this tier). Gaze's
`distance_estimator` now takes the range from the angle between the two
shoulder rays, `prior / (2 tan(angle / 2))`, placed along the viewing ray:
exact for a person facing the camera, and since nothing subtends more than
when it faces the camera, never too short for any orientation (too long at
worst, which shrinks the robot cone toward "unknown"). The same fix in
`human_trajectory`'s `geometry.py`: see below.

## Refinements after the R1 lens/tilt fix (2026-12-20)

Measured at pitch 25 on R1 runs 122231, 122749, 145903, 131459 (outputs in
`test_output/eval_20261214_geomagent/`).

- **Shoulder-width tier: range from the angle between the shoulder rays**
  (`shoulder_point`), on the bisecting ray - exact off-axis on the fisheye
  (the old z = 1 span read 3 m as 1.23 m at 65°). **Height tier**: from
  the difference of the top and bottom rays' tan-elevation in the ground
  frame - exact for any lens and any camera tilt.
- **New `torso` tier**, between ground_plane and shoulder width: the
  vertical shoulder-mid -> hip-mid span against `torso_length_prior_m`
  (0.52 m; 0 = off), `torso_range_sigma_frac` 0.12. It doesn't change when
  a person turns. On walkers, torso range / ankle range had median
  0.94-0.97 (IQR 0.84-1.01); shoulder width 1.36-1.57 with a 95th
  percentile of 8x. The "approach" at 122749 frames ~1395-1425 was this:
  a man behind the chairs turning to face the camera read as walking 5.2
  -> 2.3 m on shoulder width; on torso he stays at 1.6-1.9 m.
- **Seated posture** (`posture.py`): per frame, seated / standing /
  unknown from the legs - thigh/shank vertical extent (tan-elevation in
  the ground frame, the lower leg; walkers 0.90-1.36, seated 0.06-0.45,
  robust to +-25° tilt error) and the knee bend in the image (walkers
  never over 36°, seated median 50-100°). A track is seated when seated
  frames reach `seated_min_frames` (3), are at least `seated_min_fraction`
  (0.5) of the frames in `posture_window_s` (1 s) and outnumber standing
  ones. Seated = never "moving" (no heading, not extrapolated); velocity
  is still reported. Walkers on 4 runs: 0 of ~13k frames classed seated.
  The real stand-up-and-walk in 122749 (~1205-1245) keeps its heading
  from frame 1218.
- **`in_robot_path` from position alone**: decided whenever there is a
  position (meaningful with a plan). With the velocity still unknown the
  person is checked as if standing: a hit counts as on course, a miss
  stays unknown, never "clear".
- **Steadied collision flag** (`CourseHysteresis`): raised after the
  per-frame flag holds `collision_raise_s` (0.3 s), cleared after
  `collision_clear_s` (0.5 s) clear; a contact predicted sooner than
  `collision_imminent_s` (2.5 s) is raised at once, so a delayed raise
  still leaves >= 2.2 s. Unknown frames neither raise nor clear.

Before -> after on the seated people (flags = frames): 122231 heading
117 -> 1 and 18 -> 0, flags 11 -> 7 (the rest: 0.6 m from the robot, a
correct flag) and 2 -> 0; 122749 heading 447 -> 330 and 184 -> 66, flags
87 -> 38 (the rest: 0.9-1.0 m from the robot, drifting closer) and 30 ->
0. Walkers' max speed 2.4-2.9 -> 0.9-1.8 m/s; "far" rejections 43/39 ->
0/0, jumps 42/54 -> 2/0. Pitch 0 -> 25 alone moved the seated people from
2.6-3.0 m to 1.1-1.5 m and walkers from 10-13 m to 2.8-3.7 m (positioned
9-51% -> 98-100% of frames).

Open: shoulders-only people (hips hidden) still use shoulder width; the
posture thresholds come from 4 R1 runs (stairs, wide fisheye edges not
tested); hysteresis and the standing check have only seen a static robot;
`seated` is not in the message yet (availability will want it).

## Design decisions

- **Prefer unknown.** Fields are valid only on a frame with an accepted
  measurement. A frame with no tf, no distance tier, a LOST track or a
  rejected jump reports nothing, not a prediction.
- **Its own distance, not gaze's `distance_m`.** Gaze only measures people
  with a valid head pose (not someone seen from behind), measures to the
  robot centre rather than the floor, and uses a fixed camera height and
  tilt. Trajectory measures every ACTIVE person with the camera's live
  pose.
- **Placed between gaze and awareness** (awareness's `gazes_topic` is now
  `human_trajectory/people`), so every later stage gets one message with
  everything in it. Awareness doesn't read the new fields yet.
- **Merges:** when tracking folds a young ID into an older identity, the
  survivor keeps whichever filter was measured most recently. That is
  usually the young one, which is where the person is now.
- **Stamps, not arrival time**, same rule as awareness: a message out of
  order is dropped, and a stamp more than 1 s back resets all tracks.
- **`PersonDetectionArray` now carries `image_width` / `image_height`**,
  filled in by perception, tracking, head pose and gaze. Trajectory needs
  them for the lens model and doesn't subscribe to the image.
- **`robot_rig.yaml`'s key is now `/**`** instead of `gaze_node`, so
  trajectory_node reads the same `camera_height_m` / `camera_pitch_deg`.
  Nodes ignore the keys they don't declare.
- **`world_frame:=none`, not `''`**: `ros2 launch` rejects an empty
  argument value. The node treats `""`, `none` and a literal `''` the same
  way.

## Interfaces

- subscribes `detections_topic` (default `human_gaze/gazes`), plus tf, and
  `camera_info_topic` (the camera_info next to `image_topic`) through
  `human_head_pose.camera_info_source`, same as head pose and gaze;
- publishes `trajectory_topic` (default `human_trajectory/people`):
  - array `position_frame`: `world_frame`, `camera_ground`, or `""` (no
    positions this frame);
  - `position_valid`, `position_x/y` (m), `position_std_m` (1-sigma along
    the most uncertain direction), `position_method` (the tier);
  - `velocity_valid`, `velocity_x/y` (m/s), `speed_mps`, `velocity_std_mps`;
  - `heading_valid`, `heading_deg` (counter-clockwise from +x);
  - `collision_valid`, `on_collision_course`, `in_robot_path`,
    `min_separation_m`, `time_to_min_separation_s` (G4), and the array's
    `robot_motion_source` (`path` / `velocity` / `static` / `""`).
- subscribes `path_topic` (default `/plan`, `nav_msgs/Path`) with tf.
- launch: `ros2 launch human_trajectory human_trajectory.launch.py
  [world_frame:=odom|map|none] [ground_frame:=base_footprint]
  [robot_rig_file:=...]`. The bringup forwards `world_frame` (default
  `auto`: `odom`, or `none` with `webcam:=true`), `ground_frame` and
  `robot_rig_file`.

## Parameters (`config/human_trajectory.yaml`)

| parameter | default | what it does |
|---|---|---|
| `world_frame` (launch arg) | `odom` | positions in this frame via tf; `none` = static rig |
| `ground_frame` (launch arg) | `base_footprint` | frame whose z = 0 is the floor |
| `camera_frame` | `""` | `""` = the detections' `header.frame_id` |
| `tf_timeout_s` | 0.05 | wait for tf at a frame's stamp |
| `min_keypoint_conf` | 0.3 | ankles / shoulders below this don't count |
| `shoulder_width_prior_m`, `person_height_prior_m` | 0.40, 1.70 | size priors |
| `ground_plane_range_sigma_frac` | 0.05 | ankle tier range error / range |
| `ground_plane_pitch_sigma_deg` | 1.0 | tilt error, grows ~range² |
| `shoulder_width_range_sigma_frac`, `height_range_sigma_frac` | 0.15, 0.20 | size tiers |
| `bearing_sigma_deg` | 2.0 | across-ray error |
| `accel_sigma_mps2` | 1.0 | filter process noise |
| `traj_window_s` | 2.0 | velocity window (design doc) |
| `min_velocity_window_s`, `min_velocity_samples` | 1.0, 5 | before velocity is reported |
| `heading_min_speed_mps` | 0.15 | below this, no heading |
| `motion_z` | 3.0 | speed must also clear this many standard errors to count as moving |
| `max_speed_mps` | 3.0 | faster window velocity = unknown |
| `jump_gate` | 13.8 | Mahalanobis^2 a jump must also exceed to be rejected |
| `max_gap_s` | 1.0 | longer gap: restart the filter |
| `max_distance_m` | 15.0 | G3 |
| `max_jump_m` | 2.0 | G3 (requirement marks it *proposed*) |
| `reset_after_rejections` | 3 | consistent rejections that restart the filter |
| `path_topic` | `/plan` | planned path (`nav_msgs/Path`); `""` = robot's own motion only |
| `path_timeout_s` | 10.0 | older plan ignored; 0 = never stale |
| `collision_horizon_s`, `collision_step_s` | 5.0, 0.1 | how far ahead, how finely |
| `robot_radius_m` | 0.3 | from `robot_rig.yaml` |
| `person_radius_m`, `collision_margin_m` | 0.25, 0.2 | clearance = robot + person + margin (+ position std) |
| `stop_speed_mps` | 0.15 | slower = standing, not extrapolated (design doc) |
| `path_speed_floor_mps` | 0.3 | robot speed assumed along a plan while it stands |
| `robot_velocity_window_s` | 0.5 | robot velocity from tf displacement |
| `camera_offset_right_m`, `camera_offset_forward_m` | from `robot_rig.yaml` | static rig only: robot centre vs. camera |

The noise values are reasoned estimates, not fitted to data.

## Verified (2026-12-14)

- 33 unit tests (`src/human_trajectory/test`):
  - floor hits match the trig formula and the sideways component;
  - a tf-built camera pose (camera_link pitched + REP-103 optical
    rotation) equals the static pose;
  - the noise is anisotropic;
  - constant walk speed and heading; no heading while standing;
  - jump rejection, consistent-rejection restart, scattered outliers
    never restart, gap restart, merge, prune.
- Over ROS with real tf (synthetic scene, 300 ms pipeline latency): robot
  driving +x at 0.5 m/s, camera 1 m up.
  - A standing person stayed at (6.00, 0.50) in `odom` with zero speed
    and no heading.
  - A person walking +y at 1 m/s came out at (0.00, 1.00) m/s, heading
    90°.
  - 95/96 frames valid. The first had no tf yet, so it reported nothing.
  - `awareness_node` received every message on the new topic.
- Bringup: `webcam:=true` starts the node in `camera_ground` (static rig,
  `camera_height_m` 1.1 read from `robot_rig.yaml`); without it, in `odom`
  via tf.

G4 (same day): 12 unit tests (`test_collision.py`): crossing in front at
the same time is on course, crossing after the robot has passed is clear;
standing on the plan is in path; the plan behind the robot doesn't count;
the robot follows a turn in its plan (a straight-line robot would miss
that person); a stopped robot with a plan still moves; a static robot and
someone walking into it; slow drift counts as standing; uncertainty widens
the clearance. Over ROS (same synthetic scene, plan published in `map`,
`map -> odom` offset 1 m in tf): the person standing on the plan 6 m ahead
was `in_robot_path` from the first valid frame and turned
`on_collision_course` at t ~ 6 s, once the robot could reach them within
5 s (min separation 0.5 m, their offset from the plan); the person
crossing the plan 4 m ahead of the robot was `in_robot_path` only while
crossing and never on course; `robot_motion_source` was `velocity` until
the first plan arrived, then `path`.

## Not done yet

- **Not run live on the R1, and the R1 camera is uncalibrated** (see
  "Real footage": distances ~2x too long on the pinhole fallback). Check
  the R1's tf tree: whether `base_footprint` exists and is on the floor,
  and whether the camera frame in the image headers is connected to it.
  The run recorder now saves tf/odometry/plan in each run's `bag/`
  (`run_recorder.md`, "Replaying a run"), so the next R1 run can be
  replayed through this stage; the earlier R1 runs have no bag.
- **G4 not run with a real planner**: only a synthetic straight plan.
  Nav2's `/plan` is the global plan in `map`; the local plan (controller)
  or another planner's topic can be set with `path_topic`. The robot's
  speed along the plan comes from tf, not from the controller's command.
- Collision margins (`person_radius_m`, `collision_margin_m`,
  `collision_horizon_s`) are reasoned defaults, not tuned.
- Only the full-chain video script runs this stage offline (static rig,
  no tf); the other scripts don't.
- `in_robot_path` waits for a velocity like the rest of the collision
  fields, though it only needs a position.
- Awareness's reaction detector still builds its own robot-frame positions
  from gaze's `distance_m`. It could switch to these filtered world-frame
  positions.
- Noise parameters are not fitted. Shoulder width under-reads a person
  turned sideways, which overestimates their distance.
