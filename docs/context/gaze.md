# Iris / gaze relative to the robot

## Design reference

Same source as `docs/context/head_pose.md`: `~/Downloads/Pipeline awareness
robot2.pdf`, this time its "B2 · Iris si privire" slide ("MediaPipe
pregateste, L2CS-Net estimeaza") plus the matching "Adaptoare · B2" data-
contract slide, and - for phase 2 below - the "PARAMETRI · B PRIVIRE IN TIMP
+ UNGHIURI" and "PARAMETRI · GEOMETRIE + TRAIECTORIE" parameter slides.

Built in two explicitly separated phases, per the project owner's own
scoping call ("first build 1 and then 2"):
- **Phase 1**: the iris/gaze vector itself (gating, estimation, fixation,
  fusion with head pose), using a flat-angle demo threshold for "sees the
  robot" - `aware-threshold-deg` in the test scripts.
- **Phase 2**: the doc's real geometric decision rule - a distance estimate
  (the doc's own separate "3 · Geometrie" stage) feeding a robot-sized cone
  (`atan(robot_radius_m / distance)`), replacing the flat threshold. Built
  after phase 1 surfaced a concrete, visually-confirmed problem with it (see
  "Empirical validation: phase 1 vs. phase 2").

## What it is

For each tracked person whose head pose (B1) is already valid, estimates
where their eyes are actually pointed - not just which way their head is
turned - and uses that to *replace* the head-only "facing the robot" angle
whenever a trustworthy iris reading is available this frame, falling back
to head-only otherwise. This is the project's first temporally-filtered
signal: unlike head pose (recomputed fresh every frame, no memory), gaze
needs a held fixation before it's trusted at all, and is smoothed across
frames once it is.

## Why MediaPipe for gating, MobileGaze for the angle (not one model doing both)

MediaPipe Face Landmarker gives 478 3D landmarks including 5-point iris
detail per eye, is cheap, and is directly interpretable (eye corners, iris
center, blink state) - but it doesn't estimate gaze direction itself; its
own geometric approximation for that has a published 5-10 degree error,
per the design doc's own model-comparison slide. MobileGaze (L2CS-Net-style
bin-classification gaze estimation, trained on Gaze360) is accurate and
covers large angles including near-profile, but has no opinion on whether
a given frame is even trustworthy to run on (open eyes? face actually
visible? not motion-blurred?). Splitting the two lets each model do only
what it's actually good at - MediaPipe decides *whether* to trust this
frame, MobileGaze decides *what angle* if so.

## Design decisions

- **MobileGaze variant: `mobileone_s0`, not a ResNet backbone.** The design
  doc names "L2CS-Net / MobileGaze" together as one chosen line item;
  confirmed via research (not assumed) that MobileGaze
  (github.com/yakhyo/gaze-estimation) is a from-scratch reimplementation of
  L2CS-Net's exact method (same bin-classification head, same Gaze360
  training, same 90-bin/4-degree-width/-180..180-degree decode formula)
  offering several backbone sizes - `mobileone_s0` is the smallest
  published-weights variant (1.24M params, ~4.8MB checkpoint vs. the
  ResNet-50-equivalent's ~91MB), chosen for the same resource-appropriate-
  variant reasoning already used for `osnet_x1_0` and `yolo26n-pose` in
  this project, at a modest accuracy cost (12.58 vs. 11.34 degrees MAE on
  the model's own Gaze360 test set, per its published results).
- **Vendored the architecture, not pip-installed** (`mobileone_gaze.py`,
  adapted from the upstream repo's `models/mobileone.py`, itself adapted
  from Apple's MobileOne - MIT-licensed, matching OSNet/6DRepNet360's own
  vendoring rationale in this project). Trimmed further than those two:
  the published checkpoint is already saved in *fused* (inference-mode)
  form - confirmed empirically, loads with zero missing/unexpected keys
  directly into a model built without any training-time branch structure
  at all - so the upstream repo's `reparameterize()`/`_fuse_bn_tensor()`
  machinery and the s1-s4 size variants are genuinely dead code for this
  project's single always-inference-mode use case, not just unused-for-now.
- **Weights license is the same tradeoff the design doc already accepted
  for this model choice, now independently confirmed rather than assumed.**
  Code is MIT. The published weights are trained exclusively on Gaze360,
  whose own license (read directly, not inferred) restricts "models
  trained on the dataset" to research/non-commercial use - the same
  "licenta necomerciala" caveat the design doc's own model-comparison
  slide already notes for this exact line item. Not a new decision made
  here; flagging it again at the point it actually gets vendored, same as
  how OSNet/6DRepNet360's own licensing is documented at their vendoring
  point.
- **Preprocessing: aspect-preserving resize to the shorter side = 448, not
  a square resize.** The upstream repo has two inference paths that
  disagree with each other - confirmed by reading both directly, not
  assumed from the README: the PyTorch path (what training actually used)
  does `transforms.Resize(448)`, which scales the shorter side and crops
  nothing, so the tensor is often non-square; the separate ONNX-export
  wrapper instead does a hard `cv2.resize(img, (448, 448))`, which distorts
  aspect ratio and does *not* match what the model was trained on - a
  convenience shortcut baked into that one wrapper class, not a property
  of the model itself. `gaze_estimator.py` replicates the PyTorch path's
  behavior (both backbones tolerate variable spatial size via
  `AdaptiveAvgPool2d`). Known, accepted approximation: `cv2.resize` isn't
  bit-identical to PyTorch/PIL's own resize implementation - measured an
  ~8-degree yaw shift between the two on the same crop in informal testing
  - not chased further since what matters is internal consistency with
  real-footage validation, not exact parity with the original research
  code's exact pixels.
- **MediaPipe Face Landmarker: `--no-deps` install, pin `protobuf>=4.25.3,
  <5`.** Both confirmed empirically after real failures, not assumed from
  docs - see `src/human_gaze/requirements.txt` for the exact fix and why a
  plain `pip install mediapipe` breaks `cv_bridge` the same way
  ultralytics/numpy did in `human_perception` (docs/context/bbox_keypoints.md).
  The protobuf one was specifically confusing to track down: it doesn't
  fail at import time, only the first time a face is actually detected
  (`AttributeError: module 'google.protobuf.message_factory' has no
  attribute 'GetMessageClass'`), so a quick smoke test with no face in
  frame can look like success right up until real footage hits it.
- **Known mediapipe library bug, confirmed not a code bug of this
  project's:** `FaceLandmarkerOptions(num_faces=1)` returns zero faces on
  frames where `num_faces=2` correctly finds the exact same single face -
  reproduced on the same image, same confidence threshold, both mediapipe
  0.10.21 and 1.1.1 (tried pinning to the older, more established release
  specifically to rule out a regression in the brand-new 1.x line - same
  bug in both). Worked around in `mediapipe_gate.py` by always requesting
  `num_faces=2` and using the first result; a per-person head-crop-cropped
  frame only ever has one real face in it anyway, so the extra capacity
  costs nothing.
- **Face crop for MobileGaze comes from the *original* frame, not from the
  head-crop sub-image** - matches the design doc's adapter spec exactly
  ("crop fata din cadrul original"): MediaPipe's landmarks are already
  normalized relative to the head crop, so the face bbox they imply is
  converted back to frame-absolute coordinates
  (`adapters.crop_relative_to_frame_xyxy`) before slicing, avoiding
  compounding the head crop's own (small) resolution loss on top of an
  already-small face region.
- **Fixation detection runs on the *raw* gaze angle; the One Euro filter
  runs on the fixation's confirmed mean, not the raw per-frame angle.**
  Deliberate ordering, not arbitrary: feeding already-smoothed values into
  fixation detection would blunt genuine saccades into looking like slow
  drifts, undermining the `fixation_max_dev_deg` check's whole purpose
  (telling a real held gaze apart from one mid-movement). The One Euro
  filter's job is display/fusion stability frame-to-frame *once* a
  fixation is already confirmed trustworthy, not deciding trustworthiness
  itself.
- **A gap longer than a blink ends a fixation even when nothing was fed
  during it, and each new fixation starts with fresh One Euro filters.**
  `gaze_node` and the video script don't call the pipeline at all for a
  LOST track or a frame without a valid head pose, so `FixationTracker`
  sees such a gap as missing updates, not `None` readings. It applies
  `blink_gap_max_ms` to both: a reading more than that after the last one
  starts a new fixation, which must then hold for `fixation_min_ms` on
  its own. Before, the old fixation absorbed the reading and counted as
  held across the gap, so someone coming back from a 3 s occlusion looking
  roughly where they had been was iris-fixating on their first frame
  back. The yaw/pitch smoothers restart with each new fixation, after a
  saccade as well as after a gap. Carried over, they pulled the new
  fixation toward the previous one's angle (17.4° on the first frame after
  a 0° -> 20° saccade), since `dt_seconds` is the frame interval, not the
  time since they last ran.
- **Iris never partially overrides head pose - it's all-or-nothing per
  frame** (`fusion.fuse`): an iris reading that's gated, estimated, and
  fixating but implausible against head pose (`max_eye_head_deg`) falls
  back to head-only entirely, not some blended value. Matches the design
  doc's own framing ("privire - cap peste asta -> privirea se arunca" -
  thrown away, not down-weighted) and avoids inventing an untested blending
  rule where the doc specifies a hard switch.
- **The `max_eye_head_deg` plausibility check stays horizontal (yaw
  only).** It decides which source feeds the 3D angle, not whether the
  person faces the robot. Checked whether it should be 3D (2026-11-30): on
  all 51 fixating iris readings across four clips (40 on `whatsapp_1010`
  18.25.26, 11 on `whatsapp_1017`, none on the other two 18.x clips) the
  yaw disagreement tops out at 11.7° and the 3D one at 13.1°, so a 3D
  check at 30° decides exactly the same. MobileGaze's pitch sits a median
  6° above 6DRepNet360's on those frames (10th-90th percentile -5..+12°),
  so a 3D check would spend part of the 30° on disagreement between the
  two models' pitch rather than on eye rotation. Revisit with footage where
  readings come near the limit.
- **Every "facing the robot" angle is a true 3D angle, from yaw and pitch
  (2026-11-30, requirement AW-10).** MobileGaze's yaw/pitch, like head
  pose's, come from a face crop alone, so they are relative to the
  camera-to-head ray (see `head_pose.md`, "Ray-relative, not
  axis-relative"). `fusion.fuse` picks the source (iris or head) and
  returns its yaw *and* pitch, and `gaze_robot_deg` is that direction's
  unsigned 3D angle to the camera (`human_head_pose.geometry.
  angle_to_camera_deg`), 0..180. The phase-2 decision takes the same
  yaw/pitch, rotates them out of the ray frame into the optical frame
  (`camera_model.ray_frame_to_camera_frame`, using the reference pixel's
  ray) and measures the angle to the robot's centre (`theta_to_robot_deg`).
  With all `camera_offset_*` zero the two angles are equal. So: with a
  distance estimate, the decision is the cone test on the angle to the
  robot's centre; without one, consumers fall back to a flat threshold on
  the angle to the camera (`aware_threshold_deg`, 45). Before this,
  `gaze_robot_deg` was `yaw - bearing_deg`, signed and pitch-blind, and the
  phase-2 vector was taken as already being in the optical frame - see
  "Empirical validation: 3D angle to the robot" for what changed.
  The field kept its name and type (float32) rather than getting a new one:
  no consumer used its sign (all thresholded `abs(...)`), and two "facing"
  angles side by side would invite deciding on the wrong one.
  `human_visualization.adapters.is_looking` keeps its `abs` so recordings
  from before still read the same.
- **LOST tracks get no gaze, whatever head pose they arrive with.** Like
  `head_pose_node`, `gaze_node` only processes ACTIVE tracks and untracked
  detections (`state == ""`). A `LOST_KALMAN`/`LOST_GALLERY` track carries
  its last match's keypoints, so its head crop, face crop and phase-2
  reference pixel would all come from wherever the person used to be. It
  is republished with `head_pose_valid=false` and its head-pose fields
  zeroed (the "all zero" `PersonDetection.msg` promises for an invalid
  head pose), every gaze field at its default (`sees_robot=false`,
  `distance_method=""`), and everything else unchanged. The node checks
  `state` itself (`human_head_pose.adapters.has_fresh_keypoints`) instead
  of relying on `head_pose_valid`, so input from an older
  `head_pose_node`, or a bag recorded before it skipped LOST tracks, can't
  leak through. A LOST track's fixation/smoothing state is still kept
  (`prune` gets every published `track_id`), but the gap itself ends its
  fixation (see the fixation-gap point above). The video script already
  skipped non-ACTIVE tracks this way.

### Phase 2: the geometric decision rule

Three new modules, each a pure, independently-testable function per the
design doc's own "Adaptoare" principle - no vendored model involved, this
is all project-owned geometry:

- **`camera_model.py`**: started as a minimal pinhole model
  (`intrinsics_from_hfov`: focal length from `camera_hfov_deg` + image
  size, the same approximation `bearing_deg` makes); now re-exports the
  camera_info-based lens model from `human_head_pose.camera_model` - see
  "Camera model: camera_info, fisheye (AW-11)" below. `pixel_ray_camera_
  frame` back-projects a pixel into a 3D unit ray in the camera optical
  frame (`+x` right, `+y` down, `+z` forward). `ray_frame_to_camera_frame`
  takes a direction given relative to that ray (head pose / MobileGaze
  yaw-pitch via `human_head_pose.geometry.yaw_pitch_to_vector`) into the
  optical frame: the ray frame is the camera panned then tilted to look
  straight at the head, x kept level, no roll about the ray.
- **`distance_estimator.py`**: the design doc's own three-tier fallback
  (its "PARAMETRI · GEOMETRIE + TRAIECTORIE" slide), cascading by what's
  actually visible this frame: ground-plane projection from an ankle
  keypoint (preferred - it's measuring this specific person, not assuming
  average proportions), then a shoulder-width size prior
  (`shoulder_width_prior_m=0.40`) if feet aren't confident, then a
  person-height size prior (`person_height_prior_m=1.70`, using the
  detection bbox height) as the last resort. Returns which tier fired
  alongside the number (`distance_method`), not just the distance, so a
  bad estimate can be traced to its source rather than trusted blindly.
- **`geometric_decision.py`**: `robot_cone_half_angle_deg` is literally
  `atan(robot_radius_m / distance_m)` from the slide. `evaluate()` computes
  the real angle between the gaze vector and the direction to the robot
  (`angle_between_deg`, a plain 3D dot product/arccos - no small-angle
  approximation), then applies the doc's two separate, independently-useful
  tests: `sees_robot` (peripheral - within the cone + `peripheral_buffer_
  deg`, widened by `head_only_extra_deg` when the fused source this frame
  is head-only rather than iris) and `direct_contact` (strict,
  distance-independent - within `theta_contact_deg` regardless of distance
  or source). `head_only_extra_deg` only ever widens `sees_robot`, never
  `direct_contact` - a coarser signal should get more peripheral-vision
  benefit of the doubt, not an easier claim to "direct eye contact."
- **The camera isn't assumed to sit exactly at the robot's center anymore**
  (`camera_model.CameraRobotOffset`, `config/robot_rig.yaml`). The person's
  full 3D position is reconstructed in camera-optical-frame coordinates
  (`camera_model.person_position_camera_frame` - a unit-ray scale for
  `ground_plane`'s true straight-line distance, a depth-correct
  unnormalized-ray scale for `shoulder_width`/`height`'s focal-length
  depth estimate) and compared directly against the robot's own position,
  also in camera coordinates (`camera_model.robot_center_camera_frame`).
  Both `theta_to_robot_deg` and `distance_m` (now genuinely "distance from
  the *person* to the *robot*," not to the camera) fall out of that single
  3D subtraction - no separate "direction" computation needed.
- **The offset is measured along the camera's own axes (right/down/forward
  from the lens), not the robot's body frame.** Deliberately sidesteps
  ever needing to know which way the robot's body itself faces - the cone
  test treats the robot as a plain sphere of `robot_radius_m`, with no
  orientation, matching the design doc's own model exactly - and it's
  arguably the easier thing to actually measure on a real robot: stand at
  the camera, measure forward/right/down to the robot's body center, done.
  Correct as long as the camera is rigidly bolted to the robot body (not a
  separately-moving gimbal/pan-tilt - not supported, see "Not done yet").
  All-zero offset (the project's original simplifying assumption) is still
  the default, and was confirmed to reduce the math to exactly the same
  result as before this change (`direction_to_robot == -unit_ray` to full
  float precision) - this is a strict generalization, not a rewrite of
  already-validated behavior.
- **Verified the offset matters more up close than far away, as it
  physically should** - not just assumed to work from the math. A fixed
  0.3m lateral camera-to-robot offset: at 10m, a gaze aimed exactly at the
  camera is only 1.7° off the true direction to the robot (passes both
  `sees_robot` and, barely, `direct_contact`); at 1m, the same offset
  produces a 16.7° error (still clears the wider `sees_robot` cone at that
  distance, but fails `direct_contact`'s stricter 12° regardless of
  distance). Confirmed again on real footage (today's close-range,
  handheld clip): a realistic offset (camera 0.3m above and 0.15m forward
  of the robot's own body) drops `sees_robot` from 361 to 99 of the same
  1184 frames - this clip's subjects are mostly close to the camera
  (median ~1.25m, see "Empirical validation: phase 1 vs. phase 2"), exactly
  the regime where the offset should matter most.
- **Reference pixel for the ray: nose, falling back to the eye midpoint**
  (`_evaluate_geometric` in `gaze_pipeline.py`) - picked straight from
  keypoints, not from the MediaPipe/head-crop pipeline, specifically so the
  geometric decision still runs on frames where iris gating failed outright
  (`gaze_robot_deg` already does this; phase 2 matches that behavior
  rather than silently narrowing coverage). The same pixel's ray is what
  the gaze vector is rotated by, out of the head's ray frame and into the
  optical frame, before it's compared with the robot's centre.
- **Gaze vector uses real pitch, not an assumed zero.** `head_pitch_deg` is
  threaded through from B1 (previously computed but discarded everywhere -
  `_pitch, yaw, _roll = pose`); iris pitch is now smoothed with its own One
  Euro filter instance, riding along whenever a fixation's yaw already
  confirmed trustworthy (`_pitch_smoother_for` in `gaze_pipeline.py`) -
  fixation itself stays a yaw-only decision, matching the design doc,
  pitch just isn't thrown away anymore once yaw says to trust the frame.
- **Calibration is placeholder values, explicitly, not a real deployment
  rig's measurements** (`camera_height_m=1.2`, `camera_pitch_deg=0.0`,
  `robot_radius_m=0.3`) - this project has only ever run against recorded
  phone video with no known camera mount. `sees_robot`/`direct_contact` are
  only as physically meaningful as these three values; everything else in
  phase 2 (the math, the fallback cascade, the two-test structure) is
  deployment-independent and already verified against hand-computed
  expected values (see "Empirical validation").

### Iris-position veto

Head pose alone can't tell "head toward the camera, eyes looking elsewhere"
apart from real looking. On the manually labeled WhatsApp clip
(`data/ground_truth/whatsapp_1017_headpose.*`, see `labeling_tool.md`) that
case was 271 of the man's (track 2) false positives - head yaw within a few
degrees of the camera, eyes turned clearly to the side. MobileGaze couldn't
fix it: his eyes are under `min_eye_px` (12px) in 445 of 647 frames, and
even with the floor lowered to 8px every one of his 379 MobileGaze readings
then failed fixation (the reading jitters more than `fixation_max_dev_deg`
at that size). A yes/no "are the eyes aimed at the camera" check doesn't
need fixation-level precision, so it's done separately:

- `mediapipe_gate` reports `iris_horiz_pos`: where the iris sits on the line
  between the eye's two corners (0 = image-left corner, 1 = image-right,
  ~0.5 centred), averaged over both eyes. Set whenever MediaPipe found a
  face, even on frames the gate otherwise rejects - the veto is not bound by
  `min_eye_px`.
- `gaze_pipeline._apply_iris_veto`: someone looking at the camera with their
  head turned by `yaw` degrees has their iris near
  `0.5 + iris_shift_per_yaw_deg * yaw`. On a frame whose fused source is
  head-only, an iris more than `iris_veto_max_offset` eye widths from that
  sets `eyes_averted` and forces the geometric `sees_robot`/`direct_contact`
  to False (`dataclasses.replace`, so `gaze_node` publishes the vetoed
  decision with no message change). Since 2026-11-16 this applies to
  iris-sourced frames too (see "Veto on iris-sourced frames" below).
  `gaze_robot_deg` (the angle) is never touched; a consumer that thresholds
  that angle itself has to check `eyes_averted` too (the video script's
  flat fallback does).

Choices, each from the same labeled data (iris landmarks recorded on every
labeled frame where MediaPipe found a face - 893 of them):

- **Correct for head turn with the raw head-pose yaw, not `yaw - bearing`.**
  The slope fitted against `yaw - bearing` came out ~0 and vetoed no more
  than no correction at all (207 vs 211 of 317 false positives at the same
  threshold); raw yaw vetoed 246. Consistent with 6DRepNet360 reading yaw
  from the face's appearance, i.e. relative to the viewing ray - the same
  finding the 3D angles were later built on (`head_pose.md`, "Ray-relative,
  not axis-relative"), so the veto stays on raw yaw. The slope's
  sign is tied to `HeadPoseEstimator`'s yaw sign and the image-left-to-right
  corner ordering; `head_pose_node` passes that yaw through unchanged.
- **Centre fixed at 0.5, only the slope fitted** (0.0027 per degree). A
  fitted centre (0.494) gained nothing.
- **Leave-one-person-out** (fit the slope on two people, test on the third,
  threshold 0.12): 248 of 317 head-pose false positives vetoed, 7 of 509 true
  "looking" frames wrongly vetoed - holds across these three people, not
  just in-sample.
- **No extra eye-size floor for the veto.** It works from 8px eyes up; below 8px (17
  frames) it never fired. `mp_min_head_px` already keeps eyes at 7px or more
  on this footage.
- **Applies on blink frames too.** Noisier there (3 of the 9 wrong vetoes
  came from 109 blink frames) but still net positive (17 false positives
  removed).
- **No "eyes closed means not looking" rule.** On this clip the not-looking
  frames had slightly *more* open eyes than the looking ones for two of the
  three people, and nobody closed their eyes for long - no evidence for it
  yet.

End to end on the same clip (full pipeline, `head_only_extra_deg=35`,
scored against all three people's labels):

| | precision | recall | F1 | false positives |
|---|---|---|---|---|
| veto off (`iris_veto_max_offset` >= 1.0) | 0.60 | 0.88 | 0.71 | 351 |
| veto on (0.12) | 0.83 | 0.86 | 0.85 | 105 |
| man (track 2), off -> on | 0.38 -> 0.79 | 0.93 -> 0.91 | 0.54 -> 0.84 | 271 -> 44 |

With the veto off the export is identical, row for row, to the run before
it existed.

Since 2026-12-29 the check no longer touches `sees_robot`: it only decides
`direct_contact`, with a limit of 0.05 - see "Two levels: robot in view /
clear look". The measurements below are from before that.

### Veto on iris-sourced frames (2026-11-16)

The veto first skipped iris-sourced frames, assuming MobileGaze had already
accounted for the eyes. The first live run on the Unitree R1 showed
otherwise: close up, with eyes large enough for the iris path to engage,
the person looked away with the eyes only, the iris landmarks were clearly
off-centre, and it still said "looking". MobileGaze is trained on Gaze360,
whose gaze mostly follows the head, and the `mobileone_s0` variant has
~12.6° error, so an eyes-only glance can stay inside the iris branch's
`sees_robot` allowance (robot cone + `peripheral_buffer_deg`, ~22° at 1 m).
The veto now runs on every frame with face landmarks, whatever the source.

Checked on the labeled WhatsApp clip (full chain, `--head-only-extra-deg
35`): the score is unchanged (TP 510, FP 105, FN 82). Its 11 iris-sourced
frames are all labeled "looking" and sit at iris offset 0.000-0.024, far
under 0.12, so none were wrongly vetoed. That clip has no iris-sourced
false positives, so it can't show the gain; the R1 footage would.

### Camera model: camera_info, fisheye (AW-11, 2026-12-10)

Every pixel -> direction step (the head's viewing ray that head pose /
MobileGaze yaw-pitch are relative to, the person's position, the three
distance tiers, head pose's `bearing_deg`) used to assume an undistorted
pinhole from `camera_hfov_deg`. On a wide or fisheye lens that's badly
wrong away from the centre - on the R1's 146 deg lens a person halfway to
the edge reads ~58 deg off-axis instead of ~37 - so the angle to an offset
robot, the distance and the cone were wrong exactly where people usually
stand. Requirement AW-11.

**The model** (`human_head_pose/camera_model.py`, shared with head pose so
both agree; `CameraIntrinsics` is the same class as before, with optional
distortion fields): built from a `sensor_msgs/CameraInfo` - K plus
`distortion_model` `plumb_bob` / `rational_polynomial` (OpenCV's standard
model, undone with `cv2.undistortPointsIter` run to convergence) or
`equidistant` (also accepted as `fisheye` / `kannala_brandt`: OpenCV's
fisheye model). The fisheye model is inverted directly (Newton on
`theta_d = theta (1 + k1 theta^2 + ... + k4 theta^8)`, same as
`cv2.fisheye.undistortPoints`, which the tests check it against) because
OpenCV clamps theta at 90 deg: a 146 x 124 deg equidistant image's corners
are ~96 deg off-axis. Two primitives everything else uses:
`rays(pixels)` (unit rays, any angle) and `normalized(u, v)` (the
undistorted point on the z = 1 plane, NaN past 90 deg) - sizes/depths are
measured there:

- head ray / `theta_to_robot_deg`: `pixel_ray_camera_frame` through the lens;
- ground plane: the ankle's undistorted `y` (needs the ankle's `u` too now);
- shoulder width / height priors: the two shoulders, or the box's top and
  bottom at its centre column, undistorted onto the z = 1 plane, where an
  object of size S at depth Z spans S / Z for any lens;
- shoulder/height person position: undistorted point x depth;
- `bearing_deg`: azimuth of the bbox centre's ray (`camera_model.
  bearing_deg_at`).

With no distortion each of these is exactly the old pinhole formula (tests
compare against the old formulas), so the `camera_hfov_deg` fallback gives
the same numbers as before.

**Selected at runtime** (`human_head_pose/camera_info_source.py`, used by
both `gaze_node` and `head_pose_node`), per image: `camera_info_file` (a
calibration YAML in the `camera_calibration_parsers` format that
`cameracalibrator` writes; a bad file stops the node at startup) if set;
else the latest valid CameraInfo on `camera_info_topic` (default: the
`camera_info` next to the image topic after remapping, image_transport's
convention); else `camera_hfov_deg` as an undistorted pinhole. The model in
use is logged once and again whenever it changes. An all-zero K (drivers
publish one for an uncalibrated camera) or an unknown distortion model is
ignored with a warning. If the images are a different size than the
calibration (resized/binned stream), K is scaled to match, with a warning.
`image_is_rectified: true` is for an image topic that is already rectified
(image_proc's `image_rect`): the model is then the CameraInfo's `P` with
no distortion. `full_pipeline.launch.py camera_info_topic:=...` overrides
the topic for both nodes.

Not handled: the stereo rectification rotation `R` (with
`image_is_rectified` on one eye of a stereo pair, rays are in the
rectified frame, a few degrees from the eye's own); the CameraInfo `roi`;
and the networks still see distorted face crops on a fisheye image - this
fixes the geometry, not the crops (a rectified image would fix both).

**Ground plane uses the full 3D ankle ray (fixed 2026-12-10):** the tier
used to measure the ankle ray's depression in the camera's vertical plane
only, ignoring its sideways component, so for an ankle far to the side it
under-read the straight-line distance by `sqrt(1 + x^2 + y^2) / sqrt(1 +
y^2)` (x, y on the z = 1 plane; ~2x at 60 deg to the side) - a too-short
distance widens the robot's cone and leans toward a false "aware". It now
intersects the full ray with the ground: `camera_height_m * sqrt(1 + x^2 +
y^2) / (y cos(pitch) + sin(pitch))`. This changes the pinhole fallback's
output too, but only for ankles off the principal point's column (at that
column it equals the old formula exactly).

Tests: `src/human_head_pose/test/test_camera_model.py` (fisheye ray at the
image edge = the analytic equidistant angle, with and without
coefficients; past 90 deg; OpenCV fisheye agreement; plumb_bob and
rational_polynomial round trip through `cv2.projectPoints`; fallback =
old formulas; rectified/P; YAML; scaling) and
`src/human_gaze/test/test_camera_model_geometry.py` (each distance tier and
the angle to an offset robot, for people up to ~70 deg off-axis on a
fisheye image, against true 3D geometry; fallback = camera_model omitted =
zero-distortion camera_info).

## Interfaces

Reuses `human_awareness_msgs/PersonDetection` a fourth time, extending it
again rather than introducing a parallel type (same reasoning
`human_tracking` and `human_head_pose` already give for their own
extensions):

- `iris_valid` (bool): an iris reading was gated through and estimated this
  frame at all (independent of whether it ended up trusted).
- `iris_fixating` (bool): `iris_valid` *and* held steady long enough
  (`fixation_min_ms`) to trust.
- `gaze_source` (string): `"head"` or `"iris"` - which signal actually
  produced `gaze_robot_deg` this frame.
- `iris_yaw_deg` (float32): the fixation-confirmed, One-Euro-filtered iris
  yaw, relative to the viewing ray like `head_yaw_deg` - 0 if not
  currently fixating.
- `gaze_robot_deg` (reused, now fused): the unsigned 3D angle, 0..180,
  between the fused direction (iris whenever `gaze_source` is `"iris"`,
  head otherwise) and the direction from the head to the camera, from yaw
  and pitch. Not bearing-subtracted (see "Every 'facing the robot' angle is
  a true 3D angle" above).
- `distance_m` (float32) / `distance_method` (string): phase 2's estimated
  distance from the **person to the robot** (not to the camera - these
  differ once `config/robot_rig.yaml`'s `camera_offset_*` is nonzero) and
  which fallback tier produced the underlying camera-to-person measurement
  (`"ground_plane"`/`"shoulder_width"`/`"height"`/`"none"`) - 0/`"none"` if
  no reference pixel was even available this frame.
- `theta_to_robot_deg` (float32): the real 3D angle between the person's
  gaze vector (rotated from the head's ray frame into the optical frame)
  and the true direction from the person to the robot's centre - the
  phase-2 counterpart of `gaze_robot_deg`, equal to it when all
  `camera_offset_*` are zero.
- `gaze_gate_reason` (string), `iris_offset` (float32, -1 = no face
  landmarks) and `eyes_averted` (bool), added 2026-11-16 for debugging live
  runs (`docs/context/run_recorder.md`): why the iris path did or didn't
  run, the veto's measurement, and whether it fired. Diagnostics only;
  nothing downstream decides on them.
- `sees_robot` (bool) / `direct_contact` (bool): phase 2's two decision
  outputs - peripheral ("robot is in view") and strict ("looking right at
  it") respectively. **Placeholder-calibrated** - see "Design decisions:
  Phase 2" before trusting these on anything but relative comparisons.

## Empirical validation so far

- **Full pipeline verified end-to-end at every layer, not just unit-tested
  in isolation**, each confirmed against real output rather than assumed
  from the code: `mediapipe.FaceLandmarker` on a real image (face + all 5
  iris landmarks per eye, confirmed by index); the vendored `MobileOneGaze`
  loading the real published checkpoint (zero missing/unexpected keys);
  the One Euro filter on synthetic noisy-constant vs. fast-ramp signals
  (variance cut from ~1.0 to ~0.014 on jitter, only ~1.5 degrees of lag on
  a real 42-degree movement over 0.5s); the fixation state machine
  (confirms at exactly `fixation_min_ms`, survives a blink-length gap,
  correctly resets on a genuine 70-degree jump); the fusion logic's three
  branches (iris/no-fixation/implausible) with direct assertions; a real
  ROS2 in-process run (`GazeNode` + a synthetic publisher, 20 published
  frames, 19 received, final frame shows a genuine `gaze_source="iris"`
  with a confirmed fixation) - the same "actually run it as a node, not
  just import it" standard `human_tracking_node`'s own docs hold to.
- **Real footage: engages genuinely, not just falls back to head-only
  every time.** On the first validated single-person clip (whatsapp,
  stationary, frontal, same clip used throughout `human_tracking.md`): 177
  track-frames with valid head pose, 43 (24%) reached a confirmed iris
  fixation and sourced `gaze_robot_deg` from it - visually spot-checked,
  the MediaPipe-derived face bbox sits tightly and correctly on the face
  in every checked frame.
- **A second, more dynamic multi-person clip (handheld, close-range,
  people often at an angle or moving) engaged far less: 0 of 1184 valid
  head poses reached a confirmed fixation.** Root-caused with direct
  instrumentation rather than left unexplained: 76% of attempts failed
  specifically at `min_eye_px` ("eyes too small"), measuring consistently
  12-15px against the design doc's own recommended 20px floor - confirmed
  by eye (not just numbers) that this isn't a crop/scaling bug: the saved
  head crops show a clearly visible, reasonably-sized, mostly-frontal face
  each time, just with a real corner-to-corner eye width smaller than the
  threshold at this crop size/distance/camera resolution. **This is a
  genuine calibration finding, not a defect** - `min_eye_px=20` (the
  design doc's own recommended value) is measurably strict in practice on
  real handheld footage at 640px detector input resolution, not just in
  theory.
- **Upscaling the head crop before MediaPipe gating was tested and
  rejected as a fix for the above, not assumed to help.** Raised the gate
  pass rate from 0.6% to 52% on the second clip, which looked promising -
  but overlaying the 1x and 2x-rescaled-back-to-1x landmark positions on
  the same crop showed them landing at essentially the same pixel (10.8px
  vs. 10.7px measured eye width, 1x-equivalent) - MediaPipe isn't finding
  new detail, it's reporting a larger *raw* pixel count because the
  threshold compares against whatever resolution it's handed. Upscaling
  before gating would game the metric, not fix it - confirms `min_eye_px`
  is doing its job correctly and the real eyes in this footage are simply
  small at native resolution.
- **`min_eye_px` lowered from 20.0 to 12.0, with the same kind of
  real-footage, both-directions evidence this project requires before
  changing a threshold** (e.g. `reid_threshold`'s own documented history) -
  not guessed. Swept 20/15/12/10/8 on the third (close-range, casual
  conversation) clip and checked, at every level, whether the iris
  readings that passed gating actually *agreed* with head pose
  (`|iris_yaw - head_yaw|`, independent of the `max_eye_head_deg=30`
  plausibility gate that would otherwise silently discard disagreeing
  ones) - median agreement stayed ~7 degrees at every tested value
  (15/12/10/8px), i.e. lower thresholds aren't letting noise through, the
  landmarks stay trustworthy even on small eyes (consistent with the
  upscaling finding above - MediaPipe's placement precision doesn't
  actually degrade here). Picked 12.0, not 8.0: engagement plateaus below
  ~10px (20 fixations at both 10px and 8px, no further gain) because two
  *other* gates take over as the dominant blockers at that point - on the
  same clip at 12px, `"eyes too small"` (471/1184) and `"head turned away
  from gaze range"` (468/1184, `max_yaw_gaze_deg`) are roughly tied, with
  `"iris not yet fixating or implausible vs head"` (200/1184) a distant
  third - going below 12px chases a threshold that's no longer the real
  bottleneck. Net effect on this clip: 0 -> 11 confirmed fixations (still
  a small fraction of 1184 - this is genuinely casual, handheld
  conversation footage, not a calibration/staring-at-the-robot scenario,
  so no threshold change makes iris the dominant signal here. The honest
  takeaway is in "Design decisions: Phase 2" below, not this threshold).
  Regression-checked on the first validated clip (24% fixation rate,
  min_eye_px was never the limiting factor there) - unaffected, as
  expected: 43/177, unchanged.
- **LOST tracks skipped, checked over ROS** (the same in-process run as
  `head_pose.md`'s: `HeadPoseNode` -> `GazeNode`, synthetic publisher, 5
  frames of an ACTIVE, a `LOST_KALMAN`, a `LOST_GALLERY` and an untracked
  detection with identical bbox and keypoints). On `human_gaze/gazes`,
  ACTIVE and untracked got a phase-2 decision (`ground_plane`); both LOST
  tracks came out with `head_pose_valid=false`, every gaze field at its
  default and id/state/bbox/keypoints unchanged. `GazeNode` alone, fed
  LOST tracks marked `head_pose_valid=true` with a facing head pose (yaw
  10°): `sees_robot=true` for them before the change, `head_pose_valid=
  false` with the head-pose fields zeroed, `sees_robot=false` and no
  phase-2 decision after, while the ACTIVE track with the same input
  still got `sees_robot=true`.
- **Fixation across a LOST gap** (scripted iris readings, with MediaPipe
  and MobileGaze stubbed, through the real `process_track` and through
  `GazeNode` over ROS): 0.4 s at 10°, 3 s LOST, then 10.5°. Before the
  fix the first frame back was already fixating and iris-sourced
  (10.0065° over ROS). Now it's head-only, the new fixation confirms 0.3 s
  later at exactly 10.5°, and the pitch smoother restarts too. A 0.25 s
  unfed gap (under `blink_gap_max_ms`) still keeps the fixation. On the
  labeled WhatsApp clip (full chain, `--head-only-extra-deg 35`) the
  score is unchanged: precision 0.829 / recall 0.861 (TP 510, FP 105,
  FN 82). 5 of 2001 export rows differ, all in `gaze_robot_deg`, by at
  most 2.2°, on iris frames of one person's second and later fixations,
  where the smoothers now restart. Fixation counts, `sees_robot` and
  awareness are identical.

### Empirical validation: phase 1 vs. phase 2

- **The flat phase-1 threshold produces real false positives, confirmed
  visually on real footage, not just suspected.** On a third clip (today's
  WhatsApp video, handheld, multi-person, casual conversation - iris never
  engaged at all here, 0 of 740 "looking" calls were iris-sourced), two
  concrete frames: a person turned ~33 degrees away mid-sentence, visibly
  talking to someone beside him, labeled `LOOKING AT ROBOT`; a person in
  profile, visibly facing and talking to two other people in the room, also
  labeled `LOOKING AT ROBOT`. Both are a direct consequence of the flat
  ±45-degree threshold having no notion of distance - the motivating case
  for building phase 2.
- **Phase 2's math independently verified against hand-computed expected
  values before trusting it on real footage** (not just "it runs without
  crashing"): `intrinsics_from_hfov` + `pixel_ray_camera_frame` at the
  principal point returns exactly `[0, 0, 1]`; `ground_plane_distance_m`
  with a level camera and an ankle pixel at the horizon correctly returns
  `None` (can't hit the ground), and with a known height/pixel offset
  matches the hand-computed value; `size_based_distance_m` round-trips a
  known real size/pixel width back to the exact distance it was derived
  from; `angle_between_deg` returns exactly 0 for identical vectors and 90
  for orthogonal ones; `robot_cone_half_angle_deg` matches `atan` by hand at
  two different distances; `evaluate()`'s `head_only_extra_deg` widening
  was confirmed to actually change the `sees_robot` outcome at the same
  real angle, depending only on `source` - all before ever running it on a
  frame of real video.
- **On the same two confirmed false-positive frames above, phase 2
  correctly rejects both** (`sees_robot=False`): the 33-degree-off frame
  (`theta=38.9` vs. a `cone=14.8` degree allowance at an estimated 1.1m) and
  the profile-view frame (`theta=51.8` vs. a `cone=1.5` degree allowance at
  an estimated 11.4m) - not a coincidence of the specific threshold value,
  the real angle genuinely doesn't clear the real cone in either case.
- **Across the full clip, phase 2 cuts "sees robot" calls by about
  half with the (default) zero camera-to-robot offset** (740 flat-
  threshold "looking" calls -> 361 `sees_robot=True`) and reports **zero
  `direct_contact`** the entire clip - expected, since iris never engaged
  on this footage at all (see above) and head-only gaze has no confirmed
  pitch-plus-yaw precision to support a strict, distance-independent
  claim. With a realistic nonzero offset (camera 0.3m above, 0.15m forward
  of the robot's own body - a plausible mast-mounted camera), `sees_robot`
  drops further, to 99 - this clip's subjects are mostly close to the
  camera (median ~1.56m), the regime where the offset matters most (see
  "Design decisions: Phase 2"). Consistent with phase 2 being strictly
  more conservative than the flat threshold it replaces, not a
  free-floating separate number.
- **One real robustness gap, found and deliberately left open rather than
  silently patched: an unclamped outlier distance estimate.** Across the
  same clip (zero offset), `distance_m` ranged from 1.09m to a
  clearly-wrong 378.7m (median 1.56m) - almost certainly a near-degenerate
  shoulder-width measurement (a near-profile view collapsing the pixel
  width toward zero). This doesn't cause an incorrect `sees_robot=True`
  claim (an inflated distance only *shrinks* the cone, making both tests
  strictly harder to pass that frame - fails safe, not unsafe), so it was
  not an urgent fix, but it's a real data-quality gap worth fixing before
  this distance value is used for anything beyond the cone test itself
  (e.g. logged, or consumed by a future stage) - see "Not done yet".
- **Distance-tier usage on real handheld footage**: `shoulder_width` fired
  far more often than `ground_plane` (887 vs. 173 of 1060 frames with a
  distance estimate) - ankles are frequently out of frame or
  low-confidence in handheld vertical video, so the fallback tier, not the
  preferred one, is realistically the common case on this kind of footage.
- **A real bug, found by the project owner re-watching the rendered
  video, not caught by any of the numeric checks above: the test script's
  main "LOOKING AT ROBOT" label was still driven by the flat phase-1
  threshold, not phase 2, even after phase 2 was built and verified.**
  Phase 2 was only ever drawn as a *second*, separate diagnostic line
  (`[phase2] ...`) next to the still-phase-1-driven headline label - so
  every numeric validation above was checking phase 2's own output
  correctly, but the thing actually displayed to a human watching the
  video never used it. Fixed in `test_tracking_head_pose_and_gaze_on_
  video.py`: the label now uses `geometric.sees_robot` whenever a distance
  estimate exists this frame (true for essentially every active-track
  frame, 1184/1184 before this specific fix was involved - the geometric
  result is almost always available once the head pose itself is valid),
  falling back to the flat threshold only for frames phase 2 genuinely
  couldn't evaluate at all. The two separate `[phase1]`/`[phase2]` overlay
  lines were removed at the same time (per the project owner's request) -
  there's now one label, and it's the correct one. **Lesson, not just a
  fix**: a numeric regression suite (what every check in this doc up to
  this point was) verifies the *computation*; it doesn't verify the
  computation is actually *wired to what gets shown*. Both need checking.
- **`head_only_extra_deg` lowered from 15.0 to 10.0, found via the same
  re-watch.** Even after the label bug above was fixed, id2 still showed
  genuine false "LOOKING" moments close to the camera (frame 30 of the
  third clip: head turned ~25 degrees, `theta=31`, still passed because
  `cone(13.2) + peripheral_buffer_deg(5) + head_only_extra_deg(15) =
  33.2`). Root cause: at close range the robot's own cone is already wide,
  and since iris essentially never engages on this footage (see above),
  every decision falls back to head-only, which stacks another 15 degrees
  on top - generous enough that a real 25-31 degree head turn still
  cleared it. `head_only_extra_deg=15` is the design doc's own default,
  never validated against real footage (same situation `min_eye_px` was
  in). Swept 15/10/5/0 on the third clip (361/255/51/2 `sees_robot` calls)
  and picked 10 by checking specific frames, not just the aggregate count:
  frame 30 (the false positive above) correctly flips to NOT LOOKING;
  frame 60 (head turned only ~17 degrees, genuinely oriented toward the
  camera, a hand visibly gesturing in frame) correctly stays LOOKING;
  frame 2 (head yaw ~5 degrees, squarely facing the camera) stays LOOKING
  while the person beside him, in profile and talking to someone else in
  the same frame, correctly shows NOT LOOKING. Regression-checked on the
  three earlier clips: a small, proportionate drop on each (53->45,
  166->165, 292->275) - nothing like the large, specifically-false-positive
  drop on the problem clip (361->255) - the signature of a genuine
  calibration fix, not an over-correction.
- **`head_only_extra_deg` raised from 10.0 to 35.0 (2026-11-17), against
  labeled footage rather than single frames.** The 10.0 above was picked by
  eye on one clip to drop one false positive; scored against labels, the
  full chain at 10.0 loses most real looks. Labeled `whatsapp_1017` clip,
  full chain, iris veto on: 10.0 -> precision 0.835 / recall 0.299, 35.0 ->
  0.829 / 0.861 (matches the veto table above, which was already measured
  at 35). A new clip (`whatsapp_1117_06`, three people standing side-on and
  glancing at the camera, roughly labeled from contact sheets) gave 0
  `sees_robot` at 10.0 and precision 0.95 / recall 0.96 at 35.0. Iris never
  engaged on either clip (eyes 8-11px wide at 576px portrait), so every
  decision there was head-only.
  - **Why ~48 degrees total is the right ceiling, not just a fitted
    number.** Eyes rotate at most ~45 degrees from where the head points;
    beyond that a person cannot be looking straight at the robot. On both
    clips the share of labeled "looking" frames by horizontal head-vs-robot
    angle drops off a cliff exactly there (0-45: 40-93% looking; 45-60:
    4-15%; >60: 0-4%), and a cutoff sweep on the 3D angle peaks at 48-50
    (combined F1 0.89-0.90).
  - **Tried and rejected: confidence zones** (head within ~20 degrees =
    normal glance, 20-45 = side-eye with lower awareness weight, 45-100 =
    peripheral). The 20-45 band wasn't clearly less reliable than under 20,
    and weighting it lower made awareness worse on the side-on clip (29%
    of frames falsely aware vs 2%). A separate horizontal/vertical limit
    only tied the single 3D cone (F1 0.88 vs 0.89).
  - **Measured angles here were inflated by the camera model, not just head
    pose noise.** Truly-looking frames read ~10-40 degrees "above" the
    robot, so almost nothing measured under 20 degrees even when looking.
    Most of that was the frame error fixed on 2026-11-30 (head pitch is
    ray-relative and was read as optical-frame; faces sit 10-40° above the
    optical axis in this portrait footage): truly-looking frames now read a
    median 16.5° (quartiles 8-24°), and 35 still ties for the best F1 (see
    "Empirical validation: 3D angle to the robot"). On the R1 with its real
    calibration 35 may still prove generous - re-check against a labeled
    run recorder session.
  - Also tried for a hard side-eye (head turned past the cone, eyes on the
    robot): lowering `min_eye_px` to 6 and lifting `max_yaw_gaze_deg`/
    `max_eye_head_deg` gives MobileGaze readings but they never hold a
    fixation, and at these eye sizes they don't separate looking from not
    (AUC 0.49); a "head up to 55-70 if the landmark iris is centred" rule
    added only false positives (someone looking away read as centred).
    Side-eye beyond ~45 degrees needs more pixels on the eyes.

### Empirical validation: 3D angle to the robot (2026-11-30)

What changed (requirement AW-10, see "Every 'facing the robot' angle is a
true 3D angle"): head and iris yaw/pitch are read as relative to the
viewing ray, `gaze_robot_deg` became the unsigned 3D angle to the camera,
and phase 2 rotates the direction out of the ray frame before aiming it
at the robot's centre. Everything else, `head_only_extra_deg` included, is
unchanged. Runs: `scripts/test_tracking_head_pose_and_gaze_on_video.py`
with default arguments (70° HFOV, 1.2 m camera height, zero camera offset,
`--head-only-extra-deg 35`, iris veto on), GPU, scored with
`scripts/score_predictions.py` against
`data/ground_truth/whatsapp_1017_headpose.labels.json`.

| `whatsapp_1017`, full chain | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| before | 0.829 | 0.861 | 0.845 | 510 | 105 | 82 |
| after | 0.855 | 0.905 | 0.879 | 536 | 91 | 56 |
| head pose only (`test_tracking_and_head_pose_on_video.py`, no veto), before | 0.601 | 0.894 | 0.719 | 529 | 351 | 63 |
| head pose only, after | 0.600 | 0.922 | 0.727 | 546 | 364 | 46 |

- 70 of 1519 track-frames changed their looking call (4.6%: 42 to
  looking, 28 away); frame-to-frame flicker unchanged (79 -> 80).
- The 11 iris-sourced frames (10 labeled "looking") were all
  `sees_robot=False` before, 10-23° off; now all read 3-7° from the robot,
  `sees_robot` and `direct_contact` true. `direct_contact` overall went
  from 0 to 236 frames on this clip: angles are no longer inflated by the
  frame error.
- `head_only_extra_deg` re-swept on the new angles (offline, from the
  export): 25 -> F1 0.870 (P 0.875, R 0.865), 30 -> 0.879 (0.869 / 0.889,
  79 FP), 35 -> 0.879 (0.855 / 0.905), 40 -> 0.873 (0.835 / 0.916, 107
  FP). 30 and 35 tie; 35 stays (the eye-rotation reasoning above, more
  recall for the same F1).

Unlabeled clips, same command (looking calls before -> after, track-frames
whose call changed):

- `whatsapp_1010` 18.25.26 (one person, frontal, iris engages on 40
  frames): 192 -> 197, 5 of 209 changed (2.4%, all to looking);
  `direct_contact` 65 -> 132.
- `whatsapp_1117_03` (a group, mostly 3-7 m away): 893 -> 880, 215 of 3798
  changed (5.7%: 101 to looking, 114 away); flicker 118 -> 95. Nearly all
  are heads turned 40-50° at distance, where the allowance is ~42-45° and
  dropping the bearing term moved them a few degrees either way.
- `whatsapp_1117_06` (three people side-on, glancing at the camera): 326
  -> 260, 74 of 917 changed (8.1%: 4 to looking, 70 away); flicker 14 ->
  27. 69 of the 70 are one person at the right edge (bearing +23°) with her
  head turned ~52° toward image-left. Checked by eye on 8 frames: in the
  38-51, 174-187 and 237-258 runs she is side-eyeing the camera (looking:
  48 of these 50 frames are now missed); in 2-22 and 82-89 she is looking
  left or down (not looking: 21 frames, now correctly rejected). Her head
  reads 51-53° from the camera in the first case and 54-56° in the second,
  so head pose can't separate them, and the old `yaw - bearing` only
  called them all "looking" because her bearing happened to offset her
  head turn. `head_only_extra_deg` 40 would get back 41 of the 50
  side-eye frames, but would also call 10 of the 21 looking-away frames
  "looking" and add 16 false positives on the labeled clip; 45 gets 45/50
  and 19/21.

### Empirical validation: R1 footage and the below-robot limit (2026-12-14)

First labels on robot footage: R1 run `r1_20261118_122231` (eye camera,
1280x720, 10 fps), P1 and P2 labeled looking / not looking over 791
frames (only 13 "looking"), plus a noticed moment each. Also
`whatsapp_1117_04`, P2 and P3 over 769 frames. Replays:
`scripts/test_tracking_head_pose_and_gaze_on_video.py` on the GPU with R1
rig values for the R1 clip (`--camera-height-m 1.10 --camera-offset-right-m
-0.03 --camera-offset-down-m 0.25 --camera-offset-forward-m -0.08`, 70°
pinhole: no calibration for the R1's 146° lens). The replay numbers P1/P2
the other way round from the live run, so its score uses a copy of the
labels with tracks 1 and 2 swapped.

| clip | P | R | FP rate | TP | FP | FN |
|---|---|---|---|---|---|---|
| `whatsapp_1017` (unchanged by this) | 0.855 | 0.905 | 0.080 | 536 | 91 | 56 |
| `whatsapp_1117_04` (unchanged by this) | 0.662 | 0.911 | 0.119 | 143 | 73 | 14 |
| R1, live on 2026-11-18 (old 2D angle) | 0.055 | 0.846 | 0.241 | 11 | 188 | 2 |
| R1, current code, before | 0.054 | 0.692 | 0.203 | 9 | 158 | 4 |
| R1, current code + `head_only_max_below_deg` 30 | 0.083 | 0.692 | 0.127 | 9 | 99 | 4 |

What the R1 errors are, from the frames:
- **Head down at a phone or the table counts as "looking".** Seated people
  4-5 m away bend their head 35-40° down to a phone; the 3D angle to the
  robot (~33-36°) sits inside the head-only tolerance (~43°: 35 + 5 + the
  robot's ~3° cone). `head_only_extra_deg` exists for eyes turned
  *sideways* toward the robot, not for a head bent down, so head-only
  frames looking more than `head_only_max_below_deg` (30°) below the robot
  no longer count as `sees_robot` (`geometric_decision.below_robot_deg`:
  elevation of the direction to the robot minus that of the gaze, so a
  robot body well below its camera still counts as looked at). Iris frames
  aren't limited. 158 -> 99 false frames on the R1 clip, nothing changed on
  either phone clip. Offline sweep (on ray-relative head pitch): 30° / 25° /
  20° gave R1 89 / 85 / 81 false frames with no cost on the phone clips; 15°
  started losing real looks there (1017 recall 0.905 -> 0.880).
- **Face toward the robot, eyes on a phone** (most of the remaining false
  frames, e.g. P1 at frames ~10 and ~160-330). The head is only 10-20°
  down, so no head-angle rule separates this from a real look; at 4.3 m
  the face is too small for MediaPipe (`mp_min_head_px`), so there is no
  eye reading. Needs eye information (higher resolution, a calibrated lens)
  or more frames, not a tighter head threshold.
- **The iris veto removed real looks**: P2's look at frame 106 (offset
  0.13) and P1's at 109-112 (0.13-0.19) against the 0.12 limit, which was
  fitted on one phone clip. The R1's lens runs on the 70° pinhole fallback,
  which bends exactly the off-centre geometry the veto relies on.

Awareness on this clip (noticed moments P1 @108, P2 @106): P2 detected
+17.6 s late before the limit, +32.7 s after it (the frames that raised it
earlier were head-down ones); P1 is still "aware" from frame 17, about 9 s
early, from frames 3-10 (face toward the camera, eyes on a phone) and the
phone posture hovering at -29..-32° on a few frames. Two labeled people, so
treat these as cases, not rates.

### No face / 45° cap for head-only frames (2026-12-20)

With the R1 distances corrected (estimated fisheye lens + the measured
25° head tilt, see `trajectory.md` "R1 lens"), seated people measure
1.5-1.7 m instead of ~4.4 m, and R1 precision got worse (122749 0.637 ->
0.553, 122231 0.078 -> 0.051). Two geometric reasons:

- the head-only allowance is cone + 5 + 35 and the cone is atan(0.3 / d):
  ~44° at 4.4 m, ~51° at 1.6 m, so heads turned 45-52° away started to
  count - most of those frames already said "head turned away from gaze
  range";
- the robot centre sits 0.25 m below the camera, so up close a head bent
  over a phone is a few degrees less "below the robot" and slipped under
  the 30° head-down limit (P2 over his phone: 11 -> 46 false frames).

Every "looking" frame on all four labeled clips is head-only (0 iris
frames on R1; ~12 px eyes), and the iris position doesn't separate true
from false looks there (0.46-0.52 vs 0.45-0.55), so the fixes are on the
head-only path:

- **`head_only_requires_face`** (true): MediaPipe got a big enough head
  crop (`mp_min_head_px`) and found no face - head bent down, back of the
  head, occluded - so the head pose isn't trusted for "looking":
  `sees_robot`/`direct_contact` false (unknown, not "looking away").
- **`head_only_max_total_deg`** (45): caps the whole head-only allowance
  instead of letting it grow as people come closer; 45 = `max_yaw_gaze_deg`
  and the eye-rotation limit already cited above.

Replayed (not re-decided offline), all four labeled clips, R1 with lens +
pitch 25, labels remapped per frame by box overlap (a replay's track IDs
differ from the live run's, and swap mid-clip on 122231):

| clip | before (P / R / FP rate) | no face + cap 45 |
|---|---|---|
| R1 122749 | 0.553 / 0.957 / 0.142 | **0.754 / 0.935 / 0.056** |
| R1 122231 | 0.051 / 0.769 / 0.240 | **0.099 / 0.692 / 0.105** |
| phone 1017 | 0.855 / 0.904 / 0.080 | **0.874 / 0.892 / 0.067** |
| phone 1117_04 | 0.662 / 0.898 / 0.118 | **0.725 / 0.892 / 0.087** |
| all four | | 0.761 / 0.893 |

Awareness on 122231 (the only clip with notice labels): before, both
people were false "aware" from frame 17, ~9 s before they noticed the
robot. After: P1 aware 0.9 s after noticing; P2 stays unknown until much
later (+124 s) - late, but not a false "aware".

122231 stays low because only 13 of its 791 labeled frames are "looking"
(1.6%; 14-34% on the other clips). The ~80 false frames left there are
one person looking down at the other's phone with the head only ~13°
down, and turning 15-35° toward him while talking - indistinguishable
from real glances by head angle, and no eye signal at that resolution.
Tried and rejected: a stricter iris veto (122749 recall to 0.80 or
lower), "sustained blink + head below the robot" (catches nothing once
the geometry is right), a 20° head-down limit (no gain once no-face is
in; 15° costs phone recall).

### Two levels: robot in view / clear look (2026-12-29)

What counts as looking changed: people see a robot with their peripheral
vision, so the head doesn't have to point at it. That alone should raise
awareness only slowly; a fast rise is for a look that leaves no room for
interpretation (`awareness.md`, "Two speeds"). The two existing outputs now
carry exactly that:

- **`sees_robot`: the robot is in their field of view.** Head direction
  within 50° of the robot (`head_only_max_total_deg`; `peripheral_buffer_deg`
  45 + `head_only_extra_deg` 5 fill it), not aimed more than 30° below it
  (phone, table), and not a big head crop without a face. Eyes turned to a neighbour,
  or too small to read, no longer clear it.
- **`direct_contact`: a clear look.** Angle within `theta_contact_deg` (30°),
  eyes that passed every MediaPipe gate this frame (at least `min_eye_px`,
  open) and the iris within `iris_veto_max_offset` (0.05 eye widths) of where
  it sits looking at the camera. Before, a head within 12° was enough.

**Labels**: the 11 phone clips relabeled by eye, blind, 41 people, 15,609
person-frames: `clear`, `in_view` (gaze within about 45° sideways / 30° up or
down of the camera), `not_looking`, `unsure`. They and their rules are in
`test_output/claude_labels/peripheral/` (local, git-ignored).

| 11 phone clips | precision | recall |
|---|---|---|
| looking (`clear` + `in_view`), before (45° cap, 0.12 veto) | 95.4 | 64.2 |
| looking, now | 93.1 | 87.2 |
| clear look, before (old `direct_contact`) | 44.5 | 41.7 |
| clear look, now | 95.6 | 44.7 |

- Clear-look scores leave out frames an earlier labeling pass called "looking
  at the robot" but this one wouldn't call unmistakable (1,642 samples):
  neither a hit nor a mistake.
- Scored where the pipeline tracked the labeled person. Counting the 183 look
  frames where it didn't as misses, recall for looking is 84.5 (62.2 before).
- Head-angle cap sweep (precision / recall): 45° 93.5 / 79.7, 50° 92.5 /
  87.4, 55° 89.4 / 92.2.
- **Clear looks are missed on small eyes**: none found on `1010_c` (6 px eyes)
  and `1117_03`; with a lower eye floor precision drops (10 px: 75%). In the
  two R1 recordings the median eye is only ~11 px wide, mostly under the
  12 px floor, so there most looks will count as "in view" only.
- **Sunglasses are never a clear look.** MediaPipe guesses an iris behind dark
  lenses, which gave 31 of the then 49 wrong clear looks (precision 88.9), all
  one person in `1117_04`. The gate now compares the skin just under each eye,
  which glasses cover, with the cheek below it, and calls the eyes hidden when
  the darker side is under `dark_lens_max_ratio` (0.45). Bare eyes and clear
  glasses measure ~0.6-1, dark lenses ~0.2-0.4. The darker side is used, not
  the average, because mirrored lenses can reflect something bright on the
  other. At clear-look eye sizes it caught 65 of 65 dark-lens faces and 0 of
  1,330 others; a second person in sunglasses, not used to pick the limit, was
  caught in 99% of 289 faces (eyes 8 px or wider). Replayed, only those 31
  frames changed. `sees_robot` is unaffected. Lightly tinted lenses that leave
  the skin visible aren't caught, and none were in the clips.
- **Side-eye**: heads turned past 50° with the eyes on the camera stay missed
  (`1117_06`, recall 56%).
- Limits picked and scored on the same clips; the R1 recordings weren't
  relabeled with this definition.
- Tried for a day and replaced (2026-12-28): clearing `sees_robot` when the
  face was too small to check the eyes, plus a 0.08 veto. It suited the older
  "looking *at* the robot" definition (precision 59.0 -> 81.8, recall 81.2 ->
  71.7) but finds only 41% of looks under this one.

### Head-crop upscaling: tried, kept off (2026-12-14)

Question: the R1's eyes are ~11 px wide at 4-5 m (p10-p90 9-12.5 px on
`r1_20261118_122231`'s facing frames; 8.7 px median on `whatsapp_1117_04`)
- would super-resolving the head crop on the GPU give the eye stage usable
input?

**What actually blocks the eye stage** (facing frames, `|yaw| < 45°`,
`--min-eye-px 6` so the size check doesn't hide the later ones): R1 - 49%
"iris not yet fixating or implausible vs head", 28% "eyes closed (blink)"
(false blinks: EAR is noise on 3-4 px tall eyes), 21% no face, 10 frames ok;
`1117_04` - 75% not fixating, 23% blink. MobileGaze's raw yaw moves a median
8.5° (R1) / 12.5° (`1117_04`) between consecutive frames, so the 4°/300 ms
fixation check almost never holds. Lowering `min_eye_px` to 8 or 6 (=
plain bicubic, which is what MediaPipe does internally anyway) changed no
score on any of the four labeled clips.

**Tried**: `upscaler.CropUpscaler` (any `spandrel`-loadable SR checkpoint),
applied to the head crop before MediaPipe and MobileGaze
(`GazePipeline(head_upscaler=...)`; `min_eye_px` stays in original pixels,
MobileGaze gets its face crop from the upscaled crop, `face_bbox_xyxy` is
mapped back to frame pixels). Two x4 models, weights in
`~/.cache/human_gaze/sr/`: SwinIR-M classical (fidelity-trained, no GAN) and
Real-ESRGAN x4plus (GAN), from the official releases
(`github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`,
`github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth`). Face-restoration models (GFPGAN, CodeFormer) were
left out on purpose: their face prior draws plausible eyes, which is the
detail gaze is read from.

| Clip | Upscaler | P | R | FP | FN | iris-sourced frames |
|---|---|---|---|---|---|---|
| whatsapp_1017 | none | 0.855 | 0.905 | 91 | 56 | 11 |
| | SwinIR | 0.858 | 0.905 | 89 | 56 | 18 |
| | Real-ESRGAN | 0.846 | 0.899 | 97 | 60 | 10 |
| whatsapp_1117_04 | none | 0.662 | 0.911 | 73 | 14 | 0 |
| | SwinIR | 0.679 | 0.955 | 71 | 7 | 0 |
| | Real-ESRGAN | 0.688 | 0.815 | 58 | 29 | 0 |
| R1 122231 | none | 0.083 | 0.692 | 99 | 4 | 0 |
| | SwinIR | 0.089 | 0.846 | 113 | 2 | 2 |
| | Real-ESRGAN | 0.094 | 0.692 | 87 | 4 | 3 |
| R1 122749 | none | 0.647 | 0.935 | 47 | 6 | 0 |
| | SwinIR | 0.664 | 0.924 | 43 | 7 | 0 |
| | Real-ESRGAN | 0.750 | 0.913 | 28 | 8 | 1 |

- **The eye stage still almost never sources gaze** (0-18 frames a clip);
  frame-to-frame MobileGaze jitter stays 7-14°.
- **Every score change comes from the iris-position veto**, whose
  `iris_horiz_pos` moves when MediaPipe's landmarks move on the upscaled
  crop. Real-ESRGAN fires it more (R1 122231 518 -> 626 frames, 122749
  37 -> 62, 1117_04 93 -> 134): fewer false "looking" frames, but recall on
  1117_04 drops 0.911 -> 0.815. Side by side
  (`test_output/upscale_check/eyes_side_by_side.png`) it draws lid creases,
  under-eye shadows and a rounder iris that aren't in the frame, and
  MediaPipe's iris dot follows them - so its vetoes rest on invented
  pixels, against "prefer unknown over false aware". A plain stricter veto
  limit would be the honest way to get the same effect (not tried).
- SwinIR looks like a slightly sharper bicubic; small, mixed changes.
- **Phone clips**: both are 1024x576 WhatsApp recompressions, so even at
  1.4-1.7 m the eyes are only ~12 px (1017) and ~8.6 px (1117_04) wide -
  about R1-sized. On 1017 the iris is visible and MediaPipe's landmarks
  barely move with either model (iris-sourced frames 11 -> 18 with SwinIR,
  scores within 0.01). On 1117_04 track 2 wears sunglasses
  (`test_output/upscale_check/eyes_side_by_side_phone.png`): there is no
  eye to read, MediaPipe guesses one, and Real-ESRGAN paints glints and
  moves that guess - which is where its extra vetoes (93 -> 134) and the
  recall drop on that clip come from.
- R1 122231 awareness is identical with both (P1 aware 9.1 s early, P2
  +32.7 s late).
- Cost per head crop on an RTX PRO 6000: SwinIR ~130 ms (R1 replay 48.6 ->
  27.5 fps), Real-ESRGAN ~24 ms.

**Decision**: kept as an option, off by default, offline only
(`--head-upscaler <.pth>` on `scripts/test_tracking_head_pose_and_gaze_on_video.py`;
not a `gaze_node` parameter). The information isn't in the frame; the
levers that add real pixels on the eyes are the camera stream (the R1's
recordings are 1280x720 at ~10 fps through a 146° lens, ~9 px/deg at the
centre), a narrower lens, a calibrated lens model, and a higher frame rate
for the fixation window. A purpose-built low-resolution gaze model
(HAZE-Net, DHECA-SuperGaze) instead of MobileGaze is the other untested
route. The full-chain script now also exports `gaze_gate_reason`,
`eye_width_px` (original pixels) and `raw_iris_yaw_deg` per row for this
kind of diagnosis (`GazeTrackResult.eye_width_px` / `.raw_iris_yaw_deg`).

## Parameters (`GazePipeline.__init__` / `gaze_node`)

| param | default | meaning |
|---|---|---|
| `mp_min_head_px` | 80.0 | below this head-crop size, MediaPipe isn't even attempted (separate from, and larger than, B1's own `min_head_px=35`) |
| `min_eye_px` | 12.0 | eye corner-to-corner width floor - lowered from the design doc's 20.0, see "Empirical validation" |
| `max_yaw_gaze_deg` | 45.0 | head turned more than this (B1's own yaw) - skip gaze entirely, eyes aren't usable |
| `max_eye_head_deg` | 30.0 | iris yaw vs. head yaw disagreement beyond this - discard the iris reading, not partially trust it |
| `ear_min` | 0.2 | eye-aspect-ratio floor (Soukupova & Cech 2016) - below this, treated as a blink/closed eye |
| `dark_lens_max_ratio` | 0.45 | skin under the eye darker than this fraction of the cheek (darker side): eyes hidden behind dark lenses, never `direct_contact`; 0 disables - see "Two levels: robot in view / clear look" |
| `blur_min` | 0.0 (placeholder) | Laplacian-variance floor on the eye region - design doc says "calibrated," not yet measured against real footage; 0.0 effectively disables this gate until it is |
| `fixation_min_ms` | 300.0 | minimum dwell time before a gaze direction counts as a real fixation |
| `fixation_max_dev_deg` | 4.0 | max angle drift still considered the same ongoing fixation |
| `blink_gap_max_ms` | 300.0 | a gap this short (a blink, one bad gating frame) doesn't reset an ongoing fixation |
| `one_euro_min_cutoff` | 1.0 | One Euro filter: smoothing strength while nearly still |
| `one_euro_beta` | 0.3 | One Euro filter: how much real movement speed cuts through the smoothing |
| `theta_contact_deg` | 30.0 | `direct_contact` (clear look): max angle to the robot, on top of readable, centred eyes - see "Two levels: robot in view / clear look" |
| `peripheral_buffer_deg` | 45.0 | `sees_robot`: peripheral vision added to the robot's own cone - see "Two levels: robot in view / clear look" |
| `head_only_extra_deg` | 5.0 | extra `sees_robot` slack for head pose noise when the fused source is head-only, up to `head_only_max_total_deg` (50.0) - see "Two levels: robot in view / clear look" |
| `head_only_max_below_deg` | 30.0 | a head-only frame looking more than this below the robot (phone, table, hands) never counts as `sees_robot`; iris frames aren't limited - see "Empirical validation: R1 footage" |
| `shoulder_width_prior_m` | 0.40 | distance-estimator fallback tier 2: assumed real shoulder width |
| `person_height_prior_m` | 1.70 | distance-estimator fallback tier 3 (last resort): assumed real person height |
| `iris_veto_max_offset` | 0.05 | iris further than this many eye widths from where it'd sit looking at the camera: `eyes_averted`, never `direct_contact`; `sees_robot` unaffected; >= 1.0 disables - see "Two levels: robot in view / clear look" |
| `iris_shift_per_yaw_deg` | 0.0027 | how far (in eye widths) the iris sits off-centre per degree of head yaw while still looking at the camera |
| `camera_hfov_deg` | 70.0 | pinhole fallback, used only while no camera_info / `camera_info_file` is available (keep equal to `head_pose_node`'s) |
| `camera_info_topic` | `""` = the `camera_info` next to `image_topic` (after remapping) | `sensor_msgs/CameraInfo` with the lens' K and distortion; not in the yaml, so `full_pipeline.launch.py camera_info_topic:=` can set it |
| `camera_info_file` | `""` | calibration YAML (`cameracalibrator` format); if set, used instead of the topic |
| `image_is_rectified` | false | `image_topic` is already rectified: use CameraInfo's `P`, no distortion |

Physical rig calibration - same `GazePipeline`/`gaze_node` constructor, but
sourced from the separate `config/robot_rig.yaml` (not `human_gaze.yaml`),
loaded as a second params file by `human_gaze.launch.py` - see "Design
decisions: Phase 2" for why these are split out:

| param | default | meaning |
|---|---|---|
| `camera_height_m` | 1.2 (placeholder) | camera height above ground, for ground-plane distance |
| `camera_pitch_deg` | 0.0 (placeholder) | camera downward tilt from level |
| `robot_radius_m` | 0.3 (placeholder) | half the robot's width - sets the cone size via `atan(robot_radius_m / distance)` |
| `camera_offset_right_m` | 0.0 | robot body center's position right of the camera (negative = left), along the camera's own axes |
| `camera_offset_down_m` | 0.0 | robot body center's position below the camera (negative = above) |
| `camera_offset_forward_m` | 0.0 | robot body center's position in front of the camera (negative = behind - the common case for a camera that sticks out past the robot's own front face) |

## Robot rig: Unitree R1 (2026-11-16)

`config/robot_rig.yaml` now holds values for a Unitree R1 using its eye
camera instead of generic placeholders. Unitree publishes only the overall
size (1230 x 357 x 190 mm) and the camera (binocular depth, 146 x 124 deg
FOV, RGB 1280x1080 @ 30 Hz). Eye height (1.10 m) and the body-center offset
(0.25 m down, 0.08 m back, and 0.03 m left since only the right eye is used) are estimates from those numbers, marked in the
file for measuring on the real robot. The center is on the upper chest with
`robot_radius_m` 0.3, so a gaze anywhere from the face to the waist counts
as looking at the robot.

`camera_hfov_deg` was deliberately left at 70. `bearing_deg` and
`intrinsics_from_hfov` assume a pinhole image, and a 146 deg lens is
fisheye-like. With 146 typed in, a person halfway to the image edge would
get a pinhole bearing of ~58 deg against ~37 deg for an equidistant fisheye,
a ~20 deg error, larger than `theta_contact_deg`. Since AW-11 (see "Camera
model" above) the nodes read the lens from `camera_info` instead, so on the
R1 the camera's CameraInfo must be published (next to the image topic, or
via `camera_info_topic`) and calibrated with the right distortion model;
`camera_hfov_deg` is only the fallback until it arrives. The R1's actual
camera topic and whether it publishes a calibrated camera_info is unknown
until it's checked on the robot. The head is also 2-DOF,
and `camera_pitch_deg` is static, so tests should keep the head level.

## Not done yet

- **The iris-position veto is fitted and validated on one clip** (three
  people, one phone camera, indoor light). Leave-one-person-out supports it
  generalizing across people, but not across cameras, resolutions or
  lighting - re-score it on a second labeled clip before trusting the
  numbers above. Per-frame only (no smoothing over time).
- **`blur_min` is an unset placeholder** (0.0 - the gate never actually
  rejects anything on blur right now), consistent with the design doc's
  own "calibrat" (calibrated) note rather than a fixed recommended value -
  needs real footage with both sharp and genuinely blurry eye crops to set
  meaningfully, the same way `reid_threshold` and others were tuned
  against contrasting real examples, not guessed.
- **`min_eye_px` was recalibrated (20.0 -> 12.0) against this project's own
  ad hoc phone clips, not real target-camera footage** - still worth
  revisiting once real deployment-camera footage exists, since the right
  value is a property of that camera/resolution/distance, not a universal
  constant. Even at the recalibrated value, iris engagement on casual,
  handheld, multi-person footage stays low (11/1184 on the third clip) -
  not because of this threshold specifically (see "Empirical validation":
  `"head turned away from gaze range"` and `"eyes too small"` are now
  roughly tied as the dominant blockers), but because that kind of footage
  genuinely has few held, camera-directed fixations to find. Crop/
  resolution choices upstream (detector `imgsz`, head crop sizing) remain
  unexplored as an alternative lever.
- **Phase 2's calibration is placeholder values, not a real rig's
  measurements** (`camera_height_m`, `camera_pitch_deg`, `robot_radius_m`,
  `camera_offset_*`, all in `config/robot_rig.yaml`) - `sees_robot`/
  `direct_contact` are only physically meaningful once these are set from
  the actual deployment robot/camera, see "Design decisions: Phase 2."
- **Distance estimates aren't outlier-clamped** - confirmed on real footage
  (see "Empirical validation: phase 1 vs. phase 2"), a near-degenerate
  shoulder-width measurement can produce a wildly-wrong distance (379m seen
  in practice). Fails safe today (only ever shrinks the cone, making both
  tests stricter, never more lenient) but is a real data-quality gap if
  `distance_m` is ever consumed for anything beyond the cone test itself.
- **Real `tf` not used - the camera-to-robot offset is a fixed, manually
  entered constant** (`config/robot_rig.yaml`), not read from a live `tf`
  tree to a `robot_base_frame`. Correct for a camera rigidly bolted to the
  robot body; wrong for a camera on an independently-moving gimbal/pan-tilt
  unit, where the true offset would vary with the gimbal's own angle - not
  supported, since there's no real robot/tf tree to test against yet, only
  recorded phone video.
- **Eyes-down-at-a-phone with the face toward the robot is still "looking"**
  on head-only frames, and the iris veto rejects some real looks on the R1
  (see "Empirical validation: R1 footage"). Both need eye information the
  R1 clip doesn't give at 4-5 m on an uncalibrated wide lens.
- **Eye-stage input on far faces is the limit, not the eye-size gate.**
  Upscaling the head crop didn't make MobileGaze steady enough to fixate
  (see "Head-crop upscaling"); unexplored: a higher-resolution/narrower
  camera stream, a low-resolution gaze model, smoothing MobileGaze's yaw
  over a few frames before the fixation check, and an EAR threshold for
  ~10 px eyes (false blinks).
- **The R1 lens is estimated, not calibrated** (2026-12-14,
  `docs/context/trajectory.md` "R1 lens"): on the 70° pinhole fallback
  R1 distances were about twice too long; `config/r1_camera_info.yaml`
  (equidistant fisheye found from straight lines in the footage) fixes
  that, to be replaced by a checkerboard calibration. Pass it with
  `camera_info_file:=`.
- **Shoulder-width distance is now a range from the angle between the
  shoulder rays** (`distance_estimator.angular_size_range_m`), placed along
  the viewing ray like the ground-plane tier. The old z = 1 plane span read
  a person facing the camera cos(theta) too close off-axis (3x at 70° on a
  fisheye), which enlarged their robot cone - toward false "aware".
- **Camera model not yet run against a real calibrated camera.** The
  camera_info / fisheye path (AW-11, "Camera model" above) is tested on
  synthetic lenses and a live CameraInfo publisher only; no deployment
  camera has been calibrated yet, so every run so far used the
  `camera_hfov_deg` pinhole fallback.
- **MobileGaze's ray-relative reading rests on 11 frames.** The same
  crop-only argument applies as for head pose, and on the labeled clip's
  11 iris-sourced frames (10 labeled "looking") the ray-relative angle is
  3-7° from the robot where the old reading was 10-23° off and failed
  `sees_robot` on all of them (see "Empirical validation: 3D angle to the
  robot") - consistent, but few frames from two people.
- **Side-eye past ~50° is lost on head-only frames.** On `whatsapp_1117_06`
  (see "Empirical validation: 3D angle to the robot") someone at the image
  edge glancing at the camera with her head turned ~51-53° from it is no
  longer counted; the same person looking away reads 54-56°. Head pose
  can't separate the two; only the eyes can.
- **Not tested against a live camera topic or the real `gaze_node` running
  alongside the rest of the pipeline live** - same gap every other
  package's "Not done yet" notes; only verified with a synthetic
  publisher in-process (see "Empirical validation") and the standalone
  video test script.
- **Tests cover the geometry only** (`test/test_angle_to_robot.py`:
  the 3D angles through `GazePipeline`'s head-only path with the models
  stubbed, the ray-frame rotation, fusion's source choice;
  `test/test_camera_model_geometry.py`: the distance tiers and angles
  through a fisheye camera model, and the pinhole fallback). The rest of
  phase 2's math was checked with ad hoc hand-verified scripts (see
  "Empirical validation: phase 1 vs. phase 2"). Run with `python3 -m
  pytest` in `src/human_gaze`; `test/conftest.py` puts the sibling
  `human_head_pose` source on the path when the workspace isn't sourced.
