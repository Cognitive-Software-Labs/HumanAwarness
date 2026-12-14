# Head pose relative to the robot

## Design reference

`~/Downloads/Pipeline awareness robot2.pdf` ("Pipeline de percepție pentru
cooperarea om-robot") is the authoritative design doc for the *whole*
awareness pipeline this project is building toward (Romanian) - gaze/iris
(MediaPipe + L2CS-Net), environment context (SigLIP2 + a label-free CBM),
temporal fusion into a cooperation score, and all the geometry/parameters in
between. Only a slice of it is built so far: `human_perception` +
`human_tracking` (the doc's "A · Detecție + tracking") and this package
(the doc's "B1 · Orientarea capului"). The rest (gaze/iris, environment,
fusion) is not started - don't assume it exists because the doc describes
it. Where this file says something matches or diverges from "the design
doc," that PDF is what's meant.

## What it is

For each tracked person, estimates their head orientation (pitch/yaw/roll)
via 6DRepNet360 and derives a single `gaze_robot_deg` angle: the true 3D
angle, from yaw and pitch together, between where the head points and the
direction from the head to the camera (0 = facing the camera, unsigned).
The angle to the robot's own centre, offset from the camera, is computed
downstream in `human_gaze` (`theta_to_robot_deg`, see `gaze.md`). The
person's bearing from the camera is still published, for information only.
This is the first piece of the actual *awareness* signal the whole project
is for - everything before this (`human_perception`, `human_tracking`)
answers "where are the people," this answers "are they looking at us."

## Why 6DRepNet360, not the original 6DRepNet

The original 6DRepNet is trained/evaluated on a narrower yaw range (roughly
±99°). A person who has turned most of the way around - showing mostly the
back of their head - is exactly the case `human_tracking`'s ReID already
struggles with (see `docs/context/human_tracking.md`'s orientation-fusion
entry) and exactly the case this project most needs head pose *for*
(detecting "not aware, facing away" is as important as detecting "aware,
facing the robot"). 6DRepNet360 is the same authors' full-range (-180°..180°)
retrain of the same architecture on the same representation, specifically to
cover that case - so it was picked over the narrower original for the same
reason orientation-fusion didn't reach for a face-only model: the back-of-
head case has to actually be representable, not just the near-frontal range.

## Inputs / outputs

- **Input**: a raw camera image + a `PersonDetectionArray` (bbox + COCO-17
  keypoints + track_id/state), time-synchronized the same way
  `human_tracking_node` syncs image + detections. Defaults to subscribing to
  `human_tracking`'s tracked output (`human_tracking/tracked_detections`),
  not `human_perception`'s raw per-frame detections - head pose readings are
  meant to accumulate against a persistent identity, not a raw per-frame
  blob, matching `human_tracking`'s own framing of awareness as a property
  of a person over time.
- **Output**: the same `PersonDetectionArray`, same message type again
  (reused for the third time now - see `human_tracking`'s and
  `human_perception`'s own notes on this pattern), with
  `head_pose_valid`/`head_yaw_deg`/`head_pitch_deg`/`head_roll_deg`/
  `bearing_deg`/`gaze_robot_deg` filled in per detection (all zero/false
  when a head crop couldn't be extracted that frame, and always for a
  `LOST_KALMAN`/`LOST_GALLERY` track - see "Design decisions").

## Design decisions

- **Head crop from keypoints, not a face detector.** 6DRepNet360's own demo
  pipeline (per the upstream repo) expects a face detector's crop. Running a
  second detector just to re-find a face inside a region YOLO26-pose already
  localized would be redundant work and a second place for detection to
  fail. Instead, `head_crop.py` derives the head region directly from the
  keypoints `human_perception` already produces: a "neck" point (COCO-17 has
  no neck keypoint, so it's approximated as the midpoint of the two shoulder
  keypoints - the standard stand-in when only body keypoints are available).
- **Crop sized from body scale, not the bbox - and square, not bbox-width.**
  Matches the design doc's "B1 Orientarea capului" / "B Cap + Gating" slides
  exactly: a square crop anchored at the neck, extending upward by
  `head_k_h * scale` (+ `crop_margin` padding on each side), where `scale =
  max(shoulder_width, head_scale_alpha * neck_to_nose_distance)`. An earlier
  version used the full bbox width down to the neck y-coordinate instead -
  replaced because the bbox itself is an unreliable size reference (it
  changes with raised arms, a leg out of frame, or a lean), while the
  neck-to-shoulder geometry stays stable. The `neck_to_nose` term specifically
  is what keeps the scale from collapsing in profile, where shoulder width
  visually shrinks but the neck-to-nose distance doesn't (falls back to
  shoulder width alone when the nose isn't confident). Below `min_head_px`
  pixels, no crop at all (`head_pose_valid=false`) - too small to trust,
  rather than feeding the model a crop it was never evaluated on. One
  simplification vs. the doc: the doc crops "along the hip-to-neck axis" (so
  a leaning body gets a correspondingly tilted crop); this always crops
  along the vertical image axis instead - see "Not done yet".
  Finding the neck needs at least one shoulder keypoint confident (reusing
  the `min_keypoint_conf=0.3` convention `human_tracking`'s own
  keypoint-gated helpers use) - no shoulders confident, no crop. Originally
  required *both* shoulders; loosened to a single-shoulder fallback after
  real-footage labeling (`docs/context/labeling_tool.md`'s "Validating
  against real footage") found this costing real recall - a turned/three-
  quarter body stance routinely foreshortens the far shoulder below
  confidence while the face stays clearly visible and gaze-readable. The
  single shoulder's raw position is pulled halfway toward the nose's x
  (when the nose is confident) rather than used directly, since it's
  offset to one side of the actual head, not the body's center the way a
  two-shoulder midpoint is - see `neck_point`'s own docstring in
  `head_crop.py`.
- **Adapters, named and separated per the design doc's "Adaptoare"
  principle** (`adapters.py`): "a component's output is rarely exactly the
  next one's input... an adapter is a pure function, tested on its own, so
  changing a model only ever touches its adapters." Two arrows get one
  here: `person_detection_to_bbox_keypoints` (a ROS `PersonDetection`
  message's fields -> this package's plain `(bbox_xyxy, keypoints)` tuples -
  used by `head_pose_node`) and `extract_head_crop` (keypoints + the source
  frame -> an actual pixel crop, combining `head_crop_bbox`'s geometry with
  the frame-slicing every caller previously repeated inline). The same
  `extract_head_crop` adapter is what lets `scripts/test_tracking_and_head_
  pose_on_video.py` feed a `human_tracking.Track`'s own `last_keypoints`
  straight in, with no ROS message in between - the Track already exposes
  plain tuples in the same shape the adapter expects, so no separate
  Track-specific adapter was needed, just reuse of this one.
- **Only ACTIVE tracks and untracked detections get a head pose.**
  `human_tracking` publishes `LOST_KALMAN`/`LOST_GALLERY` tracks on every
  frame too (so per-person state downstream survives an occlusion), but
  with their last match's keypoints (`Track.last_keypoints`), not this
  frame's. A crop from them shows wherever the person used to be on the
  current frame: background, or someone else who walked into that spot.
  Those detections are republished unchanged with `head_pose_valid=false`,
  and the model never sees their crop. `state == ""` (untracked, straight
  from `human_perception`) is a fresh detection and still gets a pose. The
  check is `adapters.has_fresh_keypoints`, shared with `gaze_node`; the
  video scripts already skipped non-ACTIVE tracks the same way. Before
  this, the node estimated a pose for LOST tracks too, so
  `human_head_pose/head_poses` (and bags recorded from it) carried
  stale-crop poses marked valid.
- **Head angles are ray-relative, so the angle to the camera needs no
  bearing correction (2026-11-30, requirement AW-10).** A head-pose network
  trained on cropped-and-centered face patches has no way to know where in
  the frame that crop came from: a person at the image edge looking into
  the lens shows a frontal face, and gets yaw ~0, pitch ~0. So
  6DRepNet360's yaw/pitch are the head's orientation *relative to the
  camera-to-head viewing ray*, and that is already the angle to the camera.
  `geometry.angle_to_camera_deg` turns (yaw, pitch) into a 3D unit vector
  (`yaw_pitch_to_vector`, the same convention as MobileGaze's `gaze_to_3d`)
  and takes its angle to "straight back along the ray":
  `gaze_robot_deg = arccos(cos(yaw) * cos(pitch))`, 0..180, unsigned. Pitch
  now counts as much as yaw (a head tilted 35° down with yaw 0 reads 35°,
  where the old formula read 0).
  The design doc's `arccos(face · -ray)` with `face = R · [0,0,1]` in the
  optical frame is the same angle: the fixed convention rotation is
  `diag(-1, 1, -1)` (model frontal face is +z, positive yaw is image-left;
  pinned by `test/test_geometry.py` against `_face_direction_pitch_yaw`),
  and the rotation from the ray frame into the optical frame
  (`human_gaze.camera_model.ray_frame_to_camera_frame`) cancels out when
  the target is the camera. It matters only when the target is somewhere
  else, which is the robot-centre test in `human_gaze`.
  Before this, `gaze_robot_deg` was `head_yaw_deg - bearing_deg`: a signed
  2D angle, -180..180, that ignored pitch and treated yaw as if it were
  measured from the optical axis. Off-centre people looking into the lens
  were then read as turned away by their own bearing, and phase 2 had the
  same error in 3D (its gaze vector was taken as an optical-frame vector).
  See "Ray-relative, not axis-relative" under "Empirical validation" for
  the evidence.
- **Intrinsics come from `CameraInfo`, `camera_hfov_deg` is the fallback
  (AW-11, 2026-12-10).** Here they only set the published `bearing_deg`
  (azimuth of the bbox centre's viewing ray), which nothing decides on
  anymore; `human_gaze` uses the same model where it does matter. The lens
  model (`camera_model.py`: K plus plumb_bob / rational_polynomial /
  equidistant distortion) and the choice between `camera_info_file`, the
  `camera_info` topic next to the image topic, and the `camera_hfov_deg`
  pinhole (default 70°, a common webcam ballpark) live in this package
  (`camera_info_source.py`) so `head_pose_node` and `gaze_node` share
  one implementation - see `gaze.md`, "Camera model: camera_info,
  fisheye (AW-11)". With no distortion `bearing_deg` is unchanged.
- **Vendored model, not a pip dependency** (`sixdrepnet360.py`, adapted from
  `github.com/thohemp/6DRepNet360`, MIT-licensed): the official repo only
  ships training/eval scripts, no demo/inference entry point ("Usage: Coming
  soon!" as of this writing) and no pip package for the 360 variant - so the
  architecture (ResNet-50-Bottleneck backbone + 6D rotation head) and the
  rotation-matrix-to-Euler conversion are reproduced directly from
  `sixdrepnet360/test.py`/`utils.py`, trimmed to inference only (no
  training/dataset/plotting code), matching the same vendoring rationale
  `human_tracking/osnet.py` already documents for OSNet.
- **Weights: the "Full-Rotation" checkpoint** (fine-tuned on 300W-LP +
  Panoptic), the widest-range one the repo publishes - matches the whole
  reason 360 was picked over the original model. A plain HTTPS download
  (`cloud.ovgu.de`), cached at `~/.cache/human_head_pose/` on first use - no
  `gdown`/Google Drive step needed here, unlike OSNet's weights.
- **New package (`human_head_pose`), new branch, reusing `PersonDetection`
  again** rather than folding this into `human_tracking`: head pose is a
  genuinely separate concern (different model, different crop, no lifecycle/
  gallery state of its own) that only *consumes* a track's existence, so it
  gets its own package the same way `human_tracking` got its own package
  rather than living inside `human_perception`.

## Empirical validation so far

No controlled test photo (known head-turn direction, known camera position)
existed yet, so validation used real frames from the `human_tracking`
whatsapp2 test clip instead:

- **A clearly frontal frame** (both shoulders confident, person looking
  straight at the camera): `yaw=1.2°, pitch=9.3°, roll=-2.6°` - correctly
  near zero, matching the dataset convention that yaw≈0 means facing the
  camera.
- **A frame mid-turn** (person turning their head up and to one side):
  `yaw=40.9°, pitch=25.2°` - a real partial turn, correctly sized as
  "partial," not pinned to 0 or ±90.
- **A frame in full profile** (confirmed by eye - the crop visually shows a
  clean side-on view, nose pointing left, opposite ear hidden):
  `yaw=75.8°, pitch=106.2°, roll=87.3°` - yaw correctly reads as "close to a
  full 90° turn," with pitch/roll both blowing up alongside it.
- **That blow-up was wrongly written off as "expected degeneracy, not a
  bug" here - it was actually a real bug, confirmed on a second, harder
  clip.** A multi-person clip of 5 people walking *away* from the camera
  (backs fully turned, unambiguous ground truth) initially showed most of
  them labeled "LOOKING AT ROBOT." Checked the raw model output directly:
  three of the five had decomposed `yaw` near 0° (reading as "facing the
  camera") while `pitch`/`roll` had swung to near ±180° instead - the
  rotation hadn't vanished, it had aliased onto the other two angles. This
  is a real, known degeneracy of recovering 3 sequential Euler angles from
  a rotation matrix (several different (pitch, yaw, roll) triples can
  describe the identical matrix), and it gets *worse*, not better, the
  further a head turns from frontal - exactly backwards from "only matters
  at the extremes, trust the common case." The near-90° profile case above
  was the same bug in a milder form, misdiagnosed as instability instead of
  wrongness.
- **Fixed in `head_pose_estimator.py`**: pitch and yaw are no longer read
  from `sixdrepnet360`'s 3-angle Euler decomposition at all. Instead,
  `_face_direction_pitch_yaw` converts the face-normal vector
  (`R @ [0,0,1]`) straight to azimuth/elevation - recovering only the 2
  degrees of freedom that actually determine which way the face points
  (dropping roll/twist, which doesn't change that), so there's no third
  angle left for the rotation to alias onto. Roll is still read from the
  Euler decomposition (unaffected - it's yaw/pitch that aliased into each
  other and into roll, not roll in isolation) and isn't used by
  `gaze_robot_deg` anyway (roll about the face's own axis doesn't change
  where it points), only shown for display.
  Re-verified on the same 5-person back-facing clip: all five now read
  large-magnitude yaw (90°-179°, all correctly "not facing the camera"),
  and the aggregate "LOOKING AT ROBOT" rate on that clip dropped from 67%
  to 0.6%. Re-checked the frontal/profile ground-truth frames above
  (yaw≈1° frontal, yaw≈76° profile) to confirm the fix doesn't regress
  them - both still read correctly (now `gaze=-13°`/`107°` with the
  bearing correction applied, same conclusion either way). The "looking"
  counts on all three previously-tested clips (whatsapp2/3, the 4-person
  meeting) also dropped once this shipped - read as correcting more
  previously-mis-aliased borderline/profile frames, not a regression,
  since every specific ground-truth frame checked by eye still matches.
- **Sign convention confirmed, not assumed**: in the full-profile frame, the
  person's nose visibly points toward image-left (confirmed by looking at
  the actual crop) and 6DRepNet360 reports `yaw=+75.8°` (positive) - so
  positive yaw here means the face has turned toward image-left. This
  matches the common Hopenet/300W-LP-family convention, now confirmed
  against this project's own crop pipeline rather than assumed from the
  paper.
- **Ray-relative, not axis-relative (2026-11-30).** The bearing-correction
  sign was never confirmed, because the correction itself was wrong: yaw
  and pitch are relative to the viewing ray. Evidence, all from the
  labeled `whatsapp_1017` clip (576x1024 portrait, 70° HFOV assumed,
  bearings -32..+29°, faces 10-40° above the optical axis):
  - Theory: the network's input is a resized crop with no position in it,
    so it can only report what the crop shows, and an off-centre face
    looking into the lens shows a frontal face.
  - The iris-position veto (`gaze.md`): where the iris sits between the eye
    corners while looking at the camera depends on the eye-in-head angle,
    i.e. the head's angle to the viewing ray. The fit worked against raw
    yaw and not at all against `yaw - bearing` (slope ~0).
  - Separating labeled "looking" from "not looking" (AUC, head pose only,
    head pixel from the bbox): raw `|yaw|` 0.850 vs `|yaw - bearing|`
    0.794; in 3D, angle to the camera read ray-relative 0.829 vs the old
    phase-2 optical-frame reading 0.798. Truly-looking frames read a median
    16.7° from the camera ray-relative, 31.2° the old way.
  - Head pitch on "looking" frames has a median of +5° while the ray to the
    face points ~24° up. Read optical-frame, these people would all have
    been looking ~20-30° over the camera.
  Yaw alone is not decisive (the slope of yaw against bearing on looking
  frames is 0.63, between the two readings): people in conversation keep
  their heads partly turned toward each other and look at the camera with
  their eyes, which confounds it. Full chain on the same clip, before ->
  after: precision 0.829 -> 0.855, recall 0.861 -> 0.905 (see `gaze.md`).
- **Full-video run, with the on-screen "looking at the robot" label**
  (`scripts/test_head_pose_on_video.py`, `--aware-threshold-deg` default 45°):
  run on both real whatsapp test clips (the same ones `human_tracking` used -
  see `docs/context/human_tracking.md`). whatsapp2: 442 frames, 295 with a
  valid head crop, 193 labeled "LOOKING AT ROBOT". whatsapp3: 637 frames, 511
  valid, 403 looking. Spot-checked two frames by eye: a clearly frontal frame
  correctly labeled "LOOKING AT ROBOT" (gaze -6°), and the same full-profile
  frame from the single-photo check above correctly labeled "NOT LOOKING"
  (gaze 88°) once run through the full per-frame pipeline instead of a single
  extracted photo. The `--aware-threshold-deg` cutoff itself is a provisional
  demo value for this script, not a validated awareness threshold - see "Not
  done yet".
- **Combined with `human_tracking`** (`scripts/test_tracking_and_head_pose_
  on_video.py`, see "Design decisions" for the adapter this demonstrates):
  re-ran both clips through detection -> `Tracker` -> head pose in one pass,
  instead of each part running its own independent detection. Results
  essentially unchanged from the head-pose-only run (whatsapp2: 293 valid/
  199 looking vs. 295/193 before; whatsapp3: 509/402 vs. 511/403) - the
  small difference is the new neck-anchored square crop (see "Design
  decisions") being slightly more/less willing to extract a crop on a given
  frame than the old bbox-width one, not a tracking-integration effect.
  Spot-checked the same two frames again with both the track id and the
  gaze label drawn together: frontal frame, `id 1` / "LOOKING AT ROBOT" /
  gaze -12°; full-profile frame, `id 1` (same identity, confirming ReID held
  through the turn) / "NOT LOOKING" / gaze 91°. Also visibly confirmed the
  new crop geometry is doing its job - the orange crop box stays tightly on
  the head in the profile frame instead of including a lot of shoulder/
  background the way the old bbox-width crop did.
- **LOST tracks skipped, checked over ROS**: `HeadPoseNode` and `GazeNode`
  instantiated in one process, fed by a synthetic publisher (one 640x480
  image + a `PersonDetectionArray`, 5 frames). The array holds an ACTIVE,
  a `LOST_KALMAN`, a `LOST_GALLERY` and an untracked detection, all with
  the same bbox and keypoints, so only `state` differs. On
  `human_head_pose/head_poses`, ACTIVE and untracked: `head_pose_valid=
  true`. Both LOST tracks: `head_pose_valid=false`, head-pose fields zero,
  id/state/bbox/keypoints unchanged. The same input through the node as
  it was before got the ACTIVE track's pose, marked valid, on both LOST
  tracks. See `gaze.md` for the `human_gaze/gazes` side of the same run.

## Parameters (`head_pose_node`)

| param | default | meaning |
|---|---|---|
| `image_topic` | `/camera/image_raw` | raw camera feed |
| `detections_topic` | `human_tracking/tracked_detections` | synced detections source |
| `head_poses_topic` | `human_head_pose/head_poses` | output topic |
| `sync_slop_s` | 0.05 | image/detections sync tolerance |
| `weights_path` | `""` (use cached/downloaded default) | 6DRepNet360 weights override |
| `device` | `cpu` | `cuda:0` etc. for the pose estimator |
| `min_keypoint_conf` | 0.3 | shoulder confidence required to trust the neck estimate |
| `camera_hfov_deg` | 70.0 | pinhole fallback for the informational `bearing_deg`, used only while no camera_info is available |
| `camera_info_topic` | `""` = the `camera_info` next to `image_topic` (after remapping) | lens K + distortion; not in the yaml, so `full_pipeline.launch.py camera_info_topic:=` can set it |
| `camera_info_file` | `""` | calibration YAML (`cameracalibrator` format); if set, used instead of the topic |
| `image_is_rectified` | false | `image_topic` is already rectified: use CameraInfo's `P`, no distortion |
| `head_k_h` | 0.8 | head crop height, as a multiple of `scale` |
| `head_scale_alpha` | 1.7 | weight on the neck-to-nose term in `scale = max(shoulder_width, alpha * neck_to_nose)` |
| `crop_margin` | 0.2 | fractional padding added to the crop on each side |
| `min_head_px` | 35.0 | below this crop size (pixels), skip the pose estimate entirely |

## Not done yet

- **No deployment camera calibrated yet** - the camera_info path (AW-11)
  is tested on synthetic lenses only; every run so far used the
  `camera_hfov_deg` guess. Here that only affects the informational
  `bearing_deg`; `gaze_robot_deg` (angle to the camera) does not depend on
  it. In `human_gaze` it sets the ray used to aim at the robot's centre, so
  the robot's camera needs a calibrated `camera_info` (see `gaze.md`).
  The networks also still see distorted face crops on a fisheye image.
- **Ray-frame roll is a convention, not measured.** Turning a ray-relative
  direction into the optical frame keeps the ray frame's x axis level
  (`camera_model.ray_frame_to_camera_frame`). The real "crop frame" is not
  exactly orthonormal off-axis; the choices differ at second order in the
  off-axis angles, and not at all for the angle to the camera itself.
- **Pitch sign checked on one frame only** (head turned up -> +25°), plus
  the labeled clip's looking frames reading slightly positive while faces
  sit above the camera. Yaw's sign was confirmed on a profile crop.
- **The cone-based "vede robotul" decision lives in `human_gaze`**, not
  here. `scripts/test_tracking_and_head_pose_on_video.py` runs the same
  phase-2 test straight off head pose; its `--aware-threshold-deg` (default
  45°, now on the 3D angle to the camera) is only the fallback for frames
  with no distance estimate.
- **Crop isn't oriented to a leaning body** (see "Design decisions") -
  always a vertical-axis crop, not one tilted along the hip-to-neck axis.
- **Not tested against a live camera topic or alongside `human_tracking_node`
  actually running live** - same gap `human_tracking`'s own "Not done yet"
  notes for itself, inherited here since this node depends on that one's
  output.
- **Tests cover only the geometry** (`test/test_geometry.py`: the
  angle to the camera and the estimator's yaw/pitch convention;
  `test/test_camera_model.py`: pixel -> ray for fisheye, plumb_bob and the
  pinhole fallback), not the crop or the model.
- **No notion of what "aware" means here** - this node produces the angle.
  Awareness over time is `human_awareness`, built on `human_gaze`'s
  `sees_robot` (see `docs/context/awareness.md`).
- **Gaze/iris (L2CS-Net + MediaPipe) and environment context (SigLIP2 +
  CBM)** from the design doc are entirely separate, not-yet-started logical
  parts - not a gap in this package specifically, just scope not reached yet.
