# Requirements (thesis / "Licenta requirments")

Transcription of `Licenta requirments.pdf` (the requirements list for the
thesis), with a status note per item. Statuses marked *(doc)* come from the
PDF itself; statuses marked *(code)* were checked against the repo on
2026-11-30 and may disagree with the PDF where the code has moved on.

## Goal

Four per-person dimensions feed one final score:

- **AW** awareness, **AV** availability, **WI** willingness, **EN**
  environment → final **CO** cooperation score.

## Stages

| Stage | Package | Models / method | Status |
|---|---|---|---|
| A · Detection | `human_perception` | YOLO26-pose (bbox + 17 keypoints) | built |
| A · Tracking + ReID | `human_tracking` | Kalman + OSNet, body-orientation fusion, reconciliation, co-occurrence veto | built |
| B1 · Head pose | `human_head_pose` | 6DRepNet360 on neck-up crop | built |
| B2 · Gaze | `human_gaze` | MediaPipe gating + MobileGaze, fixation filter, iris-position veto, cone + peripheral buffer | built |
| Geometry + trajectory | `human_trajectory` (+ CMC in `human_tracking`) | tf camera pose, ground-plane / size distance tiers, per-ID Kalman (along-ray noise), window velocity, jump rejection, collision course vs. the planned path, tf camera-rotation compensation in tracking | G1-G5 built (code, synthetic tests); not run on the R1 |
| D · Awareness | `human_awareness` | value + confidence per ID, 4 s hold, τ = 20 s fade, gesture/reaction/proximity evidence, fusion weights file | built (AW-16 validation pending labels) |
| C · Environment | ? (not created) | SigLIP 2 + label-free CBM, density, groups, free space | not started |
| D · Availability | `human_availability` | value + confidence per ID, τ = 4 s, phone at ear / phone in hand from keypoints + head pitch, carrying / pushing a cart from keypoints + speed (+ optional objects), conversation from mutual facing, hurry from speed, weighted named factors | AV-1..5 built (AV-3, AV-5 true positives synthetic only) |
| D · Willingness, score | ? (not created) | trajectory, torso, gestures, fusion, groups | not started |

## Definitions

| Term | Question | Scale |
|---|---|---|
| Awareness | Does the person know the robot is there? | 0 = has not noticed, 0.5 = unknown, 1 = knows |
| Availability | Can the person react right now? | 0 = fully occupied, 1 = free |
| Willingness | Is the person adapting to the robot? | 0 = keeps colliding course, 0.5 = no evidence, 1 = yields |
| Cooperation score | Will this person cooperate with the robot? | % + confidence + reason |
| Confidence | How much observation backs a value? | 0 = none, 1 = strong |
| Reason | Why is the score low? | `not_aware` · `not_available` · `not_yielding` · `group` · `unknown` |

## Awareness requirements (AW)

Implementation: `human_awareness` (`docs/context/awareness.md`), angle
geometry in `human_gaze` (`docs/context/gaze.md`).

1. Keep one awareness value (0–1) and confidence (0–1) per `track_id`; a
   new ID starts at 0.5 / 0. — **done** *(code)*
2. A visual sighting (`sees_robot`) raises awareness within ≤ 1 s of
   continuous head-only evidence and ≤ 0.5 s of iris evidence. — **done**
   *(code: `rise_time_s` 0.5 s at weight 1, head weight 0.5)*
3. Awareness does not fall for `forget_delay_s` (4 s) after the last
   sighting, then fades with `tau_awareness_s` (20 s). — **done** *(code)*
4. A frame without a usable cue (LOST track, no head pose, no distance)
   moves the value toward 0.5, never toward 0. — **done** *(code)*
5. A single false-positive frame changes awareness by < 0.03. — **done**
   *(code: +0.016 at 30 fps from 0.5)*
6. State survives LOST and ReID re-identification of the same ID; it is
   dropped only when the tracker forgets the ID. — **done** *(code)*
7. When tracking merges a young ID into an older identity, the young ID's
   evidence is transferred, not lost (tracker publishes merges). —
   **done** *(code, 2026-11-30)*: `human_tracking` publishes
   `merged_track_ids`; `AwarenessAggregator.merge` replays the young ID's
   observations onto the surviving identity (see `awareness.md`).
8. Results depend only on header stamps, not on when the node receives the
   message. — **done** *(code: `adapters.classify_stamp`)*
9. Peripheral sight counts: `sees_robot` uses the robot cone +
   `peripheral_buffer_deg`; direct contact (`theta_contact_deg`) is
   reported separately. — **done** *(code)*
10. Head-to-robot angle is a true 3D angle, not just 2D yaw − bearing. —
    *(doc: not yet impl)*. **Done** *(code, 2026-11-30)*: head pose and
    MobileGaze yaw/pitch are read as relative to the camera-to-head ray
    (evidence in `head_pose.md`). `gaze_robot_deg` is now the unsigned 3D
    angle (yaw + pitch) to the camera, used by the flat fallback when there
    is no distance; `theta_to_robot_deg` rotates the same direction into
    the optical frame and measures it against the robot's centre from
    `robot_rig.yaml`'s offsets. Labeled clip: precision 0.829 → 0.855,
    recall 0.861 → 0.905 (`gaze.md`, "Empirical validation: 3D angle to
    the robot").
11. The angle is correct across the robot's field of view: rectified image
    or fisheye model. — **done** *(code, 2026-12-10)*: `head_pose_node` and
    `gaze_node` build the lens model from `sensor_msgs/CameraInfo`
    (`plumb_bob`, `rational_polynomial`, `equidistant`/fisheye), a
    calibration YAML (`camera_info_file`) or, as fallback, the old
    `camera_hfov_deg` pinhole; every pixel-to-ray step (bearing, gaze ray,
    all three distance tiers) goes through it. The ground-plane tier now
    also uses the ankle ray's sideways component. Needs a calibrated
    CameraInfo for the real camera; until then the 70° pinhole is used.
    See `head_pose.md` / `gaze.md` ("Camera model").
12. A movement reaction correlated with the robot (slow down, sidestep) is
    accepted as retroactive awareness evidence. An explicit gesture toward
    the robot (raised palm, wave) confirmed over ≥ 3 frames counts as
    strong awareness evidence. — **done** *(code, 2026-12-10, not yet
    tested on real footage)*: `reaction.py` (weak, backdated, only while
    the robot moves toward the person, ankle-based distances only) and
    `gestures.py` (raised hand, 3 consecutive frames, facing the robot
    within 45°). See `awareness.md`.
13. A weak prior raises awareness slowly when the robot is close (< 1.5 m)
    and moving, even without a sighting. — **done** *(code, 2026-12-10)*:
    robot motion from an optional `nav_msgs/Odometry` topic; slow pull
    toward `prior_max_value`, never raises confidence; off without fresh
    odometry or distance.
14. Each evidence source has its own weight in one configurable file
    (`fusion_weights`), including the prior from 13. — **done** *(code,
    2026-12-10)*: `human_awareness/config/fusion_weights.yaml`
    (`fusion_weights_file` parameter); replaces `weight_head` /
    `weight_iris` node parameters.
15. The awareness message also reports the source of the last strong
    evidence (iris, head, reaction, gesture) and the time since it. —
    **done** *(code, 2026-12-10)*: `PersonDetection.awareness_evidence_source`
    and `awareness_evidence_age_s` (-1 if none).
16. Awareness is validated against labels of "the moment this person
    noticed the robot", not "looking right now". — **tooling done**
    *(code, 2026-12-10)*: notice-moment labels in `label_review_tool.py`
    (`o` / `O` / `U`) and awareness scoring (latency, missed, false-aware)
    in `score_predictions.py` (see `labeling_tool.md`). No clips labeled
    yet, so not validated.

## Cooperation requirements

### Geometry and trajectory

Implementation: `human_trajectory` (`docs/context/trajectory.md`).

1. Read robot odometry and tf; express each person's position in `odom`
   using ground-plane distance (fallbacks: shoulder width, height). —
   **done** *(code, 2026-12-14)*: camera pose from tf at each frame's stamp
   (camera -> `ground_frame` -> `world_frame`, default `odom`; odometry
   read through tf); static rig when `world_frame:=none`. Not yet run on
   the R1's tf tree.
2. Filter position per ID (Kalman, larger error along the camera ray than
   across it) and output velocity and heading over `traj_window_s`. —
   **done** *(code, 2026-12-14)*: constant-velocity Kalman, covariance
   rotated to the camera ray; velocity = least-squares slope over
   `traj_window_s`, heading only above 0.15 m/s. Revised after the R1
   footage: slope of the raw measurements within one distance tier, with
   its standard error; heading/"moving" needs 3 standard errors; >= 1 s
   window; > 3 m/s = unknown.
3. Reject implausible distances (e.g. > 15 m, or a jump > 2 m between
   frames — *proposed*) instead of passing them on. — **done** *(code,
   2026-12-14)*: > 15 m from the camera or > 2 m from the filter's
   prediction is rejected; 3 consistent rejections restart the filter.
   The 2 m jump must also be statistically implausible (Mahalanobis), so
   far people's noisy ranges aren't thrown out. 2026-12-20: torso
   distance tier, angle-based shoulder width, seated-posture gate,
   steadied collision flag, `in_robot_path` from position alone
   (`trajectory.md`, "Refinements after the R1 lens/tilt fix").
4. Mark whether the person is on a collision course with the robot's
   planned path. Still decide whether the person is aware of the robot. —
   **done** *(code, 2026-12-14)*: person motion vs. the robot's plan
   (`nav_msgs/Path`, default `/plan`) over 5 s, else the robot's own motion
   from tf; `on_collision_course`, `in_robot_path`, min separation and when;
   unknown without a position and velocity. Awareness still runs on every
   person. Synthetic plan only, no real planner yet.
5. Use odometry for camera-motion compensation in tracking, so robot
   rotation does not create new IDs. — **done** *(code, 2026-12-14)*: the
   camera's rotation between frames from tf (odometry and head joints)
   moves every track's box through the camera model before matching; a
   60°/s turn keeps one ID (lost without it). Not run on the R1's tf tree.

### Availability (AV)

1. Keep availability value + confidence per ID; starts at 0.5 / 0; changes
   slowly (`tau_availability_s` ≈ 4 s). — **done** *(code, 2026-12-20)*:
   `human_availability`; moves toward `1 - sum(weights)` over 4 s, toward
   0.8 with no factor (not 1.0: every cue is "can't tell" on many frames), back to 0.5
   when the person can't be judged. See `availability.md`.
2. Detect phone at ear (wrist near head) and phone in hand (hands in front
   of chest + head pitched down) from keypoints and head pitch. — **done**
   *(code, 2026-12-20)*: wrist above the shoulders near an ear for 1.5 s;
   wrist in front of the torso on a bent arm with head pitch ≤ −20° for
   1 s. Keypoints only, no phone detector.
3. Detect carried objects or pushing a cart/stroller (keypoints, optional
   object detector). — **done** *(code, 2026-12-20; true positives
   synthetic only)*: `carry.py`. `carrying` = both wrists in front between
   chest and waist on bent arms, apart and steady (a rigid object), facing
   the camera or side-on, standing legs, walking ≥ 0.3 m/s, 1.5 s; or a
   COCO suitcase at the hands from the optional object detector (backpack
   and handbag ignored). `pushing_cart` = side-on, both arms near-straight
   forward to hip height, walking, 1.5 s (no cart class in COCO). Turned
   away, seated, still or legs unseen = unknown. On all six R1 recordings:
   0 held factors (the first version had 18 false ones on three of them);
   nobody there carries a load or pushes a cart.
4. Detect being in conversation: member of a group (F-formation) with
   mutual facing within `group_facing_deg`. — **done** *(code,
   2026-12-28)*: `conversation.py`. Two people within 2 m, each facing the
   other within 60° (head direction), held 2 s. Walking side by side is
   not counted. On the R1 footage, 12 runs checked by eye: 6 right,
   2 wrong (people sitting in rows, a passer-by), 4 unclear.
5. Detect hurry: speed well above the walking norm for the place type for
   more than 2 s. — **done** *(code, 2026-12-28; true positives synthetic
   only)*: `hurry.py`. Speed minus 2 standard errors ≥ 1.4 × 1.3 m/s,
   held 2 s. One walking norm until the environment stage gives a place
   type (a lookup hook is ready). Nobody hurries on the R1 footage: 0 held.
6. Each active factor lowers availability by its own configurable weight
   and is reported by name. (Open: choose the weight for each factor
   above.) — *partly*: mechanism built (`availability_factors`); weights
   chosen for every factor: phone in hand 0.7, at ear 0.5, in a hurry 0.5,
   in a conversation 0.4, pushing a cart 0.4, carrying 0.3. These are
   reasoned starting values, not fitted to data.

### Willingness (WI)

1. Willingness is evaluated only when awareness ≥ 0.6 with confidence ≥
   *(threshold not decided yet)*; otherwise it stays unknown (0.5 / 0).
2. Each person is classified every moment as moving (speed >
   `stop_speed_mps`, 0.15 m/s) or standing, and as on or off the robot's
   path.
3. A person off the robot's path is neutral: no evidence either way, since
   there is nothing to make room for. Still compute their awareness — they
   may cross the robot's path later.
4. Moving and on the path, **positive**: slows below `slowdown_ratio` or
   stops so the robot can cross first; changes heading so the miss distance
   grows by ≥ `deviation_min_m`; waits at the side until the robot has
   passed.
5. Standing and on the path, **positive**: steps back or to the side, turns
   the torso to profile to open the way.
6. **Negative**: after becoming aware, keeps speed and heading on a
   collision course, steps into the robot's path, or walks toward the robot
   and stops in front of it. A standing person who stays put counts as
   negative only if there is enough free space to move; otherwise neutral.
7. A behaviour change counts as a reaction only inside a window of
   *(x, not decided yet)* seconds after awareness rose; earlier or later
   changes are treated as unrelated.

### Environment (EN)

1. Separate async node at ~1 Hz, throttled by stamp.
2. Compute density and groups from existing tracks, without a new model.
3. SigLIP 2 + sparse CBM head outputs place type and the active named
   concepts that explain it.
4. Publish the last valid context with its stamp; aggregation ignores it
   when older than `env_max_age_s`.
5. Context changes interpretation only through rules in
   `context_modulation_file` (a separate YAML of explicit rules); it never
   produces a score itself. The environment says nothing about a person —
   it changes how a person's behaviour is read.

### Cooperation score (CO)

1. Combine the three dimensions with a weighted geometric mean; a
   dimension under `min_confidence` is left out, not counted as 0.
2. If awareness is low or unconfident, the result is "unknown / not
   aware", never "not cooperating".
3. Report the reason = weakest confident dimension (or `group`).
4. Overall confidence falls with distance, missing cues, occlusion and
   crowd density.
5. Hysteresis on the cooperating label: on at `score_on` (0.6), off at
   `score_off` (0.45).
6. Publish at `output_rate_hz` (10 Hz), merging the 15 Hz and 1 Hz streams
   with a last-value cache.
7. A group is scored as one entity in addition to its members.
