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
| D · Awareness | `human_awareness` | value + confidence per ID, 4 s hold, τ = 20 s fade | built (see AW list for gaps) |
| C · Environment | ? (not created) | SigLIP 2 + label-free CBM, density, groups, free space | not started |
| D · Availability, willingness, score | ? (not created) | trajectory, torso, hands, gestures, fusion, groups, talking on the phone, etc. | not started |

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
    *(doc: not yet impl)*. **Mostly done** *(code)*: the decision
    (`sees_robot` / `direct_contact`) already uses `theta_to_robot_deg`, a
    3D angle from the gaze/head vector to the robot's 3D position. Only
    the older `gaze_robot_deg` field is still 2D yaw − bearing.
11. The angle is correct across the robot's field of view: rectified image
    or fisheye model. — **not done** *(doc + code)*: intrinsics come from
    `camera_hfov_deg` (pinhole, left at 70°) with no `camera_info` / K / D.
    The R1's 146° lens is fisheye-like; without rectification a person
    halfway to the image edge is off by ~20°, more than
    `theta_contact_deg`.
12. A movement reaction correlated with the robot (slow down, sidestep) is
    accepted as retroactive awareness evidence. An explicit gesture toward
    the robot (raised palm, wave) confirmed over ≥ 3 frames counts as
    strong awareness evidence. — **not done** *(doc)*
13. A weak prior raises awareness slowly when the robot is close (< 1.5 m)
    and moving, even without a sighting. — **not done** *(doc)*
14. Each evidence source has its own weight in one configurable file
    (`fusion_weights`), including the prior from 13. — **not done**
    *(doc)*; today `weight_head` / `weight_iris` are node parameters.
15. The awareness message also reports the source of the last strong
    evidence (iris, head, reaction, gesture) and the time since it. —
    **not done** *(doc)*
16. Awareness is validated against labels of "the moment this person
    noticed the robot", not "looking right now". — **not done** *(code)*:
    only "looking right now" labels exist.

## Cooperation requirements — nothing implemented yet

### Geometry and trajectory

1. Read robot odometry and tf; express each person's position in `odom`
   using ground-plane distance (fallbacks: shoulder width, height).
2. Filter position per ID (Kalman, larger error along the camera ray than
   across it) and output velocity and heading over `traj_window_s`.
3. Reject implausible distances (e.g. > 15 m, or a jump > 2 m between
   frames — *proposed*) instead of passing them on.
4. Mark whether the person is on a collision course with the robot's
   planned path. Still decide whether the person is aware of the robot.
5. Use odometry for camera-motion compensation in tracking, so robot
   rotation does not create new IDs.

### Availability (AV)

1. Keep availability value + confidence per ID; starts at 0.5 / 0; changes
   slowly (`tau_availability_s` ≈ 4 s).
2. Detect phone at ear (wrist near head) and phone in hand (hands in front
   of chest + head pitched down) from keypoints and head pitch.
3. Detect carried objects or pushing a cart/stroller (keypoints, optional
   object detector).
4. Detect being in conversation: member of a group (F-formation) with
   mutual facing within `group_facing_deg`.
5. Detect hurry: speed well above the walking norm for the place type for
   more than 2 s.
6. Each active factor lowers availability by its own configurable weight
   and is reported by name. (Open: choose the weight for each factor
   above.)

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
