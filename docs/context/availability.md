# Availability over time (`human_availability`)

Second dimension of stage D: per `track_id`, "can this person react to
the robot right now?" (0 = fully occupied, 1 = free), with a confidence.
All five factor requirements are built: AV-1 (value + confidence, slow
change), AV-2 (phone at the ear, phone in hand), AV-3 (carrying, pushing a
cart), AV-4 (in a conversation) and AV-5 (in a hurry). AV-6 (each factor
lowers availability by its own weight and is reported by name) covers all
six factors.

## Where it sits

```
... -> trajectory_node -> awareness_node -> availability_node -> visualization / recorder
       human_trajectory/people  human_awareness/awareness  human_availability/people
```

`availability_node` subscribes to `human_awareness/awareness` and
republishes the same `PersonDetectionArray` on `human_availability/people`,
one message per input message, same header, with three fields filled in
for every tracked person:

| field | meaning |
|---|---|
| `availability_value` | 0..1; 0.5 = don't know |
| `availability_confidence` | 0..1; how much recent observation backs the value |
| `availability_factors` | active factors by name: `phone_at_ear`, `phone_in_hand`, `carrying`, `pushing_cart` |

`human_availability/people` is now the pipeline's final output: the
visualization and run recorder read it by default, and the recorder's
rosbag records it too. Without this stage, point them back at
`human_awareness/awareness` (`detections_topic`).

## AV-1: value over time (`availability.py`)

- A new `track_id` starts at 0.5 / 0.
- On every frame where the person can be judged (an ACTIVE track with both
  shoulders seen), the value moves toward a target with time constant
  `tau_availability_s` (4 s, the design doc's value), and the confidence
  builds over `confidence_time_s` (2 s).
- Target = `1 - sum(weights of the active factors)`, clipped to 0..1.
- **With no active factor the target is `free_value` (0.8), not 1.0.** Only
  the phone and carry factors exist yet. "No factor seen" is not "free": a
  conversation or a hurry would not show, and the carry cues miss a bag
  on one arm. Raise it once AV-4/5 exist.
- When the person can't be judged (LOST track, shoulders hidden), the value
  drifts back to 0.5 and the confidence fades, both over `unknown_tau_s`
  (20 s). This is never evidence of "free", in the same spirit as
  awareness's "prefer unknown".
- Tracker merges (`merged_track_ids`): the merged-away ID's state replaces
  the survivor's when it has more confidence (the survivor is usually the
  ID just re-identified after a gap). The phone timers move the same way.
- Time comes from header stamps (unstamped input → arrival time). A message
  out of order is dropped; a jump back over 1 s (a looping bag) resets
  everything. Same rules as `awareness_node`.

## AV-2: phone cues (`phone.py`)

Each cue is decided per frame (True / False / None = can't tell), then must
hold over time per person. Sizes are in **body units**: the shoulder
width, or 0.77 × the shoulder-to-hip length when that is larger. A person
turned side-on has narrow shoulders in the image but the same torso length;
0.40 / 0.52 m are the adult priors the trajectory stage uses.

**Phone at the ear:** exactly one hand held by its own ear the way a
phone is, for `at_ear_min_s` (1.5 s). Per frame, all of these:

- **Wrist position** (`_wrist_at_head`), measured against the wrist's own
  ear (left wrist, left ear):
  - within `ear_max_dist` (0.6 body units) of that ear. With no ear seen,
    within 1.5 × that of the nose, which then stands in for the ears;
  - at least `wrist_above_shoulder` (0.05) above the shoulder line, and at
    least `wrist_below_ear` (0.05) below the ear. The hand holds the
    phone's lower end, so the wrist sits at cheek/jaw height. A hand on
    top of or behind the head is higher; a hand on the chin or neck sits
    on the shoulder line;
  - at least `wrist_from_shoulder` (0.22) from its own shoulder. Seen from
    behind, the wrists of hands hidden in front (typing) are guessed on
    the shoulders;
  - sideways from the face centre at least `face_min_frac` (0.3) of the
    way to the ear, and at most `beyond_ear_max` (0.15 body units) out
    beyond it. The face centre is the nose (the middle of the ears for a
    head seen from behind). The head's half-width is half the ear-to-ear
    distance, or the visible ear's offset from the nose side-on, at least
    `min_head_half_width` (0.1); with no ear, `head_half_width` (0.2). One
    ear and no nose (head turned away): measured from that ear with
    `head_half_width`, no inner limit. Too close to the centre = a hand on
    the chin, the mouth, the eyes or glasses (chin rests read 0.0-0.25 of
    the way, the two real calls 0.44-0.74). Too far out = a fist raised
    beside the head.
- **Side-on head, far arm:** with the wrist's own ear unseen but the other
  one seen, the wrist belongs to the far arm. A far hand at the face can't
  be told from one at the hidden ear, so the frame is None, not True. Only
  a confident far wrist (`far_wrist_min_conf`, 0.6) counts; a less
  confident one is usually a copy of the near wrist, and is ignored.
- **Arm shape** (`_arm_holds_up`; elbow not seen → None):
  - elbow at most `elbow_max_above_shoulder` (0.25) above the shoulder
    line. A stretch or a hand behind the head raises it;
  - for a side-on head (one ear and the nose seen), the elbow at most
    `elbow_max_behind` (0.15) behind the shoulders. A hand at the back of
    the head or neck puts it there;
  - forearm pointing up within `forearm_max_tilt_deg` (50°) of vertical. An
    arm over someone's shoulders is level.
- **One hand only:** both wrists at the head is not a call (hands over
  the face, both hands on the head, fixing hair).

None (can't tell) = no wrist seen, no part of the head seen, a far-side
hand at the face, or the one hand at the ear on an arm whose elbow isn't
seen. Scratching the head or fixing hair is brief, hence the 1.5 s hold. A
wave is not a call, because the hand is well clear of the head. The
gesture detector in `human_awareness` requires that clearance, so the two
can't both fire.

Why every check: the first version (a wrist above the shoulder line within
0.6 body units of any ear) produced 45 phone_at_ear runs on 17 recordings
(6 R1 runs, 11 phone clips). Looking at the frames, 43 of them were false: a fist
raised beside the head, a chin or mouth rest while listening, a hand at
the glasses, hands on top of or behind the head, an arm round someone's
shoulders, wrists of hidden hands guessed at the shoulders of people seen
from behind, and a phantom track on a wall. Each check above came from one
of those. Both real ones (a phone taken from the hand to the ear) still
fire. Per-recording numbers are under Known limits.

**Phone in hand:** both of these, for `in_hand_min_s` (1 s):

- **Head down:** head pitch ≤ −`head_down_deg` (−20°). The pitch is
  human_head_pose's, relative to the camera-to-head ray, so "down" means
  down relative to looking at the camera.
- **A hand in front of the torso on a bent arm:**
  - The wrist is between the shoulders (± `side_margin`, 0.25 body units),
    from shoulder height down to `lap_below_hip` (0.5 body units) below
    the hips.
  - The arm is bent: either the elbow angle in the image is at least
    `min_elbow_bend_deg` (45°), or the forearm is shorter than
    `foreshortened_forearm` (0.6) × the upper arm, i.e. pointing at the
    camera, as when holding a phone in the lap.
  - Why the bent arm is needed: in a frontal view, hands hanging at the
    sides overlap the torso box. Without this check, anyone looking down
    while walking counted as texting.

A run survives frames without the cue for up to `max_gap_s` (0.5 s).
Frames that can't tell (no hands, no head pose) neither extend nor restart
a run.

**Optional phone-box confirmation (`objects.py`, `object_detection`,
default off):** `availability_node` then subscribes to `image_topic`. It
pairs each people message with its camera frame by exact header stamp, the
way `human_visualization` does (a `StampedBuffer` of `image_buffer_size`
frames). It runs an Ultralytics YOLO *detect* model (`object_weights`,
`object_classes`, default `["cell phone"]`). A phone box within
`object_max_dist` (0.4 body units) of a wrist, on any frame of a running
phone cue, shortens that cue's hold to `confirmed_min_s` (0.5 s). It never
creates a cue, and no box never vetoes one: a hand at the ear hides most of
the phone, and a phone is small a few metres away. The weights are not in
the repo (only pose models are) and are never downloaded automatically. A
missing file logs an error and the node runs keypoints-only. Checked only
for plumbing (image pairing, detection, assignment to people); not
measured on footage, for lack of detect weights. Interface for other
factors: `ObjectDetector(weights, classes=...).detect(image_bgr) ->
[DetectedObject(class_name, confidence, bbox_xyxy)]` and
`objects_near_person(objects, keypoints, scale, max_dist=0.4,
points=(wrists), class_name=None)` (None when none of `points` is seen).

**Weights (AV-6):** `weight_phone_in_hand` 0.7 > `weight_phone_at_ear` 0.5.
Texting takes the eyes off the surroundings, while a caller still looks
around; pedestrian studies find texting walkers miss more than callers.
These are starting values, not fitted.

## AV-3: carrying and pushing a cart (`carry.py`)

Same pattern as the phone cues: a per-frame True / False / None, held over
time per person, sizes in body units (`phone.body_frame`). Parameters are
nested under `carry:` in the yaml (ROS names `carry.<name>`). The first
version, tried on three R1 recordings, fired on still people only (hands
on a lap, typing, hands clasped, opening a bottle, people seen from
behind); every rule below marked *(R1)* was added because of that.

**What every keypoint frame needs, else None:**

- Both wrists, both elbows and the hips (the height band, and with the
  shoulders, the view).
- **Standing legs** *(R1)*: a knee at least `min_knee_drop` (0.75) below
  the hip line on a near-straight leg (bend ≤ `max_knee_bend_deg`, 36°,
  the walkers' maximum in trajectory's posture work). Legs seen and bent =
  seated = False. No whole leg seen = None.
- **Walking** *(R1)*: speed ≥ `carry_min_speed_mps` / `cart_min_speed_mps`
  (0.3 m/s, from the trajectory stage's `speed_mps` when
  `velocity_valid`). Standing or sitting still, both hands in front is
  as often a lap, a desk, a railing or a bottle being opened; the pose
  without walking, or before there is a velocity, is None. This is also
  the only rule that catches a seated person facing the downward-pitched
  camera: the pose model drew one man's occluded legs straight, and
  trajectory's own seated flag called him standing in 114 of 131 frames.

**Carrying** = both hands holding a load in front (a box, a tray, a crate):

- Both wrists from `band_below_shoulder` (0.2) below the shoulder line to
  `band_above_hip` (0.2) above the hip line, within `max_wrist_dy` (0.3)
  of each other in height, both arms bent (elbow angle ≥ 45° in the image,
  or the forearm under 0.6 × the upper arm, i.e. toward the camera - a
  box held in front, seen from the front).
- **Facing the camera** (shoulder width ≥ `side_on_max_ratio`, 0.45 body
  units, the person's left shoulder on the image's right, nose seen):
  wrists at least `min_wrist_gap` (0.6, ~24 cm) apart and inside the
  shoulder span (+ 0.15). Each check rules out a look-alike: clasped
  hands, a cup or a phone held in both hands (wrists closer); hands in
  front pockets (at the hip line, below the band); crossed arms (each
  wrist past the body midline by more than `cross_tolerance`, 0.1); hands
  on the hips (elbows more than `max_elbow_out`, 0.35, beyond their
  shoulder).
- **Turned away** *(R1)* (left shoulder on the image's left, or no nose):
  None. Hands held in front are hidden by the body, and YOLO-pose puts
  confident (0.5-0.9) guessed wrists on the back - the first version's
  most frequent false "carrying".
- **Side-on:** both wrists at least `side_min_reach` (0.7) ahead of the
  shoulder-to-hip line, on the side the nose is on (no nose = None).
  *(R1)* Hands clasped at the belly, or a phone held low in both hands,
  measured 0.38-0.55 there (wrists 0.2 apart: the gap means nothing
  side-on, it is depth). A box held against the belly puts the wrists at
  roughly its half-depth further out. Hands clasped behind the back are on
  the other side from the nose; a walking arm swing puts the wrists on
  opposite sides.
- **A held object is rigid:** during a run, the wrist-to-wrist distance
  must stay within `max_gap_spread` (0.3) of the run's mean, else the run
  starts over. Hands gesturing in front while talking pass every
  single-frame check but keep changing that distance.
- **Head down** (pitch ≤ −20°): carrying from keypoints is None. Two hands
  apart in front with the eyes on them is a tablet or a phone in both
  hands, which is `phone_in_hand`'s; this keeps the two factors from both
  firing (and summing to ~0) on the same pose. `phone_in_hand` needs the
  head down and one hand; `carrying` needs two hands apart, or an object.
- Held `carry_min_s` (1.5 s), gaps up to `max_gap_s` (0.5 s).

**Carrying from an object detector (hook):** `CarryDetector.update` takes
an optional list of the objects near this person, each with `class_name`
and `confidence` (`objects.DetectedObject`, or a `(name, confidence)`
pair); None = no detector ran. A class in `object_classes` with at least
`object_min_conf` (0.5) counts as a carrying frame, keypoints, legs and
speed or not (a suitcase next to a standing person is still luggage). The
default list is only `suitcase` (COCO 28): a backpack (24) or a handbag
(26) leaves the hands and the eyes free, so wearing one doesn't lower
availability at all. COCO has no box, tray, cart or stroller class;
`laptop` (63) would have caught the one real carried object in the R1
recordings (below), but a laptop on a desk next to a seated person would
count too, so it isn't in the default list. **Wiring:** `availability_node`
passes the same objects-at-the-hands list the phone cues get (the optional
object detector, `object_detection`); for carrying to use it, add
`suitcase` to the detector's `object_classes` as well (default: only
`cell phone`). With the detector off it gets None and carrying is
keypoints only. The video script runs no object detector.

**Pushing a cart / stroller** - side-on only, and only while walking:

- Both wrists at least `cart_min_reach` (0.7) ahead of the torso line on
  the nose's side, between `cart_max_above_hip` (0.8) above and
  `cart_max_below_hip` (0.3) below the hip line (handle height), on
  near-straight arms (elbow bend ≤ 40°, forearm not foreshortened), within
  0.3 of each other in height. Bent arms close in are carrying instead.
- Facing or turned away it is None: "ahead of the body" is along the
  camera ray, and a cart hides the hips.
- Same standing-legs, walking (0.3 m/s), rigid-grip and timing
  (`cart_min_s`, 1.5 s) rules.

**Weights (AV-6):** `weight_carrying` 0.3, `weight_pushing_cart` 0.4,
both below the phone factors. A load occupies the hands, not the eyes: the
person still sees the robot, but is slower to step aside and can't
gesture. A cart or stroller is bulkier and has to be steered, and part of
the attention is on it (or the child in it), so it weighs a bit more.
Starting values, not fitted.

**Not detected, on purpose:** a bag hanging from one straight arm (a
shopping bag, a briefcase) or a laptop carried in one hand looks exactly
like an empty hand from keypoints; a load held while standing still; a
cart pushed toward or away from the camera; a load held low on straight
arms.

**On real footage (R1, 2026-12-20).** All six `r1_20261118_*` recordings
(~2 h, ~170k track-frames with keypoints), with the keypoints, head pitch
and trajectory velocity of the video script's replay and `CarryDetector`
run on them offline; every frame where a cue fired was cropped from
`camera.mkv` and looked at (`test_output/eval_20261220_carry/`).

- **Nobody in these recordings carries a load or pushes a cart.** The only
  carried object is an open laptop, held in one hand by someone walking
  right past the camera (131459) - not a two-hand pose, missed, as
  designed. So both factors' true positives are verified only on the
  synthetic tests.
- **First version, on the three short recordings: 18 held `carrying`
  episodes, all false** - seated
  people typing or with hands on the lap (122231, 131459), people seen
  from behind with guessed wrists on their back (122749, 122231), hands
  clasped or a phone held in front side-on (122749), a man opening a water
  bottle (122231). The rules marked *(R1)* above came from these.
- **Final version: 0 held factors in all six recordings.** Single-frame
  cues left (none lasted 1.5 s): `carrying` 16 frames in 6 bursts of at
  most 1.1 s - walkers opening a bottle (114918) or holding a phone or a
  small device in both hands at the chest (114918, 122749, 123057), i.e.
  hands busy but no load: false cues, dropped by the hold time;
  `pushing_cart` 4 frames - a man leaning on a chair back while moving
  (122231, could really be pushing the chair), a man bending to put
  something down (114918), the laptop passer-by (131459): false or
  unclear, all single frames.
- Cost: carrying from keypoints is None on most frames (no legs in view
  close to the robot, still people, turned away), so a still person
  holding a box is never `carrying` from keypoints. Accepted: a false
  "occupied" is worse than an unknown here.

## AV-4: in a conversation (`conversation.py`)

"Member of a group (F-formation) with mutual facing within
`group_facing_deg`." Unlike the other cues this looks at everyone in the
message at once.

- **Engaged pair:** two people within `group_max_distance_m` (2.0 m, Hall's
  close social distance) who each face the other within `group_facing_deg`
  (60°, the design doc's value). In a circle of three or more, each member
  faces the centre, which puts every neighbour 30-45° off their facing
  direction, so pairs are enough to find the group.
- **Where people are:** in the robot's ground frame, from `distance_m`
  along `bearing_deg`, turned by `camera_yaw_deg`. This is the same as
  human_awareness's reaction detector; the camera's small offset from the
  robot's centre is ignored.
- **Which way they face:** the head's direction. Head yaw is relative to
  the camera-to-head ray (0 = facing the camera, + = turned toward image
  left), so facing = the direction back to the camera, turned by the yaw.
  The head stands in for the body: in a conversation people turn their
  heads to the speaker.
  - **The sign is checked on footage.** With it, mutual facing on the R1
    clips is 909 frames vs 2 with the sign flipped (122231), 354 vs 32
    (122749), 410 vs 58 (114918) and 5012 vs 72 (111113).
- **Hold:** mutual facing held for `conversation_min_s` (2 s, not two
  people passing). A glance away of up to `max_gap_s` (1 s) keeps it going.
- **Unknown:** a person with no head pose or no distance is None. Alone, or
  nobody facing them back, is False.
- **Not counted:** walking side by side while talking. They face where
  they walk, and from one camera that can't be told from just walking
  together.
- **Weight 0.4:** attention is on the partner and interrupting has a social
  cost, but eyes are up, so less than a phone.

**On the R1 footage (2026-12-28)**, run offline on the six recordings'
exports (`test_output/eval_20261220_phonefix/*_before/`), with bearing
recomputed through the R1 lens model:
- 21 tracks reach a held conversation.
- One frame per run, judged by eye
  (`test_output/eval_20261228_av45/conversation_runs.jpg`), 12 runs:
  - **6 right:** seated pairs turned to each other, a standing pair, a man
    and a woman facing each other.
  - **2 wrong:** two people sitting in rows in a seminar room (131459),
    and a woman walking past a seated man (114918).
  - **4 unclear:** small background figures, or one person looking down at
    a phone while the other faces them.
- Range noise along the camera ray is what lets the seminar-row pair
  through: people behind one another read as close and facing.

## AV-5: in a hurry (`hurry.py`)

"Speed well above the walking norm for the place type for more than 2 s."

- **Threshold:** `hurry_ratio` (1.4) × `walking_norm_mps` (1.3 m/s, typical
  indoor walking), so 1.82 m/s.
- **Noise margin:** the speed is human_trajectory's window slope, with its
  standard error. A frame counts only if the speed minus `std_margin` (2)
  standard errors clears the threshold. Monocular range noise can fake
  speed; the trajectory stage already makes the speed unknown above 3 m/s
  and before a 1 s window.
- **Hold:** `hurry_min_s` (2 s, the requirement's), gap 0.5 s. No valid
  speed is None and never extends a run.
- **Place type:** the walking norm should depend on the place type, which
  the environment stage C will provide. `hurry_threshold_mps(params,
  place_type)` already looks up `HurryParams.place_walking_norms` and falls
  back to the single norm. Wiring stage C's place type to it is all that's
  left.
- **No gait cue:** stride and cadence from the ankles were left out. From
  a pitched wide-angle camera the ankles are often cut off, and speed
  already carries the signal.
- **Weight 0.5:** someone in a hurry won't stop or yield, about as much as
  someone on a call.

**On the R1 footage (2026-12-28):**
- Nobody hurries in the six recordings: median speed 0.01-0.04 m/s, 99th
  percentile 0.52-0.74 m/s, maximum 1.08-2.99 m/s.
- 0 held `in_hurry`. The noise margin was barely needed: still 0 with
  `std_margin` 0, and still 0 with the threshold also lowered to 1.2 × the
  norm. Only with a 1 s hold as well did one 14-frame hold appear
  (114918).
- So the factor is verified as a true positive only synthetically.

## Parameters

All of these are in `src/human_availability/config/human_availability.yaml`;
the comments there give the reasons.

## Offline

`scripts/test_tracking_head_pose_and_gaze_on_video.py` runs the same
detector and aggregator, with the yaml defaults, and exports
`availability_value`, `availability_confidence` and `availability_factors`
per row (`--export-jsonl`). The run recorder writes the same three fields
into `predictions.jsonl` and draws an `avail <value> c<conf> <factors>`
line under each box on `annotated.mkv`.

The script's `bearing_deg` now goes through the lens model when
`--camera-info-file` is given, as head_pose_node's does. Before, it always
used the pinhole formula, which on the R1 fisheye put people at the image
edge at about half their true angle. Exports made before 2026-12-28 have
the old bearing.

## Known limits

**Phone at the ear, measured (2026-12-20).** Factor runs before → after
the tightening. Each recording was replayed once with
`scripts/test_tracking_head_pose_and_gaze_on_video.py` (R1 flags), and
both rule versions were run on the same recorded detector inputs. Every
run was judged from crops of the frames. Outputs are in
`test_output/eval_20261220_phonefix/`.

| recording | before | after | what the "before" runs were |
|---|---|---|---|
| R1 122231 (7 min) | 7 | 0 | fist raised beside the head (t2 723-743), arm round a friend's shoulders, hands on top of the head, a neighbour's hand at the head |
| R1 122749 (4 min) | 3 | 0 | wrists of a person seen from behind, typing, guessed on the shoulders; a hand at the glasses |
| R1 123057 (26 min) | 25 | 0 | chin/mouth rests (one 10 s), rubbing the eyes, hands behind the head, fixing hair, typing seen from behind |
| R1 114918 (47 min) | 7 | 1 | stretches, hands on the head, chin rests; **1 real call (t52, kept)**; 1 phone held at the mouth, not the ear (missed both before and after) |
| R1 111113 (26 min) | 1 | 1 | **real call (t30, kept)** |
| R1 131459 (7 min) | 0 | 0 | |
| phone clip whatsapp_1117_04 | 2 | 2 | a phantom track (keypoints on an empty wall): **still fires** |
| 10 other phone clips | 0 | 0 | |

phone_in_hand did not change (74 runs before and after). It is right when
someone holds a phone, and wrong on laptop typing, chin rests with the
head down, clasped hands and stretches.

- **Few real calls to check against.** Only two real phone-at-ear moments
  exist in the footage, both side-on. Several limits sit close to them
  (`wrist_from_shoulder` 0.22 vs 0.24 for one call and 0.17-0.19 for
  typing seen from behind; `face_min_frac` 0.3 vs 0.44 / chin rests up to
  0.25). A frontal call has only been checked on synthetic keypoints
  (`test_phone.py`). Re-check on recorded calls when there are some.
- **A phone held in front of the mouth** (voice message, speaker) is
  neither factor.
- **A hand resting on the cheek** with the elbow down is still
  indistinguishable from a call by keypoints. So is the phantom track.
- **Phone box confirmation is unmeasured:** no YOLO detect weights are in
  the repo. With `object_detection` off (default) everything above is
  keypoints only.
- **Phone in hand needs a head pose.** With the face away from the camera,
  6DRepNet360 still gives a pitch, but it is less reliable from behind.
  Laptops, cups and books held in front with the head down also count;
  the detector's `laptop` class could veto that, untried.
- **Seated people:** a phone in the lap below `lap_below_hip` is missed;
  hips are often hidden by a table, in which case the lap limit comes from
  an assumed torso length.
