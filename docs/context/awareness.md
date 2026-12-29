# Awareness over time (stage D, first dimension)

## Design reference

`docs/context/design_doc.md`: Part II "D · Per-ID aggregation" (temporal
fusion per ID, awareness × availability × willingness, each a value plus a
confidence with decay), its "D · Aggregation" parameter table
(`tau_awareness_s`, `cue_max_age_s`, `init_value`, `fusion_weights`), and
Part III's "All cues → fusion" adapter ("last value" cache; missing =
unknown, not 0).

Only the **awareness** dimension is built (requirements AW-1..9 and, since
2026-12-10, AW-12..15: see "Further evidence" below). Availability,
willingness, the trajectory cues, the combined cooperation score and
stage C (environment) are not: they need robot odometry or labeled
environment data the project doesn't have yet.

## What it is

Every stage before this one (A, B1, B2) produces per-frame cues with no
memory of the person. Awareness is the first per-person state: for each
`track_id`, a **value** ("knows the robot is there", 0..1) and a
**confidence** (how much recent observation backs the value, 0..1), driven
by `human_gaze`'s per-frame `sees_robot` decision. After the last sighting
it holds for `forget_delay_s` = 4 s, then decays over `tau_awareness_s` =
20 s (see "Forgetting timescale").

Awareness is not "looking right now". Someone who looked at the robot three
seconds ago and is now talking to someone else still knows it's there, so
the value climbs within a second of a real look, stays put for 4 s, and
then fades with a ~14 s half-life. It does not drop as soon as the person
looks away.

Code: `src/human_awareness/human_awareness/awareness.py`
(`AwarenessAggregator`, pure Python, no ROS imports, unit-tested in
`src/human_awareness/test/`), `adapters.py` (PersonDetection → cue) and
`awareness_node.py` (the ROS wrapper).

## The model

Per track, over each stretch of time, one of these cases holds. Each update
is the exact solution for constant evidence over the interval:

| cue holding | value | confidence |
|---|---|---|
| clear look at the robot (`direct_contact`, weight w) | rises toward 1, time constant `rise_time_s / w` | rises toward 1, time constant `confidence_time_s / w` |
| robot only in view (`sees_robot`) | rises toward `view_max_value` (0.7) with `view_rise_time_s` (10 s); held if already above | same |
| in view, doesn't see it (weight w) | relaxes toward `(1 - w) × init_value` with `tau_awareness_s` | rises toward 1, time constant `confidence_time_s / w` |
| no usable cue | relaxes toward `init_value` (0.5) with `tau_awareness_s` | decays toward 0 with `tau_awareness_s` |

The two value decays don't start until `forget_delay_s` after the last
moment a "sees the robot" cue held; until then the value doesn't fall at
all. Confidence decay has no such delay: it tracks how recently the person
was observed, not what they remember.

With the defaults (head-only w = 0.5, iris w = 1): 1 s of a head-only clear
look takes a new person from 0.5 to 0.82; a single head-only frame at
30 fps closes 3.3% of the remaining gap to 1 (+0.016 from 0.5). Watched not
looking, a head-only person settles at 0.25 and an iris-confirmed one at 0.
Not seen at all, the value settles back at 0.5 with confidence 0.

## Design decisions

- **Two speeds (2026-12-29).** Only an unmistakable look raises the value
  fast. Having the robot somewhere in view, peripheral vision included, is
  weaker evidence: it takes a new person from 0.5 to 0.6 ("aware") in about
  7 s and never past 0.7. It does count as contact for `forget_delay_s`, so
  someone who once looked clearly isn't forgotten while the robot stays in
  view. 10 s and 0.7 are picked, not fitted. On the 11 labeled phone clips
  (41 people), compared with the same model fed the hand labels: "aware"
  wrongly or over 1 s too early for 2 people instead of 16, mean value error
  0.055 instead of 0.171; 3 people became aware late and 2 not at all, mostly
  where the eyes are too small to confirm a clear look (`gaze.md`, "Two
  levels").
- **Fast rise, slow fade.** One clear look is enough to know the robot is
  there; looking away doesn't undo it. The rise has its own time constant
  (`rise_time_s` = 0.5 s at weight 1, so 1 s for head pose), which damps
  one-frame flickers. Everything else decays with `tau_awareness_s`, after
  the `forget_delay_s` hold.
- **"Not looking" is weak evidence, "not seen" is none.** A valid
  observation of someone not looking pulls the value down over
  `tau_awareness_s`. A head-only reading only pulls it halfway down (to
  0.25), because head pose can't see the eyes. A frame with no usable cue
  pulls toward 0.5 ("don't know"), never toward 0, per the design doc's
  "missing = unknown, not 0".
- **Confidence grows with any valid observation, not only with
  sightings.** Watching someone for 20 s who never looks at the robot is
  real evidence that they haven't noticed it. If only sightings raised
  confidence, that person would stay "don't know" forever, and the future
  combination step (which drops dimensions under `min_confidence` = 0.3)
  would ignore exactly the people who haven't noticed the robot.
- **Iris counts double head pose** (`iris` = 1.0, `head` = 0.5 in
  `config/fusion_weights.yaml`, the design doc's `fusion_weights` file;
  node parameters `weight_iris`/`weight_head` until 2026-12-10). The weight
  scales the rise rate, the not-looking floor and the confidence build-up
  together. This is the design doc's premise (iris is the finer signal),
  not a measured ratio. The labeled clip can't measure it: see "Empirical
  validation".
- **A cue only comes from a fresh observation:** an ACTIVE track, a valid
  head pose, and a phase-2 decision that actually ran (`distance_method`
  not `""`/`"none"`). Anything else is "no cue":
  - `LOST_KALMAN`/`LOST_GALLERY` tracks are still published, but with the
    keypoints of their last match. `head_pose_node` and `gaze_node` skip
    them (as the video script does), so they arrive with
    `head_pose_valid=false`. The adapter also checks the state itself, so
    a stream recorded before those nodes skipped them still gives no cue.
  - A frame where phase 2 couldn't run (no confident nose/eyes, no
    distance) has `sees_robot=False` without having tested anything.
  - The script's flat phase-1 fallback (`--aware-threshold-deg`) stays a
    display-only label and is not used as a cue.
- **`sees_robot` for whether, `direct_contact` for how fast.** Peripheral
  sight of the robot is enough to know it's there (the design doc's own
  reason for the robot cone), but only slowly; see "Two speeds".
- **A clear look arrives ready-made.** `gaze_node` only leaves
  `direct_contact` true when the eyes were readable and on the camera, and
  the script feeds the same field, so ROS and script agree.
- **`cue_max_age_s` is a hold, not a filter on arrival.** A cue holds from
  its frame until a newer one replaces it or it is 0.5 s old (the design
  doc's "last value" cache). A one- or two-frame detection gap doesn't
  break a run of evidence. A long gap is "no cue" after 0.5 s. A frame with
  no usable cue doesn't cancel the held one.
- **Time comes from header stamps, not the node clock.** The result is
  independent of frame rate and of how often `observe` is called (a unit
  test checks 10/30/60 fps give the same values), and a recorded stream
  replays identically at any speed. Three exceptions, decided by
  `adapters.classify_stamp`:
  - A message up to 1 s older than the newest one was delivered out of
    order. It is dropped with a warning, since the newer state already
    covers that moment.
  - A jump back of more than 1 s means the source restarted (looping bag,
    reset simulation). All state is reset, with a warning.
  - An unset stamp (0) is timed by when the message arrived, with a
    one-time warning. The upstream nodes keep working on such a stream
    (they fall back to a nominal frame step), and awareness would
    otherwise never move.
- **State lives as long as the tracker publishes the ID.**
  `human_tracking` publishes every live track, `LOST_*` included, in every
  message. The state of a lost person keeps decaying toward "don't know"
  and carries on when ReID brings the same `track_id` back. An ID missing
  from a message has been forgotten (gallery timeout) or merged, so its
  state is dropped (a merged one only after its evidence has moved, below).
- **A merge moves the young ID's evidence by replaying it (requirement
  AW-7, 2026-11-30).** When `human_tracking` reconciles a just-created
  track into an older lost identity, it lists the young ID in the
  survivor's `merged_track_ids`. `AwarenessAggregator.merge(young,
  survivor)` rewinds the survivor to its state just before the young
  track's first observation, then replays both tracks' observations since
  then in stamp order as one track. The result is exactly what one
  continuous identity would have given (tested to float precision), so
  the young track's looks count with the same rise, hold and fade rules
  as any others, without a separate "how to combine two states" rule.
  Alternatives rejected: taking the higher value (invents nothing but
  ignores the survivor's decay timing) or a confidence-weighted average
  (mixes two different moments in time).
  - To rewind, each track keeps its observations (stamp, cue, state after)
    for the last `merge_history_s` (5 s), plus the newest older one. At
    10-30 fps that is 50-150 small entries per person.
  - A young track older than `merge_history_s` at merge time can only
    replay its last `merge_history_s`. The tracker reconciles only within
    `reconcile_window_s` (1.5 s) of a track's creation, so with the
    defaults this doesn't happen.
  - `merged_track_ids` is listed on every message while the survivor
    lives, not only on the merge frame, so a dropped message doesn't lose
    the merge. `merge` is one-shot: once the young ID's state is moved,
    later listings do nothing.
  - Merges are applied before the frame's own cues, so the frame extends
    the replayed history.
- **Extends `PersonDetection` again rather than adding a message type**,
  as every stage so far has: `awareness_value` / `awareness_confidence`,
  with message defaults 0.5 / 0 so a detection that never went through
  `awareness_node` reads as "don't know", not "not aware". The node
  republishes the whole `PersonDetectionArray`, one message out per message
  in, with the same header.
- **Published per input message, not at `output_rate_hz`.** The design
  doc's fixed 10 Hz tick is for the combined score, which will merge
  streams at different rates. For one dimension fed by one ~10-30 Hz
  stream, publishing per message keeps it aligned with the frames.

## Further evidence: gestures, reactions, proximity prior (AW-12..15, 2026-12-10)

Sightings were the only evidence until now. Four requirements add more,
all under the project rule **prefer "unknown" over a false "aware"**:
missing evidence only loses information, a false one makes someone look
aware. Every new input needs a fresh observation of the person (ACTIVE, a
head pose, a phase-2 decision with `distance_m` > 0); anything missing (no
odometry, no distance, a LOST track) gives no evidence, never a guess.

### One weights file (AW-14)

`config/fusion_weights.yaml` (`fusion_weights.py`; node parameter
`fusion_weights_file`, "" = the installed one) holds every source's weight:
`iris` 1.0, `head` 0.5, `gesture` 0.6, `reaction` 0.15,
`proximity_prior` 0.1. Every key is required and an unknown key is an
error, so a typo can't fall back to a default silently. Iris/head keep
their exact old meaning and values (a test checks the file-built
aggregator equals the old default one). The weights mean different things
per kind of source, documented in the file:

- gaze (iris, head): rate multiplier, as before; range (0, 1];
- events (gesture, reaction): the fraction of the value's and the
  confidence's gap to 1 one event closes; range [0, 1], 0 = off;
- proximity prior: rate multiplier of its pull (`w / rise_time_s`); range
  [0, 1], 0 = off.

### Robot motion from odometry

The prior and reactions need to know the robot is moving. `awareness_node`
subscribes to any `nav_msgs/Odometry` topic (`odom_topic`, default `odom`;
"" = off). Nothing robot-specific: it uses the standard contract (pose in
the odometry frame, twist in the robot's own frame). `robot_motion.py`'s
`OdometryBuffer` looks the robot up **by the frame's header stamp** (AW-8),
interpolating between the two samples around it when both are within
`odom_max_age_s` (0.2 s), else the nearest one within it, else `None`. No
odometry received, odometry stopped, or a clock mismatch between the two
streams all give `None`: prior and reactions are off for that frame.
"Moving" is linear speed >= `robot_moving_speed_mps` (0.1); turning in
place doesn't count. On a stamp restart the buffer is cleared with the
rest.

### Proximity prior (AW-13)

While the robot is moving and the person is within `prior_max_distance_m`
(1.5 m, by `distance_m`), `observe(..., prior=True)` adds a pull toward
`prior_max_value` (0.55, below the 0.6 "aware" threshold so the prior alone
never makes anyone aware) at rate `proximity_prior / rise_time_s` (0.2/s,
time constant 5 s), summed exactly with whatever the gaze cue does. It is
held like a cue for `cue_max_age_s`; a frame where the conditions fail
ends it at once. Conservative choices:

- **It never lowers the value** and acts only below its ceiling; the
  crossing time when a fading value drops through the ceiling is solved
  exactly, so frame-rate independence still holds (tested).
- **It adds nothing while the person is seen looking** (a sighting says
  more) and **never raises confidence** (it is not an observation of the
  person).
- **Not reported as evidence** (AW-15) and doesn't start the forgetting
  hold.
- In practice it always competes with a gaze cue (distance needs a head
  pose). Watched long enough: head-only "not looking" settles at ~0.49
  (instead of 0.25), iris "not looking" at ~0.44 (instead of 0),
  no cue at all at ~0.54 - all short of "aware".

### Gesture toward the robot (AW-12b)

`gestures.py`: a raised hand (raised palm or wave) from COCO-17
keypoints, confirmed over `gesture_min_frames` (3) consecutive frames, is
strong evidence (`gesture` 0.6: from 0.5 one gesture gives 0.8). Rules,
all conservative:

- the person must face the robot on **every** frame of the run:
  `theta_to_robot_deg` <= `gesture_max_theta_deg` (45°), so waving at
  someone else doesn't count. No angle (no head pose / distance) = no
  gesture;
- nose, both shoulders and the arm's shoulder/elbow/wrist confident
  (>= 0.5); sizes in shoulder widths (scale-free);
- wrist above the shoulder by >= 0.3 shoulder widths and above the elbow
  (forearm up), and >= 0.7 shoulder widths from the nose, so a phone at
  the ear, a hand on the face or in the hair doesn't count;
- a frame without the gesture or a gap > `gesture_max_gap_s` (0.5 s)
  restarts the count; a run counts once however long the hand stays up.
  The event is stamped with the run's first frame.

A wave's sideways oscillation isn't tracked: the raised hand alone counts.

### Movement reaction (AW-12a)

`reaction.py`: each track keeps a short position history from
`distance_m` + `bearing_deg` (robot frame: x forward, y left;
`camera_yaw_deg` for a camera not facing forward), moved into the odometry
frame with the robot's pose at the same stamp, so the robot's own motion
doesn't look like the person moving. Over a `reaction_window_s` (2 s)
window, least-squares velocities of the first and second halves are
compared:

- **slow-down**: >= `reaction_min_walk_speed_mps` (0.6) over the first
  half *and* each of its quarters (a sustained walk, not one step), then
  <= `reaction_slow_down_ratio` (0.3) of that;
- **sidestep**: within `reaction_path_half_width_m` (0.6 m) of the robot's
  line of travel, then moving away from it by >=
  `reaction_deviation_min_m` (0.3 m, the design doc's `deviation_min_m`)
  over the second half, not already doing so in the first (someone simply
  crossing the robot's path moves out of it at a steady rate: no
  reaction);
- the robot moving during the whole second half, and at its start within
  `reaction_max_distance_m` (3 m) of the person and heading toward them.

It is weak evidence (`reaction` 0.15: 0.5 → 0.575) and **retroactive**:
the event is stamped with the start of the window's second half, and
`AwarenessAggregator.add_event` rewinds the track to that stamp and
replays its observations since (the merge machinery), so the result
equals applying it when it began (tested to float precision). That stamp
is up to half a window before the real change, so the evidence looks
older, not newer. More conservative choices:

- any frame without a position or odometry, a gap > `reaction_max_gap_s`,
  or a change of `distance_method` clears the track's history;
- **only `ground_plane` distances by default**
  (`reaction_distance_methods`): shoulder-width and height distances jump
  when a person turns, which looks like walking. In simulation (a person
  standing while the robot approaches, 15 fps), i.i.d. per-frame distance
  noise of 5% gave 0 false reactions in 2400 s; 10% gave 51 (one per
  ~47 s). Ground-plane distance at 2-3 m should be ~2% per pixel of ankle
  jitter;
- one reaction per episode (the history is cleared when it fires).

### Events in the aggregator

`AwarenessAggregator.add_event(track_id, AwarenessEvent(stamp, source))`:
value and confidence each close `w` of their gap to 1, and the
`forget_delay_s` hold restarts from the event's stamp (the person knew the
robot was there then). An event older than the kept history
(`merge_history_s`) is applied at the oldest kept observation. Events and
the prior are recorded in the observation history, so **merges (AW-7)
carry them**: a test merges a young track that had a prior, a late
(retroactive) reaction and a gesture, and gets the continuous identity's
result.

### Last evidence report (AW-15)

`PersonDetection.awareness_evidence_source` is the source of the last
evidence the person knew the robot was there: `iris`/`head` (a
`sees_robot` frame, by `gaze_source`), `gesture` or `reaction`; "" if
none. `awareness_evidence_age_s` is the time from that evidence's stamp
to the message's stamp (-1 if none). "Not looking" and the prior are not
evidence of awareness and never appear. Both survive LOST and merges.

### Checked over ROS

The node, launched from the installed yaml (`ROS_DOMAIN_ID` isolated),
was fed 8 s of synthetic frames at 15 fps plus odometry at 50 Hz (robot at
0.3 m/s, odometry stopping at 6 s): all 121 messages answered; a close
head-only "not looking" person read 0.544 at 4 s vs 0.455 for the same
person at 2.5 m (prior), and began falling once odometry stopped; a raised
hand facing the robot was logged once, evidence `gesture` with the right
age; a ground-plane walker who stopped 2.4 m ahead of the robot was
logged as a reaction, evidence `reaction`, age 1.0 s at detection.

## Forgetting timescale (2026-11-16)

On the first live run on the Unitree R1, awareness dropped too fast after
looking away: with the design doc's `tau_awareness_s` = 8 s and decay
starting at once, a person who looked straight at the robot (iris-sourced)
and then looked away fell to 0.61 after 4 s and 0.37 after 8 s. The values
now come from memory research instead:

- **Forgetting doesn't start right away.** Zhang & Luck (2009, *Psychological
  Science* 20(4)) found visual working memory holds a seen item for several
  seconds with no loss of precision, and the chance of still having it
  only starts falling between about 4 and 10 s. Hence `forget_delay_s` = 4.
- **Unrehearsed short-term memory is gone after ~18-30 s.** Peterson &
  Peterson (1959): recall fell from ~80% at 3 s to under 10% at 18 s while
  rehearsal was blocked. That is a lower bound for this use: Keppel &
  Underwood (1962) showed almost no forgetting at 18 s on the first trial,
  so much of the loss was interference from earlier items, and a robot in
  the room is one salient object, not a list of trigrams. Memory for
  objects in a scene also lasts far longer (Hollingworth & Henderson 2002;
  Hollingworth 2006). `tau_awareness_s` = 20 s puts the halfway point at
  4 + 14 = 18 s and leaves about a quarter at 30 s.

Iris-sourced look, then (values at +2 / +4 / +8 / +15 / +30 s):

| after looking away | before (tau 8, no delay) | now |
|---|---|---|
| watched, head-only "not looking" | 0.83 / 0.70 / 0.53 / 0.37 / 0.27 | 1.00 / 1.00 / 0.86 / 0.68 / 0.45 |
| watched, iris "not looking" | 0.78 / 0.61 / 0.37 / 0.15 / 0.02 | 1.00 / 1.00 / 0.82 / 0.58 / 0.27 |
| out of view | 0.91 / 0.82 / 0.69 / 0.58 / 0.51 | 1.00 / 1.00 / 0.92 / 0.80 / 0.64 |

Not fitted to awareness ground truth (there is none yet). The "Empirical
validation" numbers below were measured with the old 8 s / no-delay values.

## Interfaces

`awareness_node` (`ros2 launch human_awareness human_awareness.launch.py`):

- subscribes `gazes_topic` (default `human_trajectory/people`,
  `human_awareness_msgs/PersonDetectionArray`): `gaze_node`'s output with
  positions added by `trajectory_node` (`docs/context/trajectory.md`).
  Awareness doesn't use those fields yet; set `gazes_topic:=human_gaze/gazes`
  to run without the trajectory stage;
- publishes `awareness_topic` (default `human_awareness/awareness`), the
  same message with, for every detection with `track_id >= 0`:
  - `awareness_value` (float32, 0..1): rises while the person sees the
    robot, fades over `tau_awareness_s` otherwise; 0.5 = don't know;
  - `awareness_confidence` (float32, 0..1): 0 = no observation behind the
    value. A consumer should ignore the value below some confidence (the
    design doc's `min_confidence` = 0.3).
  - Untracked detections (`track_id = -1`) pass through at 0.5 / 0.
  - `awareness_evidence_source` / `awareness_evidence_age_s`: the last
    evidence of awareness and its age (AW-15, above).
- subscribes `odom_topic` (default `odom`, `nav_msgs/Odometry`, optional:
  "" = off) for the robot's motion; without it the prior and reactions
  are off.
- reads `merged_track_ids` from `human_tracking` (passed through unchanged
  by head pose and gaze) to move a merged-away ID's evidence onto its
  surviving identity, logging "Track N was merged into M" once per merge.

`scripts/test_tracking_head_pose_and_gaze_on_video.py` draws each visible
person's value, confidence and a bar ("aware 0.82 conf 0.61"), and adds
`awareness_value`/`awareness_confidence` to every `--export-jsonl` row. It
builds the same cue the adapter does, so script and node agree (checked,
see below). It applies merges from `Tracker.merged_ids` the same way the
node does; `--no-awareness-merge` turns that off for comparison.

## Parameters (`AwarenessAggregator` / `awareness_node`, `config/human_awareness.yaml`)

| param | default | meaning |
|---|---|---|
| `tau_awareness_s` | 20.0 | design doc's name (its value was 8.0): time constant of the fade once forgetting starts; also how fast confidence fades without observation |
| `forget_delay_s` | 4.0 | new: after the last sighting, no forgetting at all for this long |
| `cue_max_age_s` | 0.5 | design doc: a cue holds for at most this long after its frame |
| `init_value` | 0.5 | design doc: where a new `track_id` starts (confidence always starts at 0); also the "don't know" level unseen people relax to |
| `rise_time_s` | 0.5 | new: time constant of the rise during a clear look, at weight 1 (head pose: 1 s) |
| `view_rise_time_s` | 10.0 | new: time constant of the slow rise while the robot is only in view |
| `view_max_value` | 0.7 | new: ceiling of that slow rise |
| `confidence_time_s` | 2.0 | new: time constant of the confidence build-up while a cue holds, at weight 1 (head pose: 4 s) |
| `fusion_weights_file` | "" | the design doc's `fusion_weights`: YAML with every source's weight (`iris` 1.0, `head` 0.5, `gesture` 0.6, `reaction` 0.15, `proximity_prior` 0.1); "" = installed `config/fusion_weights.yaml`. Replaces the `weight_iris`/`weight_head` parameters |
| `odom_topic` | `odom` | new: `nav_msgs/Odometry` for robot motion; "" = off |
| `odom_max_age_s` | 0.2 | new: odometry must be this close to a frame's stamp |
| `robot_moving_speed_mps` | 0.1 | new: "robot moving" threshold (linear speed) |
| `camera_yaw_deg` | 0.0 | new: camera heading in the robot's frame (+ = left), for reaction positions |
| `prior_max_distance_m` | 1.5 | new (AW-13): prior only within this `distance_m` |
| `prior_max_value` | 0.55 | new: the prior's ceiling, below the 0.6 "aware" threshold |
| `gesture_min_frames` | 3 | new (AW-12b): consecutive frames to confirm |
| `gesture_max_gap_s` | 0.5 | new: longer gap restarts the count |
| `gesture_max_theta_deg` | 45.0 | new: must face the robot (`theta_to_robot_deg`) on every frame |
| `gesture_min_keypoint_conf` | 0.5 | new |
| `gesture_min_raise_sw` | 0.3 | new: wrist above shoulder, in shoulder widths |
| `gesture_head_clearance_sw` | 0.7 | new: wrist away from the nose, in shoulder widths |
| `reaction_window_s` | 2.0 | new (AW-12a): halves compared |
| `reaction_min_samples_per_half` | 4 | new |
| `reaction_max_gap_s` | 0.5 | new |
| `reaction_max_distance_m` | 3.0 | new |
| `reaction_min_walk_speed_mps` | 0.6 | new |
| `reaction_slow_down_ratio` | 0.3 | new |
| `reaction_deviation_min_m` | 0.3 | design doc's `deviation_min_m` |
| `reaction_path_half_width_m` | 0.6 | new |
| `reaction_distance_methods` | `[ground_plane]` | new: distance methods trusted for positions |
| `merge_history_s` | 5.0 | new: how far back observations are kept so a merge can replay them; must cover `reconcile_window_s` plus confirmation |

The two new time constants are picked, not fitted. `rise_time_s` caps
what one false-positive frame can do (at 30 fps, +0.016 from 0.5, +0.025
from the head-only floor of 0.25) while a 0.3 s look, the design doc's
minimum fixation, already moves a new person from 0.5 to 0.63 (head) or
0.73 (iris). `confidence_time_s` makes about 1.4 s of
head-only observation clear the design doc's `min_confidence` = 0.3.

## Empirical validation

- **Unit tests**: 116 cases in `src/human_awareness/test/` since
  2026-12-10 (`test_evidence.py` for AW-12..15 in the aggregator and the
  adapters, `test_gestures.py`, `test_reaction.py`, `test_robot_motion.py`).
  `test_awareness.py` (the original cases):
  start at 0.5/0; missing cues never move it off 0.5; rise and fade match
  their time constants; iris counts more than head; a one-frame flicker
  moves it < 0.03; a cue counts for at most `cue_max_age_s`; identical
  results at 10/30/60 fps; state survives LOST and resumes; pruning;
  out-of-order stamps; the adapter's ACTIVE / head pose / phase-2 rules;
  in-order / reordered / restart stamp classification.
- **The labeled WhatsApp clip** (`data/ground_truth/whatsapp_1017_headpose.*`,
  full script, `--reid-device cuda:0 --head-pose-device cuda:0
  --gaze-device cuda:0 --head-only-extra-deg 35`). The labels mean "looking
  right now", not "aware", so this is a qualitative check, not a score:
  - Rises during looking runs: track 1, frames 15-63: 0.63 → 0.92; track 2,
    247-294: 0.76 → 0.95; track 4, 127-160: 0.45 → 0.77, and 407-484 →
    0.95.
  - Fades over ~8 s when a not-looking stretch follows: track 4 after frame
    484 reads 0.95 → 0.89 / 0.81 / 0.70 at +1 / +2 / +4 s (the model alone,
    head-only, predicts 0.87 / 0.80 / 0.67; the difference is a few
    false-positive frames). Track 2 across its 5.7 s not-looking run
    (frames 379-549): 0.93 → 0.70 at +4 s.
  - No jumps: the largest frame-to-frame change on any track is 0.018;
    the 7 isolated one-frame `sees_robot` flickers of the labeled people
    moved it by ≤ 0.012.
  - It is not a "looking now" signal, as intended: mean value on labeled
    looking vs not-looking frames is 0.88 vs 0.89 (track 1), 0.83 vs 0.80
    (track 2) and 0.77 vs 0.69 (track 4). Tracks 1 and 2 glance at the
    robot every few seconds and stay aware throughout.
  - ReID returns carry the state on: track 4 is gone for 3.0 s (frames
    320-409) and comes back at 0.555 / 0.387 (left at 0.581 / 0.566: both
    decayed by exactly e^(-3/8)); track 1 is gone 0.9 s and comes back at
    0.768 / 0.619.
  - The gaze stage's output is untouched: with awareness added, the export
    is identical row for row to the script before this change (2001 rows),
    and scoring still gives precision 0.83 / recall 0.86 / 105 false
    positives.
- **Merges (AW-7, 2026-11-30).** Unit tests check that a merge equals
  one continuous identity to float precision, before and after the merge.
  Over ROS, synthetic messages (id 1 seen, lost 4 s, its return tracked as
  id 2 for 1.5 s, then `merged_track_ids=[2]` on id 1) gave
  node-vs-continuous-identity differences ≤ 3e-8 over 30 post-merge
  frames. The merge was logged once, although listed in every message.
  The full-chain script ran on all 11 clips (the four 2026-10 WhatsApp
  clips, whatsapp_1117_01-07), with and without `--no-awareness-merge`:
  - 11 merges in 7 clips; none in 1010a, 1117_04, 1117_06, 1117_07.
    Everything except the awareness fields is identical row for row, so
    gaze scoring is unchanged.
  - Where the young track had real evidence, the survivor gains it:
    1017 track 5 → 4 (27 frames) gives 0.865 vs 0.730 at the merge frame,
    up to +0.135 afterwards. 1010b 2 → 1: +0.029 at the merge, up to
    +0.100 later, because the young track's sighting restarts the 4 s
    hold. 1117_01 6 → 3: +0.055. 1117_02 6 → 4: +0.046.
  - Young tracks that only saw "not looking" lower the survivor slightly
    (1017 6 → 2: -0.002). That evidence is transferred too.
  - A chain (1117_02: 7 → 6 at frame 138, then 6 → 4 at frame 141) ends
    with all three tracks' evidence on 4.
  - 1-2-frame young tracks (5 of the 11) change ≤ 0.002.
  - The 1017 5 → 4 merge was checked by eye (frames 300/400/420): the same
    person leaves at the right edge and comes back. A false
    reconciliation merge would move another person's evidence along with
    the identity; awareness can't detect that and inherits the tracker's
    false-merge rate (human_tracking.md).
- **Iris weighting is untested on real footage.** The clip has only 11
  iris-sourced frames (tracks 1 and 4). All 10 that are labeled are labeled
  "looking", yet all 11 came out `sees_robot=False`: yaw alone puts them
  10-23° from the camera, and with pitch the 3D angle misses the iris
  branch's allowance (robot cone + `peripheral_buffer_deg`, 15-19° at their
  1.2-1.7 m), which doesn't get the head branch's 35° widening. Here they
  pull awareness toward 0 instead of 0.25, but the largest effect anywhere
  is -0.004 against treating them as head-only frames. Too few frames to
  tune on, but iris `sees_robot` looks strict on this footage, which
  matters to the gaze stage more than to this one. Update 2026-11-30: that
  strictness was the gaze stage reading MobileGaze's ray-relative angles
  as optical-frame ones. With the 3D angle fixed (`gaze.md`, "Empirical
  validation: 3D angle to the robot") all 11 read 3-7° from the robot and
  pass `sees_robot`; the clip now scores precision 0.855 / recall 0.905 /
  91 false positives.
- **Under ROS**: the node, started with
  `ros2 launch human_awareness human_awareness.launch.py` (yaml loaded,
  checked with `ros2 param get`), was fed the clip's export as
  `PersonDetectionArray` messages on `human_gaze/gazes`. Each track was
  published from its first to its last frame, `LOST_GALLERY` while not
  visible (118 such entries). Over all 2001 (frame, track) pairs the node's
  output matches the script's in-process values to 3e-8 (float32). A
  22.6 s jump back reset everything to 0.5 / 0 with the warning; an
  untracked detection passed through at 0.5 / 0. A second run checked the
  stamp handling:
  - a message 33 ms older than the newest got no reply, and the next
    in-order one carried on without a reset;
  - an 8 s jump back reset the state;
  - 31 unstamped messages, 1.05 s of `sees_robot`, took a new person from
    0.5 to 0.82, the same as stamped frames over that time.

## Not done yet

- **Availability, willingness, the trajectory/torso cues (gestures and
  reactions exist only as awareness evidence), the
  combined cooperation score (geometric mean, `min_confidence`,
  `score_on`/`score_off` hysteresis, `output_rate_hz`) and stage C's
  context modulation**: they need robot odometry or labeled environment
  data first.
- **No awareness ground truth.** The only labels are "looking right now"
  on one clip, so the shape of the curve (time constants, weights, the
  0.25 head-only floor) is reasoned and checked qualitatively, not fitted.
  A label for "has this person noticed the robot yet" (e.g. one marked
  moment per person) would allow an actual score.
- **Iris vs head weight** has no real-footage support either way (see
  "Empirical validation").
- **Gestures, reactions and the prior are checked only on synthetic
  input** (unit tests, one ROS smoke run). Their weights and thresholds
  are reasoned, not fitted; the reaction detector in particular needs
  real ground-plane distance noise and real odometry before its
  false-reaction rate is known. The camera's position offset from the
  robot's centre is ignored for reaction positions (`camera_yaw_deg` only).
- **Not run against a live camera or the full ROS chain** (perception →
  tracking → head pose → gaze → awareness), the same gap every other
  package notes. The node is verified on replayed real-clip cues; the
  upstream nodes on synthetic input or the video scripts.
