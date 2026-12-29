"""The design doc's "All cues -> fusion" adapter: PersonDetection (from
human_gaze) -> each awareness input (gaze cue, proximity prior, position for
the reaction detector, keypoints + angle for the gesture detector), plus how
a message's header stamp fits the stream before its cues are applied.

Every input needs a fresh observation of the person (an ACTIVE track with a
head pose and a phase-2 decision that ran); anything less is unknown - no
evidence - never a guess."""

import math

from human_awareness.awareness import GAZE_SOURCES, AwarenessCue
from human_awareness.robot_motion import RobotMotion

# human_tracking's `state` value for a track matched to a detection this frame.
# LOST_KALMAN/LOST_GALLERY tracks are still published, but with the keypoints
# of their last match, so a head pose computed for them describes a stale crop.
ACTIVE = "ACTIVE"

# `distance_method` when the phase-2 decision didn't run ("") or found no
# distance ("none"): `sees_robot` is then False without having been tested.
_NO_DECISION = ("", "none")

# A stamp more than this far behind the newest one means the source restarted
# (a looping bag, a reset simulation). Anything closer is a message delivered
# out of order.
RESTART_JUMP_S = 1.0

STAMP_ADVANCE = "advance"
STAMP_REORDERED = "reordered"
STAMP_RESTART = "restart"


def has_fresh_decision(det) -> bool:
    """ACTIVE, a valid head pose, and a phase-2 decision that ran."""
    return det.state == ACTIVE and det.head_pose_valid and det.distance_method not in _NO_DECISION


def _has_distance(det) -> bool:
    return has_fresh_decision(det) and det.distance_m > 0.0


def person_detection_to_cue(det) -> AwarenessCue | None:
    """`None` (unknown) unless this frame really looked at the person: ACTIVE,
    a valid head pose, and a phase-2 `sees_robot` decision that ran.
    `direct_contact` makes it a clear look; gaze_node already cleared that
    one if the eyes weren't readable or were averted."""
    if not has_fresh_decision(det) or det.gaze_source not in GAZE_SOURCES:
        return None
    return AwarenessCue(
        sees_robot=bool(det.sees_robot), source=det.gaze_source, clear=bool(det.sees_robot and det.direct_contact)
    )


def proximity_prior(det, motion: RobotMotion | None, max_distance_m: float, moving_speed_mps: float) -> bool:
    """AW-13: the robot is moving (odometry at this stamp says so) and the
    person is within `max_distance_m` of it, by a real distance estimate.
    False whenever any of that is unknown (no odometry, no distance)."""
    return (
        motion is not None
        and motion.speed >= moving_speed_mps
        and person_detection_to_cue(det) is not None
        and _has_distance(det)
        and det.distance_m < max_distance_m
    )


def person_position_robot(
    det, camera_yaw_deg: float = 0.0, distance_methods: tuple[str, ...] | None = None
) -> tuple[float, float] | None:
    """The person's ground position in the robot's frame (x forward, y left,
    m) from `distance_m` (person to robot) and `bearing_deg` (positive =
    image right), or None without a fresh distance, or one from a
    `distance_method` not in `distance_methods` (None = any).
    `camera_yaw_deg` is the camera's heading in the robot's frame (+ =
    turned left); the camera's small position offset from the robot's
    centre is ignored."""
    if not _has_distance(det):
        return None
    if distance_methods is not None and det.distance_method not in distance_methods:
        return None
    angle = math.radians(camera_yaw_deg - det.bearing_deg)
    return det.distance_m * math.cos(angle), det.distance_m * math.sin(angle)


def gesture_inputs(det) -> tuple[list[tuple[float, float, float]] | None, float | None]:
    """Keypoints (x, y, confidence) and `theta_to_robot_deg` for the gesture
    detector, or (None, None) without a fresh decision with a distance (the
    angle to the robot isn't known then)."""
    if not _has_distance(det):
        return None, None
    return [(kp.x, kp.y, kp.confidence) for kp in det.keypoints], float(det.theta_to_robot_deg)


def classify_stamp(stamp_s: float, newest_s: float | None, restart_jump_s: float = RESTART_JUMP_S) -> str:
    """Where a message stamped `stamp_s` falls in a stream whose newest stamp
    so far is `newest_s`: STAMP_ADVANCE (in order, or the same instant
    again), STAMP_REORDERED (slightly older: skip it, the newer state already
    covers that moment) or STAMP_RESTART (more than `restart_jump_s` older:
    the source restarted and the old state belongs to another timeline)."""
    if newest_s is None or stamp_s >= newest_s:
        return STAMP_ADVANCE
    if newest_s - stamp_s > restart_jump_s:
        return STAMP_RESTART
    return STAMP_REORDERED
