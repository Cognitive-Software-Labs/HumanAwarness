"""Seated or standing, from one frame's COCO-17 leg keypoints (requirement
G2's "moving", docs/context/trajectory.md).

A seated person's floor point comes from their ankles, and ankles move
while they sit (legs crossed, stretched, tucked under the chair): on the
R1 footage that read as slow walking - the two people seated throughout
run 122231 had 135 heading frames and 13 collision-flag frames, 1 and 0
with this gate. A seated person is not walking, so
`TrajectoryTracker` doesn't call them "moving" (no heading, not
extrapolated by the collision check) while their recent frames say seated.

Two cues, from data (R1 runs 122231 / 122749; walkers vs. the seated
people; camera tilt 25 deg, the R1 head's):
- thigh / shank: the hip -> knee vertical extent over the knee -> ankle
  one, both as differences of tan(elevation) of the viewing rays in the
  ground frame, the lower of the two legs. Standing, thigh and shank are
  about equally long and both vertical: walkers 0.90-1.36 (1st-99th
  percentile). Seated, the thigh is about level: 0.06-0.45 (5th-95th),
  and it stays apart for a tilt error of +-25 deg (walkers >= 0.87).
- knee bend: the image angle between thigh (hip -> knee) and shank (knee
  -> ankle), the more bent leg. Walkers: 95% under 20 deg, never over 36.
  Seated: median 50-100 deg. Catches someone seated whose thigh points
  down in the image (legs spread toward a close camera).

Seated evidence: either cue says seated. Standing evidence: both say
standing. Otherwise (legs not visible, in between) unknown. Kneeling or
crouching reads as seated (not walking either); climbing stairs bends one
knee for part of each step - the tracker needs most of a window seated.
"""

import math
from dataclasses import dataclass

import numpy as np

from human_head_pose.camera_model import CameraIntrinsics

SEATED = "seated"
STANDING = "standing"
UNKNOWN = ""

_LEGS = ((11, 13, 15), (12, 14, 16))  # hip, knee, ankle


@dataclass(frozen=True)
class PostureParams:
    seated_thigh_shank_ratio: float = 0.6
    standing_thigh_shank_ratio: float = 0.8
    seated_knee_bend_deg: float = 45.0
    standing_knee_bend_deg: float = 25.0
    min_keypoint_conf: float = 0.3


def knee_bend_deg(keypoints, min_conf: float) -> float | None:
    """The more bent leg's image angle between thigh and shank (0 = straight)."""
    bends = []
    for hip, knee, ankle in _LEGS:
        if min(keypoints[i][2] for i in (hip, knee, ankle)) < min_conf:
            continue
        thigh = np.subtract(keypoints[knee][:2], keypoints[hip][:2])
        shank = np.subtract(keypoints[ankle][:2], keypoints[knee][:2])
        norm = float(np.linalg.norm(thigh) * np.linalg.norm(shank))
        if norm > 0.0:
            bends.append(math.degrees(math.acos(min(1.0, max(-1.0, float(thigh @ shank) / norm)))))
    return max(bends) if bends else None


def thigh_shank_ratio(keypoints, intrinsics: CameraIntrinsics, camera_rotation: np.ndarray, min_conf: float) -> float | None:
    """The lower over both legs of (hip -> knee) / (knee -> ankle) vertical
    extent, from tan(elevation) of the viewing rays in the ground frame
    (`camera_rotation`: camera optical frame -> ground frame). Thigh and
    shank are at about the same distance, so the range cancels."""
    ratios = []
    for leg in _LEGS:
        if min(keypoints[i][2] for i in leg) < min_conf:
            continue
        rays = intrinsics.rays([keypoints[i][:2] for i in leg]) @ np.asarray(camera_rotation).T
        horizontal = np.hypot(rays[:, 0], rays[:, 1])
        if not np.all(np.isfinite(rays)) or np.any(horizontal < 1e-6):
            continue
        hip, knee, ankle = rays[:, 2] / horizontal
        if knee - ankle > 1e-3:
            ratios.append(float((hip - knee) / (knee - ankle)))
    return min(ratios) if ratios else None


def leg_evidence(keypoints, intrinsics: CameraIntrinsics, camera_rotation: np.ndarray, params: PostureParams) -> str:
    """SEATED, STANDING or UNKNOWN for one frame's COCO-17 (u, v, conf)."""
    keypoints = list(keypoints)
    if len(keypoints) < 17:
        return UNKNOWN
    bend = knee_bend_deg(keypoints, params.min_keypoint_conf)
    ratio = thigh_shank_ratio(keypoints, intrinsics, camera_rotation, params.min_keypoint_conf)
    if (bend is not None and bend >= params.seated_knee_bend_deg) or (
        ratio is not None and ratio < params.seated_thigh_shank_ratio
    ):
        return SEATED
    if bend is not None and bend < params.standing_knee_bend_deg and ratio is not None and (
        ratio >= params.standing_thigh_shank_ratio
    ):
        return STANDING
    return UNKNOWN
