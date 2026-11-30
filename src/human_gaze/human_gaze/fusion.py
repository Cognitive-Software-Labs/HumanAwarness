"""Combines the gaze (iris) signal with B1's head pose into one
"facing the robot" direction, by source priority - "alege sursa dupa
ierarhie" per the design doc (docs/context/gaze.md): iris, when a confirmed
fixation passed every gate and is plausible against head pose; otherwise
head. "body" (a track's overall position/orientation with no head or iris
signal at all) is listed in the design doc too but isn't built anywhere in
this project yet, so it's not a fallback option here - see
docs/context/gaze.md.

The chosen yaw/pitch stay in the head's ray frame (`human_head_pose.
geometry`); `gaze_robot_deg` is their true 3D angle to the camera, and the
phase-2 decision rotates the same yaw/pitch into the camera frame to test
them against the robot's centre.
"""

from dataclasses import dataclass

from human_head_pose.geometry import angle_to_camera_deg, wrap_deg

SOURCE_IRIS = "iris"
SOURCE_HEAD = "head"


@dataclass
class FusedGaze:
    source: str
    yaw_deg: float  # ray-relative, of the chosen source
    pitch_deg: float
    gaze_robot_deg: float  # unsigned 3D angle between that direction and the head-to-camera direction


def plausible_against_head(iris_yaw_deg: float, head_yaw_deg: float, max_eye_head_deg: float) -> bool:
    """Design doc's `max_eye_head_deg` check: an iris reading that disagrees
    with the head's own facing direction by more than this is more likely a
    bad gaze estimate than a real extreme eye-only glance, and is discarded
    rather than trusted - "privire - cap peste asta -> privirea se arunca".
    Horizontal only: see docs/context/gaze.md for why pitch is left out."""
    return abs(wrap_deg(iris_yaw_deg - head_yaw_deg)) <= max_eye_head_deg


def fuse(
    head_yaw_deg: float,
    head_pitch_deg: float,
    iris_yaw_deg: float | None,
    iris_pitch_deg: float,
    iris_is_fixating: bool,
    max_eye_head_deg: float,
) -> FusedGaze:
    """`iris_yaw_deg`/`iris_pitch_deg` should already be the fixation-
    confirmed, One-Euro-filtered angles (`iris_yaw_deg` None if gating/
    fixation didn't clear this frame) - see human_gaze/gaze_pipeline.py for
    where those are applied before this is called. Falls back to head-only
    whenever iris isn't both fixating and plausible against head pose -
    never partially trusts a rejected iris reading."""
    if iris_yaw_deg is not None and iris_is_fixating and plausible_against_head(
        iris_yaw_deg, head_yaw_deg, max_eye_head_deg
    ):
        source, yaw_deg, pitch_deg = SOURCE_IRIS, iris_yaw_deg, iris_pitch_deg
    else:
        source, yaw_deg, pitch_deg = SOURCE_HEAD, head_yaw_deg, head_pitch_deg
    return FusedGaze(source, yaw_deg, pitch_deg, angle_to_camera_deg(yaw_deg, pitch_deg))
