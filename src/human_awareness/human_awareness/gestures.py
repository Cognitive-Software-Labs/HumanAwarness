"""Explicit gesture toward the robot (requirement AW-12b): a raised hand (a
raised palm, a wave) from the COCO-17 keypoints, while the person roughly
faces the robot, held for `min_frames` consecutive frames. Strong evidence
(`AwarenessAggregator.add_event`). Pure Python, no ROS.

Conservative - waving at someone else, scratching one's head or holding a
phone must not make a person look aware of the robot:
- the person must face the robot on every frame of the run
  (`theta_to_robot_deg` <= `max_theta_deg`); no angle (no head pose, no
  distance) means no gesture;
- nose, both shoulders and that arm's shoulder, elbow and wrist must all be
  confident; sizes are in shoulder widths, so the test is scale-free;
- the wrist must be clearly above the shoulder (`min_raise_sw`) and above
  the elbow (forearm up), and away from the face (`head_clearance_sw`), so
  a hand at the ear (phone), on the face or in the hair doesn't count;
- frames must be consecutive (no gap over `max_gap_s`, any frame without
  the gesture restarts the count), and a run counts once however long the
  hand stays up.

A wave is a raised hand that also moves sideways; the raised hand alone is
enough here, so both count without tracking the oscillation.
"""

import math
from dataclasses import dataclass

# COCO-17 indices (PersonDetection.keypoints order).
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
_ARMS = ((LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST))

Keypoint = tuple[float, float, float]  # x, y (image pixels, y down), confidence


def raised_hand(
    keypoints: list[Keypoint],
    min_conf: float = 0.5,
    min_raise_sw: float = 0.3,
    head_clearance_sw: float = 0.7,
    min_shoulder_px: float = 8.0,
) -> bool:
    """Whether either hand is raised in a gesture-like pose this frame (see
    the module docstring for the rules)."""
    if len(keypoints) < 17:
        return False
    nose, ls, rs = keypoints[NOSE], keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]
    if min(nose[2], ls[2], rs[2]) < min_conf:
        return False
    shoulder_w = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
    if shoulder_w < min_shoulder_px:
        return False
    for s_i, e_i, w_i in _ARMS:
        shoulder, elbow, wrist = keypoints[s_i], keypoints[e_i], keypoints[w_i]
        if min(shoulder[2], elbow[2], wrist[2]) < min_conf:
            continue
        if wrist[1] > shoulder[1] - min_raise_sw * shoulder_w:
            continue  # not clearly above the shoulder
        if wrist[1] >= elbow[1]:
            continue  # forearm not pointing up
        if math.hypot(wrist[0] - nose[0], wrist[1] - nose[1]) < head_clearance_sw * shoulder_w:
            continue  # at the face: phone, scratching, hair
        return True
    return False


@dataclass
class _Run:
    start_s: float
    last_s: float
    frames: int
    fired: bool = False


class GestureDetector:
    def __init__(
        self,
        min_frames: int = 3,
        max_gap_s: float = 0.5,
        max_theta_deg: float = 45.0,
        min_conf: float = 0.5,
        min_raise_sw: float = 0.3,
        head_clearance_sw: float = 0.7,
    ):
        if min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        if max_gap_s <= 0.0:
            raise ValueError("max_gap_s must be > 0")
        self.min_frames = min_frames
        self.max_gap_s = max_gap_s
        self.max_theta_deg = max_theta_deg
        self.min_conf = min_conf
        self.min_raise_sw = min_raise_sw
        self.head_clearance_sw = head_clearance_sw
        self._runs: dict[int, _Run] = {}

    def update(
        self, track_id: int, stamp_s: float, keypoints: list[Keypoint] | None, theta_to_robot_deg: float | None
    ) -> float | None:
        """One frame of `track_id`: its keypoints and angle to the robot,
        either None if not available this frame. On the frame a run reaches
        `min_frames`, returns the stamp of the run's first frame; else None."""
        run = self._runs.get(track_id)
        if run is not None and stamp_s <= run.last_s:
            return None  # same instant again, or out of order
        gesture = (
            keypoints is not None
            and theta_to_robot_deg is not None
            and theta_to_robot_deg <= self.max_theta_deg
            and raised_hand(keypoints, self.min_conf, self.min_raise_sw, self.head_clearance_sw)
        )
        if not gesture:
            self._runs.pop(track_id, None)
            return None
        if run is None or stamp_s - run.last_s > self.max_gap_s:
            run = _Run(stamp_s, stamp_s, 0)
            self._runs[track_id] = run
        run.frames += 1
        run.last_s = stamp_s
        if run.frames >= self.min_frames and not run.fired:
            run.fired = True
            return run.start_s
        return None

    def prune(self, track_ids) -> None:
        keep = set(track_ids)
        for track_id in [t for t in self._runs if t not in keep]:
            del self._runs[track_id]

    def reset(self) -> None:
        self._runs.clear()
