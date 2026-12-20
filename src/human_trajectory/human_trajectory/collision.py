"""Collision course with the robot (requirement G4).

Each person's filtered position and velocity is extrapolated over
`horizon_s` and compared, moment by moment, with where the robot will be:
- `path`: along its planned path (nav_msgs/Path, e.g. Nav2's /plan), from
  the point on it nearest the robot, at the robot's current speed (never
  below `path_speed_floor_mps`: a robot that has a plan but is standing
  still is about to move);
- `velocity`: no fresh plan - the robot's own velocity from tf,
  extrapolated in a straight line;
- `static`: no tf at all (static rig) - the robot stays where it is.

`on_course` = the predicted separation drops below `clearance_m` (robot
radius + person radius + margin) plus the person's position uncertainty at
any moment within the horizon. `in_path` = the person is inside the plan's
corridor ahead of the robot right now, whatever the timing (standing in the
robot's way) - it needs only the person's position. `on_course` also needs
their velocity: until it is known (a track's first second, or a velocity
rejected as implausible) the person is checked as if standing, and only a
hit counts - "on course" already as they stand; a miss stays unknown, never
"clear", since a walking person could still be on course.

`CourseHysteresis` steadies the per-frame flag per track_id: raised once it
has held for `raise_s` (at once if the contact is `imminent_s` away),
cleared once it has been clear for `clear_s`.

A false "on course" makes the robot cautious, a missed one doesn't, so the
margins lean toward flagging. This is separate from awareness: an
on-course person still gets the awareness decision downstream.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

PATH = "path"
VELOCITY = "velocity"
STATIC = "static"


@dataclass(frozen=True)
class RobotMotion:
    position: np.ndarray  # (2,) in the world frame
    velocity: np.ndarray  # (2,) m/s
    path: np.ndarray | None = None  # (N, 2) planned path in the world frame
    source: str = STATIC


@dataclass(frozen=True)
class CollisionEstimate:
    valid: bool = False
    on_course: bool = False
    in_path: bool = False
    min_separation_m: float = math.nan
    time_to_min_s: float = math.nan


UNKNOWN = CollisionEstimate()


def _segments(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seg = np.diff(path, axis=0)
    length = np.linalg.norm(seg, axis=1)
    return seg, np.concatenate(([0.0], np.cumsum(length)))


def project_onto_path(point: np.ndarray, path: np.ndarray) -> tuple[float, float]:
    """(arc length along `path` of the point on it nearest `point`, distance
    to it)."""
    seg, cum = _segments(path)
    best = (0.0, float(np.linalg.norm(point - path[0])))
    for i, (a, d) in enumerate(zip(path[:-1], seg)):
        dd = float(d @ d)
        u = 0.0 if dd < 1e-12 else min(1.0, max(0.0, float((point - a) @ d) / dd))
        dist = float(np.linalg.norm(point - (a + u * d)))
        if dist < best[1]:
            best = (cum[i] + u * math.sqrt(dd), dist)
    return best


def point_at(path: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points at arc lengths `s` (clamped to the path's ends)."""
    _, cum = _segments(path)
    s = np.clip(s, 0.0, cum[-1])
    return np.column_stack([np.interp(s, cum, path[:, k]) for k in range(2)])


def robot_positions(robot: RobotMotion, times: np.ndarray, path_speed_floor_mps: float) -> np.ndarray:
    if robot.source == PATH and robot.path is not None and len(robot.path) >= 2:
        s0, _ = project_onto_path(robot.position, robot.path)
        speed = max(float(np.linalg.norm(robot.velocity)), path_speed_floor_mps)
        return point_at(robot.path, s0 + speed * times)
    return robot.position[None, :] + times[:, None] * robot.velocity[None, :]


def distance_to_path_ahead(point: np.ndarray, robot: RobotMotion) -> float:
    """Distance from `point` to the part of the plan still ahead of the robot."""
    s0, _ = project_onto_path(robot.position, robot.path)
    _, cum = _segments(robot.path)
    ahead = np.vstack([point_at(robot.path, np.array([s0])), robot.path[cum > s0]])
    if len(ahead) < 2:
        return float(np.linalg.norm(point - ahead[0]))
    return project_onto_path(point, ahead)[1]


def assess(
    person_xy,
    person_velocity,
    person_std_m: float,
    robot: RobotMotion,
    horizon_s: float = 5.0,
    step_s: float = 0.1,
    clearance_m: float = 0.75,
    stop_speed_mps: float = 0.15,
    path_speed_floor_mps: float = 0.3,
) -> CollisionEstimate:
    """`person_velocity` None = not known yet: `in_path` is still decided,
    `on_course` only if the person would be hit standing where they are
    (otherwise the result is unknown, `valid` False)."""
    person = np.asarray(person_xy, dtype=np.float64)
    limit = clearance_m + max(0.0, person_std_m)
    in_path = False
    if robot.source == PATH and robot.path is not None and len(robot.path) >= 2:
        in_path = distance_to_path_ahead(person, robot) <= limit
    velocity_known = person_velocity is not None
    velocity = np.asarray(person_velocity if velocity_known else (0.0, 0.0), dtype=np.float64)
    if float(np.linalg.norm(velocity)) < stop_speed_mps:
        velocity = np.zeros(2)  # standing: don't extrapolate filter noise
    times = np.arange(0.0, horizon_s + 1e-9, step_s)
    people = person[None, :] + times[:, None] * velocity[None, :]
    separation = np.linalg.norm(people - robot_positions(robot, times, path_speed_floor_mps), axis=1)
    i = int(np.argmin(separation))
    on_course = bool(separation[i] <= limit)
    if not velocity_known and not on_course:
        return CollisionEstimate(in_path=bool(in_path))
    return CollisionEstimate(
        valid=True,
        on_course=on_course,
        in_path=bool(in_path),
        min_separation_m=float(separation[i]),
        time_to_min_s=float(times[i]),
    )


def assess_estimate(estimate, robot: RobotMotion | None, **kwargs) -> CollisionEstimate:
    """`assess` for a trajectory.TrajectoryEstimate: unknown without a
    position (or robot motion); extrapolated only when the person is
    "moving" (speed clears the noise, not seated); a known but non-moving
    velocity is standing; an unknown velocity is passed on as unknown."""
    if robot is None or not estimate.position_valid:
        return UNKNOWN
    if not estimate.velocity_valid:
        velocity = None
    elif estimate.moving:
        velocity = (estimate.vx, estimate.vy)
    else:
        velocity = (0.0, 0.0)
    return assess((estimate.x, estimate.y), velocity, estimate.std_m, robot, **kwargs)


@dataclass
class _CourseState:
    flagged: bool = False
    since_s: float | None = None  # when the raw flag started disagreeing with `flagged`
    last_s: float = 0.0  # last frame with a known (valid) estimate


class CourseHysteresis:
    """Per-track_id persistence for `on_course`: the raw per-frame flag
    flickers on noise (a seated person's shifting legs read as a few frames
    of slow walking), so it is raised only after it has held for `raise_s`
    and cleared only after it has been clear for `clear_s`. A predicted
    contact within `imminent_s` raises it at once, so the delay only ever
    applies to a contact further away than that: a delayed raise still
    comes at least `imminent_s - raise_s` (defaults: 2.5 - 0.3 = 2.2 s)
    before the predicted contact, well over a robot's reaction-and-stop
    time. Unknown frames (valid False) neither raise nor clear it and
    pass through as unknown; after `max_gap_s` of them the track starts
    over unflagged. `min_separation_m` / `time_to_min_s` are always the
    frame's own."""

    def __init__(self, raise_s: float = 0.3, clear_s: float = 0.5, imminent_s: float = 2.5, max_gap_s: float = 1.0):
        self.raise_s = raise_s
        self.clear_s = clear_s
        self.imminent_s = imminent_s
        self.max_gap_s = max_gap_s
        self._tracks: dict[int, _CourseState] = {}

    def update(self, track_id: int, t: float, estimate: CollisionEstimate) -> CollisionEstimate:
        if not estimate.valid:
            return estimate
        state = self._tracks.get(track_id)
        if state is None or t - state.last_s > self.max_gap_s:
            state = self._tracks[track_id] = _CourseState()
        state.last_s = t
        if estimate.on_course == state.flagged:
            state.since_s = None
            return estimate
        if state.since_s is None:
            state.since_s = t
        held = t - state.since_s + 1e-9
        if estimate.on_course and (held >= self.raise_s or estimate.time_to_min_s <= self.imminent_s):
            state.flagged, state.since_s = True, None
        elif not estimate.on_course and held >= self.clear_s:
            state.flagged, state.since_s = False, None
        return replace(estimate, on_course=state.flagged)

    def merge(self, young_id: int, survivor_id: int) -> None:
        """Same person under two IDs: the survivor stays flagged if either is."""
        young = self._tracks.pop(young_id, None)
        survivor = self._tracks.get(survivor_id)
        if young is not None and (survivor is None or (young.flagged and not survivor.flagged)):
            self._tracks[survivor_id] = young

    def prune(self, live_ids: set[int]) -> None:
        for track_id in [i for i in self._tracks if i not in live_ids]:
            del self._tracks[track_id]

    def reset(self) -> None:
        self._tracks.clear()


class RobotVelocity:
    """Robot velocity from its successive positions (tf): displacement over
    the last `window_s`; zero until half a window of samples exists."""

    def __init__(self, window_s: float = 0.5):
        self.window_s = window_s
        self._samples: list[tuple[float, np.ndarray]] = []

    def reset(self) -> None:
        self._samples.clear()

    def update(self, t: float, position: np.ndarray) -> np.ndarray:
        self._samples.append((t, np.asarray(position, dtype=np.float64)))
        self._samples = [(ts, p) for ts, p in self._samples if t - ts <= self.window_s + 1e-9]
        t0, p0 = self._samples[0]
        if t - t0 < 0.5 * self.window_s:
            return np.zeros(2)
        return (self._samples[-1][1] - p0) / (t - t0)
