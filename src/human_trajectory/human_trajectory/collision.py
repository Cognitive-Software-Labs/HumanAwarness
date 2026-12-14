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
robot's way). Only computed where the person's position and velocity are
both known this frame; otherwise unknown, never "clear".

A false "on course" makes the robot cautious, a missed one doesn't, so the
margins lean toward flagging. This is separate from awareness: an
on-course person still gets the awareness decision downstream.
"""

import math
from dataclasses import dataclass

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
    person = np.asarray(person_xy, dtype=np.float64)
    velocity = np.asarray(person_velocity, dtype=np.float64)
    if float(np.linalg.norm(velocity)) < stop_speed_mps:
        velocity = np.zeros(2)  # standing: don't extrapolate filter noise
    times = np.arange(0.0, horizon_s + 1e-9, step_s)
    people = person[None, :] + times[:, None] * velocity[None, :]
    separation = np.linalg.norm(people - robot_positions(robot, times, path_speed_floor_mps), axis=1)
    i = int(np.argmin(separation))
    limit = clearance_m + max(0.0, person_std_m)
    in_path = False
    if robot.source == PATH and robot.path is not None and len(robot.path) >= 2:
        in_path = distance_to_path_ahead(person, robot) <= limit
    return CollisionEstimate(
        valid=True,
        on_course=bool(separation[i] <= limit),
        in_path=bool(in_path),
        min_separation_m=float(separation[i]),
        time_to_min_s=float(times[i]),
    )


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
