"""Movement reaction to the robot (requirement AW-12a): a person who slows
down or steps out of the robot's path while the robot is moving, close and
heading toward them has probably noticed it. Weak evidence, applied
retroactively from when the reaction started (`AwarenessAggregator.add_event`).
Pure Python, no ROS.

Each track keeps a short position history, built from `distance_m` +
`bearing_deg` in the robot's frame and moved into the odometry frame with
the robot's pose at the same header stamp (so the robot's own motion doesn't
look like the person moving). Times are header stamps only (AW-8).

Conservative by construction - a missed reaction only loses evidence, a
false one makes someone look aware:
- any frame without a position or without robot motion (LOST track, no
  distance, no odometry) clears that track's history: no bridging of gaps;
- so do a gap over `max_gap_s` and a change of distance method (switching
  e.g. ground-plane to shoulder-width estimates jumps the distance);
- the window must be fully covered, `min_samples_per_half` samples in each
  half, velocities are least-squares fits over each half;
- the robot must move during the whole second half, and at its start be
  within `max_distance_m` of the person and heading toward them;
- a slow-down needs a sustained walk before (`min_walk_speed_mps` over
  the first half and over each of its halves) and a large drop
  (`slow_down_ratio`), so a constant walker, a stander or one quick step
  never fires;
- a sidestep needs the person in the robot's path (`path_half_width_m`)
  and a lateral move away from it of `deviation_min_m` over the second
  half that wasn't already under way in the first (a pedestrian simply
  crossing the robot's path moves out of it at a constant rate);
- one reaction per episode: firing clears the history.

The reported onset is the start of the window's second half: up to half a
window before the change really happened, i.e. the evidence looks older
than it is (the hold behind it ends sooner), never newer.

Which distance methods are trusted is the caller's choice (awareness_node's
`reaction_distance_methods`): shoulder-width distance jumps when a person
turns, which would look like walking.
"""

import math
from collections import deque
from dataclasses import dataclass

from human_awareness.robot_motion import RobotMotion


@dataclass(frozen=True)
class _Sample:
    stamp_s: float
    x: float  # person position, odometry frame, m
    y: float
    motion: RobotMotion


@dataclass
class _Track:
    tag: str
    samples: deque


def person_in_odometry_frame(position_robot: tuple[float, float], motion: RobotMotion) -> tuple[float, float]:
    """A point in the robot's frame (x forward, y left) -> odometry frame."""
    c, s = math.cos(motion.yaw), math.sin(motion.yaw)
    px, py = position_robot
    return motion.x + c * px - s * py, motion.y + s * px + c * py


def _slope(times: list[float], values: list[float]) -> float:
    t_mean = sum(times) / len(times)
    v_mean = sum(values) / len(values)
    var = sum((t - t_mean) ** 2 for t in times)
    if var <= 0.0:
        return 0.0
    return sum((t - t_mean) * (v - v_mean) for t, v in zip(times, values)) / var


class ReactionDetector:
    def __init__(
        self,
        window_s: float = 2.0,
        min_samples_per_half: int = 4,
        max_gap_s: float = 0.5,
        max_distance_m: float = 3.0,
        robot_moving_speed_mps: float = 0.1,
        min_walk_speed_mps: float = 0.6,
        slow_down_ratio: float = 0.3,
        deviation_min_m: float = 0.3,
        path_half_width_m: float = 0.6,
    ):
        if window_s <= 0.0 or max_gap_s <= 0.0 or max_distance_m <= 0.0:
            raise ValueError("window_s, max_gap_s and max_distance_m must be > 0")
        if min_samples_per_half < 2:
            raise ValueError("min_samples_per_half must be >= 2 (a velocity needs two points)")
        if not 0.0 <= slow_down_ratio < 1.0:
            raise ValueError("slow_down_ratio must be in [0, 1)")
        self.window_s = window_s
        self.min_samples_per_half = min_samples_per_half
        self.max_gap_s = max_gap_s
        self.max_distance_m = max_distance_m
        self.robot_moving_speed_mps = robot_moving_speed_mps
        self.min_walk_speed_mps = min_walk_speed_mps
        self.slow_down_ratio = slow_down_ratio
        self.deviation_min_m = deviation_min_m
        self.path_half_width_m = path_half_width_m
        self._tracks: dict[int, _Track] = {}

    def update(
        self,
        track_id: int,
        stamp_s: float,
        position_robot: tuple[float, float] | None,
        motion: RobotMotion | None,
        tag: str = "",
    ) -> float | None:
        """Adds this frame's position of `track_id` (robot frame, or None if
        unknown) with the robot's motion at the same stamp (None if
        unknown); `tag` is the distance method behind the position. Returns
        the stamp the reaction started at if one is recognised this frame,
        else None."""
        if position_robot is None or motion is None:
            self._tracks.pop(track_id, None)
            return None
        track = self._tracks.get(track_id)
        if track is not None and track.samples:
            last = track.samples[-1].stamp_s
            if stamp_s <= last:
                return None  # same instant again, or out of order
            if stamp_s - last > self.max_gap_s or tag != track.tag:
                track = None
        if track is None:
            track = _Track(tag, deque())
            self._tracks[track_id] = track
        x, y = person_in_odometry_frame(position_robot, motion)
        samples = track.samples
        samples.append(_Sample(stamp_s, x, y, motion))
        while len(samples) >= 2 and samples[1].stamp_s <= stamp_s - self.window_s:
            samples.popleft()

        onset = self._detect(samples, stamp_s)
        if onset is not None:
            del self._tracks[track_id]
        return onset

    def _detect(self, samples: deque, now_s: float) -> float | None:
        if samples[0].stamp_s > now_s - self.window_s + 1e-9:
            return None  # window not covered yet
        mid_s = now_s - self.window_s / 2.0
        before = [s for s in samples if s.stamp_s < mid_s]
        after = [s for s in samples if s.stamp_s >= mid_s]
        if len(before) < self.min_samples_per_half or len(after) < self.min_samples_per_half:
            return None
        if any(s.motion.speed < self.robot_moving_speed_mps for s in after):
            return None
        start = after[0]
        robot = start.motion
        rel_x, rel_y = start.x - robot.x, start.y - robot.y
        if math.hypot(rel_x, rel_y) > self.max_distance_m:
            return None
        if robot.vx * rel_x + robot.vy * rel_y <= 0.0:
            return None  # robot not heading toward the person
        if self._slowed_down(before, after) or self._stepped_aside(before, after, robot):
            return start.stamp_s
        return None

    def _velocity(self, samples: list) -> tuple[float, float]:
        times = [s.stamp_s for s in samples]
        return _slope(times, [s.x for s in samples]), _slope(times, [s.y for s in samples])

    def _slowed_down(self, before: list, after: list) -> bool:
        speed_before = math.hypot(*self._velocity(before))
        speed_after = math.hypot(*self._velocity(after))
        if speed_before < self.min_walk_speed_mps or speed_after > self.slow_down_ratio * speed_before:
            return False
        # A sustained walk, not one quick step: each half of `before` on its own too.
        quarter_s = (before[0].stamp_s + after[0].stamp_s) / 2.0
        early = [s for s in before if s.stamp_s < quarter_s]
        late = [s for s in before if s.stamp_s >= quarter_s]
        return all(
            len(part) >= 2 and math.hypot(*self._velocity(part)) >= self.min_walk_speed_mps for part in (early, late)
        )

    def _stepped_aside(self, before: list, after: list, robot: RobotMotion) -> bool:
        ux, uy = robot.vx / robot.speed, robot.vy / robot.speed

        def lateral(s: _Sample) -> float:  # signed offset from the robot's line of travel
            return ux * (s.y - robot.y) - uy * (s.x - robot.x)

        if abs(lateral(after[0])) > self.path_half_width_m:
            return False  # wasn't in the robot's path
        lat_after = [lateral(s) for s in after]
        side = math.copysign(1.0, lat_after[-1]) if lat_after[-1] != 0.0 else 0.0
        half_s = self.window_s / 2.0
        away_before = side * _slope([s.stamp_s for s in before], [lateral(s) for s in before]) * half_s
        away_after = side * _slope([s.stamp_s for s in after], lat_after) * half_s
        return away_after >= self.deviation_min_m and away_before <= self.deviation_min_m / 2.0

    def prune(self, track_ids) -> None:
        keep = set(track_ids)
        for track_id in [t for t in self._tracks if t not in keep]:
            del self._tracks[track_id]

    def reset(self) -> None:
        self._tracks.clear()
