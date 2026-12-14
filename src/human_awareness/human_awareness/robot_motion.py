"""Robot motion from odometry, looked up by header stamp (requirements
AW-12/AW-13, timing per AW-8). Pure Python: `awareness_node` feeds it from
an optional `nav_msgs/Odometry` topic. Nothing here is robot-specific: it
only uses the standard Odometry contract (pose in the odometry frame, twist
in the robot's own frame, `child_frame_id`).

No odometry, or none close enough in time to a frame's stamp, gives `None`:
robot motion unknown, so nothing that depends on it may count as evidence.
"""

import bisect
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotMotion:
    """The robot at one instant, in the odometry frame."""

    x: float  # position, m
    y: float
    yaw: float  # heading, rad
    vx: float  # linear velocity, m/s (odometry frame, not the robot's own)
    vy: float

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class OdometryBuffer:
    def __init__(self, max_age_s: float = 0.2, keep_s: float = 5.0):
        """`at(stamp)` answers only from samples within `max_age_s` of the
        stamp (interpolating between the two around it when both are);
        samples more than `keep_s` older than the newest are dropped."""
        if max_age_s <= 0.0 or keep_s <= 0.0:
            raise ValueError("max_age_s and keep_s must be > 0")
        self.max_age_s = max_age_s
        self.keep_s = keep_s
        self._stamps: list[float] = []
        self._samples: list[RobotMotion] = []

    def add(self, stamp_s: float, x: float, y: float, yaw: float, vx_robot: float, vy_robot: float) -> None:
        """One odometry sample: pose in the odometry frame, linear velocity
        in the robot's own frame (as nav_msgs/Odometry carries its twist)."""
        c, s = math.cos(yaw), math.sin(yaw)
        motion = RobotMotion(x, y, yaw, c * vx_robot - s * vy_robot, s * vx_robot + c * vy_robot)
        i = bisect.bisect_right(self._stamps, stamp_s)
        self._stamps.insert(i, stamp_s)
        self._samples.insert(i, motion)
        cutoff = self._stamps[-1] - self.keep_s
        drop = bisect.bisect_left(self._stamps, cutoff)
        if drop:
            del self._stamps[:drop]
            del self._samples[:drop]

    def at(self, stamp_s: float) -> RobotMotion | None:
        i = bisect.bisect_left(self._stamps, stamp_s)
        before = i - 1 if i > 0 else None
        after = i if i < len(self._stamps) else None
        if after is not None and self._stamps[after] == stamp_s:
            return self._samples[after]
        near = [j for j in (before, after) if j is not None and abs(self._stamps[j] - stamp_s) <= self.max_age_s]
        if not near:
            return None
        if len(near) == 1:
            return self._samples[near[0]]
        t0, t1 = self._stamps[before], self._stamps[after]
        a = (stamp_s - t0) / (t1 - t0)
        m0, m1 = self._samples[before], self._samples[after]
        return RobotMotion(
            m0.x + a * (m1.x - m0.x),
            m0.y + a * (m1.y - m0.y),
            _wrap(m0.yaw + a * _wrap(m1.yaw - m0.yaw)),
            m0.vx + a * (m1.vx - m0.vx),
            m0.vy + a * (m1.vy - m0.vy),
        )

    def clear(self) -> None:
        self._stamps.clear()
        self._samples.clear()

    def __len__(self) -> int:
        return len(self._stamps)
