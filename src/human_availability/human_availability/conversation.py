"""Being in a conversation (requirement AV-4): "member of a group
(F-formation) with mutual facing within `group_facing_deg`".

Unlike the phone and carry cues this looks at everyone in a message at
once. Two people are engaged when they are close (`group_max_distance_m`)
and each faces the other within `group_facing_deg`. In a group of three or
more standing in a circle, each member faces the circle's centre, and that
puts every neighbour within 30-45° of their facing direction, so pairs are
enough to find the group (two people side by side in a wider circle don't
pair up with each other, but each does with someone across).

Where things are, in the robot's ground frame (x forward, y left), the
same way human_awareness places people for its reaction detector:
- position from `distance_m` (person to robot) along `bearing_deg`
  (+ = image right), turned by `camera_yaw_deg`; the camera's small offset
  from the robot's centre is ignored;
- facing direction from the head yaw, which human_head_pose gives relative
  to the camera-to-head ray (0 = facing the camera, + = turned toward image
  left): the direction back to the camera, turned by the yaw.

Head direction stands in for body orientation: in a conversation people
turn their heads to the speaker, so the head is the stronger cue.

Not counted: people walking side by side while talking (they face the way
they walk, not each other). That is left out on purpose: from a single
camera, walking together and talking can't be told from walking together.
"""

import math
from dataclasses import dataclass

from human_availability.phone import CueTimer

IN_CONVERSATION = "in_conversation"


@dataclass(frozen=True)
class ConversationParams:
    group_max_distance_m: float = 2.0  # Hall's close social distance (1.2-2.1 m) covers conversations
    group_facing_deg: float = 60.0  # each faces the other within this (design doc parameter)
    conversation_min_s: float = 2.0  # mutual facing held this long (not two people passing)
    max_gap_s: float = 1.0  # glancing away for up to this long keeps the conversation going
    camera_yaw_deg: float = 0.0  # camera heading in the robot frame (+ = turned left)


@dataclass(frozen=True)
class Person:
    x: float  # m, robot frame
    y: float
    facing_rad: float  # direction the head faces, robot frame, counter-clockwise from +x


def person_from_view(distance_m: float, bearing_deg: float, head_yaw_deg: float,
                     camera_yaw_deg: float = 0.0) -> Person:
    """Ground position and facing direction from what the camera sees."""
    angle = math.radians(camera_yaw_deg - bearing_deg)  # azimuth of the camera-to-person ray
    facing = angle + math.pi - math.radians(head_yaw_deg)  # back along the ray, then turned by the yaw
    return Person(distance_m * math.cos(angle), distance_m * math.sin(angle), facing)


def _angle_between(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def faces(a: Person, b: Person, max_deg: float) -> bool:
    toward_b = math.atan2(b.y - a.y, b.x - a.x)
    return math.degrees(_angle_between(a.facing_rad, toward_b)) <= max_deg


def engaged(a: Person, b: Person, params: ConversationParams = ConversationParams()) -> bool:
    if math.hypot(b.x - a.x, b.y - a.y) > params.group_max_distance_m:
        return False
    return faces(a, b, params.group_facing_deg) and faces(b, a, params.group_facing_deg)


def conversation_frame(people: dict, params: ConversationParams = ConversationParams()) -> dict:
    """track_id -> True (mutually facing someone close), False (judged, no
    one), None (no position or head pose). `people` maps track_id ->
    Person or None."""
    known = {tid: p for tid, p in people.items() if p is not None}
    out = {tid: None for tid in people}
    for tid, p in known.items():
        out[tid] = any(engaged(p, q, params) for other, q in known.items() if other != tid)
    return out


class ConversationDetector:
    """Per track_id: whether `in_conversation` is active at a frame."""

    def __init__(self, params: ConversationParams = ConversationParams()):
        self.params = params
        self._timers: dict[int, CueTimer] = {}

    def update(self, t: float, people: dict) -> dict:
        """track_id -> factors tuple, for every track_id in `people`."""
        cues = conversation_frame(people, self.params)
        out = {}
        for tid, cue in cues.items():
            timer = self._timers.setdefault(tid, CueTimer(self.params.conversation_min_s, self.params.max_gap_s))
            out[tid] = (IN_CONVERSATION,) if timer.update(t, cue) else ()
        return out

    def merge(self, young_id: int, survivor_id: int) -> None:
        young = self._timers.pop(young_id, None)
        if young is not None and survivor_id not in self._timers:
            self._timers[survivor_id] = young

    def prune(self, live_ids) -> None:
        for track_id in [t for t in self._timers if t not in live_ids]:
            del self._timers[track_id]

    def reset(self) -> None:
        self._timers.clear()
