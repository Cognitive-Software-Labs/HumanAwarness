"""Hurry from walking speed (requirement AV-5): "speed well above the
walking norm for the place type for more than 2 s".

The speed is human_trajectory's: a least-squares slope over its window,
with its own standard error (`velocity_std_mps`), and already unknown
(velocity_valid False) above 3 m/s or before a 1 s window. Monocular
range noise can fake speed, so a frame counts as hurrying only when the
speed clears the threshold by `std_margin` standard errors: the lower
bound must be above it, not just the estimate.

The walking norm should come from the place type (a corridor vs. a
hospital ward vs. a station), which the environment stage C will provide.
Until then there is one `walking_norm_mps`, and `hurry_threshold_mps`
takes an optional place type that looks up `place_walking_norms`, so the
lookup plugs in without changing the cue.

Gait (stride length, cadence from the ankles) was left out: from a
pitched, wide-angle camera the ankles are often cut off or occluded, and
speed already carries the signal.
"""

from dataclasses import dataclass, field

from human_availability.phone import CueTimer

IN_HURRY = "in_hurry"


@dataclass(frozen=True)
class HurryParams:
    walking_norm_mps: float = 1.3  # typical indoor walking speed (about 1.2-1.4 m/s)
    hurry_ratio: float = 1.4  # hurry = at least this many times the norm (1.82 m/s at 1.3)
    std_margin: float = 2.0  # the speed must clear the threshold by this many standard errors
    hurry_min_s: float = 2.0  # held this long (the requirement's "more than 2 s")
    max_gap_s: float = 0.5
    place_walking_norms: dict = field(default_factory=dict)  # place type -> norm, once stage C exists


def hurry_threshold_mps(params: HurryParams, place_type: str | None = None) -> float:
    norm = params.place_walking_norms.get(place_type, params.walking_norm_mps) if place_type else params.walking_norm_mps
    return params.hurry_ratio * norm


def hurry_frame(
    speed_mps: float | None, speed_std_mps: float | None, params: HurryParams = HurryParams(),
    place_type: str | None = None,
) -> bool | None:
    """True when even the speed's lower bound is a hurry, False when the
    speed is known and isn't, None when there is no valid speed."""
    if speed_mps is None:
        return None
    std = speed_std_mps if speed_std_mps is not None and speed_std_mps >= 0.0 else 0.0
    return speed_mps - params.std_margin * std >= hurry_threshold_mps(params, place_type)


class HurryDetector:
    """Per track_id: whether `in_hurry` is active at a frame."""

    def __init__(self, params: HurryParams = HurryParams()):
        self.params = params
        self._timers: dict[int, CueTimer] = {}

    def update(self, track_id: int, t: float, speed_mps: float | None, speed_std_mps: float | None,
               place_type: str | None = None) -> tuple[str, ...]:
        timer = self._timers.setdefault(track_id, CueTimer(self.params.hurry_min_s, self.params.max_gap_s))
        active = timer.update(t, hurry_frame(speed_mps, speed_std_mps, self.params, place_type))
        return (IN_HURRY,) if active else ()

    def merge(self, young_id: int, survivor_id: int) -> None:
        young = self._timers.pop(young_id, None)
        if young is not None and survivor_id not in self._timers:
            self._timers[survivor_id] = young

    def prune(self, live_ids) -> None:
        for track_id in [t for t in self._timers if t not in live_ids]:
            del self._timers[track_id]

    def reset(self) -> None:
        self._timers.clear()
