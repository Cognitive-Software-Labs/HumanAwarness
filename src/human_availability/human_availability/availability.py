"""Availability over time per track_id (requirement AV-1, and the weights
of AV-6): "can this person react right now?", 0 = fully occupied, 1 = free.

Every frame a person is observed, availability moves toward
`1 - sum(weights of the active factors)` (clipped to 0..1) with time
constant `tau_s` (~4 s, the design doc's `tau_availability_s`), and its
confidence builds over `confidence_time_s`. With no active factor it moves
toward `free_value`, not 1: only the phone factors (AV-2) exist so far, and
"no phone seen" is not "free" - a conversation, a carried load or a hurry
(AV-3..5) would not show yet.

A frame where the person can't be judged (LOST track, shoulders not seen)
is no evidence: the value drifts back toward 0.5 and the confidence fades,
both over `unknown_tau_s` - never toward "free".
"""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AvailabilityEstimate:
    value: float
    confidence: float
    factors: tuple[str, ...] = ()


@dataclass
class _State:
    value: float
    confidence: float
    t: float
    factors: tuple[str, ...] = ()


@dataclass
class AvailabilityAggregator:
    weights: dict = field(default_factory=dict)  # factor name -> how much it lowers availability
    tau_s: float = 4.0
    confidence_time_s: float = 2.0
    unknown_tau_s: float = 20.0
    init_value: float = 0.5
    free_value: float = 0.8

    def __post_init__(self):
        self._states: dict[int, _State] = {}

    def target(self, factors) -> float:
        if not factors:
            return self.free_value
        return min(1.0, max(0.0, 1.0 - sum(self.weights.get(f, 0.0) for f in factors)))

    def observe(self, track_id: int, t: float, factors: tuple[str, ...] | None) -> AvailabilityEstimate:
        """`factors` = the active factors when the person could be judged this
        frame (possibly empty), None when not."""
        state = self._states.get(track_id)
        if state is None:
            state = self._states[track_id] = _State(self.init_value, 0.0, t)
        dt = max(0.0, t - state.t)
        state.t = max(state.t, t)
        if factors is None:
            fade = 1.0 - math.exp(-dt / self.unknown_tau_s)
            state.value += (self.init_value - state.value) * fade
            state.confidence *= 1.0 - fade
            state.factors = ()
        else:
            state.value += (self.target(factors) - state.value) * (1.0 - math.exp(-dt / self.tau_s))
            state.confidence += (1.0 - state.confidence) * (1.0 - math.exp(-dt / self.confidence_time_s))
            state.factors = tuple(factors)
        return self.get(track_id)

    def get(self, track_id: int) -> AvailabilityEstimate:
        state = self._states.get(track_id)
        if state is None:
            return AvailabilityEstimate(self.init_value, 0.0)
        return AvailabilityEstimate(state.value, state.confidence, state.factors)

    def merge(self, young_id: int, survivor_id: int) -> bool:
        """A merged-away track's state replaces the survivor's when it is
        backed by more observation (the survivor is often the one that was
        just re-identified after a gap)."""
        young = self._states.pop(young_id, None)
        if young is None:
            return False
        survivor = self._states.get(survivor_id)
        if survivor is None or young.confidence > survivor.confidence:
            self._states[survivor_id] = young
        return True

    def prune(self, live_ids) -> None:
        for track_id in [t for t in self._states if t not in live_ids]:
            del self._states[track_id]

    def reset(self) -> None:
        self._states.clear()
