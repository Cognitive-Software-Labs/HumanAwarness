"""Per-person awareness over time ("knows the robot is there"): the first
dimension of the design doc's stage D, per-ID aggregation
(docs/context/awareness.md). Pure Python, no ROS: `awareness_node` feeds it
from human_gaze's PersonDetectionArray, the video test script straight from
`GazeTrackResult`.

Each track_id has a value and a confidence, both in [0, 1], moved by
whichever cue holds over each stretch of time:

- sees the robot (`sees_robot`, weight w from the gaze source): value
  rises toward 1 with time constant `rise_time_s / w`;
- for `forget_delay_s` after the last moment it saw the robot, the value
  doesn't fall at all (a just-seen object is held in visual working memory
  for a few seconds before forgetting starts), whatever the cue;
- after that, in view but doesn't see it: value relaxes with `tau_s` toward
  `(1 - w) * init_value`, which is 0 for an iris reading and only part of
  the way down for head pose, since head pose can't see the eyes;
- no usable cue (not detected, LOST_*, no head pose, or the last cue is
  older than `cue_max_age_s`): value relaxes with `tau_s` back toward
  `init_value` ("don't know"), never toward 0;
- confidence rises toward 1 with time constant `confidence_time_s / w`
  while a cue holds, and decays with `tau_s` while none does.

A cue holds from its stamp until a newer one replaces it or it is
`cue_max_age_s` old, the design doc's "last value" cache: a detection gap of
a frame or two doesn't break a run of evidence, a long one doesn't stretch
it. Every step is the exact solution for constant evidence over its
interval, so the result doesn't depend on the frame rate or on how often
`observe` is called.

When the tracker folds a short-lived track into an older identity (it was
the same person all along), `merge` replays the young track's recent
observations onto the older one from where they diverged, so the result is
what one continuous identity would have given: the young track's evidence
is transferred, not lost.
"""

import math
from collections import deque
from dataclasses import dataclass, replace

# human_gaze's `gaze_source` values (PersonDetection.msg): which signal produced `sees_robot`.
SOURCE_IRIS = "iris"
SOURCE_HEAD = "head"


@dataclass(frozen=True)
class AwarenessCue:
    """One frame's gaze decision for one person."""

    sees_robot: bool
    source: str  # SOURCE_IRIS or SOURCE_HEAD


@dataclass(frozen=True)
class AwarenessEstimate:
    value: float  # 0..1, "knows the robot is there"; init_value (0.5) = don't know
    confidence: float  # 0..1, how much recent observation backs `value`; 0 = none


@dataclass
class _TrackState:
    value: float
    confidence: float
    stamp_s: float
    cue: AwarenessCue | None = None
    cue_stamp_s: float = 0.0
    last_sighting_s: float | None = None  # end of the latest stretch with a held sees_robot cue


@dataclass(frozen=True)
class _Observation:
    stamp_s: float
    cue: AwarenessCue | None
    state_after: _TrackState  # copy of the state right after this observation


class AwarenessAggregator:
    def __init__(
        self,
        tau_s: float = 20.0,
        forget_delay_s: float = 4.0,
        cue_max_age_s: float = 0.5,
        rise_time_s: float = 0.5,
        confidence_time_s: float = 2.0,
        weight_iris: float = 1.0,
        weight_head: float = 0.5,
        init_value: float = 0.5,
        merge_history_s: float = 5.0,
    ):
        """`tau_s`, `cue_max_age_s` and `init_value` are the design doc's
        `tau_awareness_s`, `cue_max_age_s` and `init_value`; `weight_*` stand
        in for its `fusion_weights` file. `forget_delay_s`, `rise_time_s` and
        `confidence_time_s` are new here (docs/context/awareness.md).
        `merge_history_s` is how far back each track's observations are kept
        for `merge`; it must cover the longest a young track can live before
        the tracker merges it (`reconcile_window_s` plus confirmation)."""
        for name, v in (
            ("tau_s", tau_s),
            ("cue_max_age_s", cue_max_age_s),
            ("rise_time_s", rise_time_s),
            ("confidence_time_s", confidence_time_s),
            ("merge_history_s", merge_history_s),
        ):
            if v <= 0.0:
                raise ValueError(f"{name} must be > 0, got {v}")
        if forget_delay_s < 0.0:
            raise ValueError(f"forget_delay_s must be >= 0, got {forget_delay_s}")
        for name, w in (("weight_iris", weight_iris), ("weight_head", weight_head)):
            if not 0.0 < w <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {w}")
        if not 0.0 <= init_value <= 1.0:
            raise ValueError(f"init_value must be in [0, 1], got {init_value}")
        self.tau_s = tau_s
        self.forget_delay_s = forget_delay_s
        self.cue_max_age_s = cue_max_age_s
        self.rise_time_s = rise_time_s
        self.confidence_time_s = confidence_time_s
        self.init_value = init_value
        self.merge_history_s = merge_history_s
        self._weights = {SOURCE_IRIS: weight_iris, SOURCE_HEAD: weight_head}
        self._states: dict[int, _TrackState] = {}
        self._history: dict[int, deque[_Observation]] = {}

    def observe(self, track_id: int, stamp_s: float, cue: AwarenessCue | None) -> AwarenessEstimate:
        """Advances `track_id` to `stamp_s`, then records `cue`, which holds
        from `stamp_s` on. `None` means no usable cue this frame: unknown,
        not "doesn't see the robot". A new track_id starts at `init_value`
        with confidence 0. A stamp older than the track's current one is
        out of order: nothing changes."""
        if cue is not None and cue.source not in self._weights:
            raise ValueError(f"unknown gaze source {cue.source!r}, expected one of {sorted(self._weights)}")
        state = self._states.get(track_id)
        if state is None:
            state = _TrackState(self.init_value, 0.0, stamp_s)
            self._states[track_id] = state
            self._history[track_id] = deque()
        elif stamp_s < state.stamp_s:
            return AwarenessEstimate(state.value, state.confidence)
        else:
            self._advance(state, stamp_s)
        if cue is not None:
            state.cue = cue
            state.cue_stamp_s = stamp_s
        self._record(track_id, stamp_s, cue, state)
        return AwarenessEstimate(state.value, state.confidence)

    def merge(self, young_id: int, survivor_id: int) -> bool:
        """`young_id` turned out to be `survivor_id` all along (the tracker
        folded a short-lived track into an older identity). Rewinds the
        survivor to just before the young track's first observation and
        replays both tracks' observations since then, in stamp order, as one
        track; `young_id`'s state is then dropped. Returns False (and changes
        nothing) if `young_id` has no state, e.g. it was already merged.

        If the young track is older than `merge_history_s`, only its last
        `merge_history_s` of observations can be replayed."""
        if young_id == survivor_id or young_id not in self._states:
            return False
        young = self._states.pop(young_id)
        young_history = self._history.pop(young_id)
        if survivor_id not in self._states:
            # Nothing known about the older identity: it simply continues
            # from the young track's state.
            self._states[survivor_id] = young
            self._history[survivor_id] = young_history
            return True

        start_s = young_history[0].stamp_s
        survivor_history = self._history[survivor_id]
        kept = [obs for obs in survivor_history if obs.stamp_s < start_s]
        if kept:
            base = replace(kept[-1].state_after)
        else:
            # The survivor's kept observations don't reach back that far
            # (it appeared after the young track did): replay all of them.
            base = _TrackState(self.init_value, 0.0, start_s)
        replay = [obs for obs in survivor_history if obs.stamp_s >= start_s] + list(young_history)
        # At equal stamps a real cue goes last, so it is the one left held.
        replay.sort(key=lambda obs: (obs.stamp_s, obs.cue is not None))

        self._states[survivor_id] = base
        self._history[survivor_id] = deque(kept)
        for obs in replay:
            self.observe(survivor_id, obs.stamp_s, obs.cue)
        return True

    def get(self, track_id: int) -> AwarenessEstimate | None:
        state = self._states.get(track_id)
        return AwarenessEstimate(state.value, state.confidence) if state is not None else None

    def prune(self, track_ids) -> None:
        """Drops every track not in `track_ids`. Pass every track the tracker
        still publishes, LOST_KALMAN/LOST_GALLERY included, so a person who
        comes back under the same track_id keeps their state."""
        keep = set(track_ids)
        for track_id in [t for t in self._states if t not in keep]:
            del self._states[track_id]
            del self._history[track_id]

    def reset(self) -> None:
        self._states.clear()
        self._history.clear()

    def _record(self, track_id: int, stamp_s: float, cue: AwarenessCue | None, state: _TrackState) -> None:
        """Keeps the observations of the last `merge_history_s`, plus the
        newest one older than that, so `merge` always has a state to rewind
        to from anywhere inside the window."""
        history = self._history[track_id]
        history.append(_Observation(stamp_s, cue, replace(state)))
        cutoff = stamp_s - self.merge_history_s
        while len(history) >= 2 and history[1].stamp_s <= cutoff:
            history.popleft()

    def _advance(self, state: _TrackState, stamp_s: float) -> None:
        t = state.stamp_s
        if state.cue is not None:
            held_until = state.cue_stamp_s + self.cue_max_age_s
            cue_end = min(stamp_s, held_until)
            if cue_end > t:
                self._apply_cue(state, state.cue, t, cue_end)
                t = cue_end
            if stamp_s >= held_until:
                state.cue = None
        if stamp_s > t:
            self._apply_no_cue(state, t, stamp_s)
        state.stamp_s = stamp_s

    def _value_decay(self, state: _TrackState, t0: float, t1: float) -> float:
        """Decay factor for the value over [t0, t1]: no forgetting until
        `forget_delay_s` after the last sighting, `tau_s` after that."""
        if state.last_sighting_s is not None:
            t0 = max(t0, state.last_sighting_s + self.forget_delay_s)
        return math.exp(-max(0.0, t1 - t0) / self.tau_s)

    def _apply_cue(self, state: _TrackState, cue: AwarenessCue, t0: float, t1: float) -> None:
        dt = t1 - t0
        w = self._weights[cue.source]
        if cue.sees_robot:
            state.value = 1.0 - (1.0 - state.value) * math.exp(-w * dt / self.rise_time_s)
            state.last_sighting_s = t1
        else:
            target = (1.0 - w) * self.init_value
            state.value = target + (state.value - target) * self._value_decay(state, t0, t1)
        state.confidence = 1.0 - (1.0 - state.confidence) * math.exp(-w * dt / self.confidence_time_s)

    def _apply_no_cue(self, state: _TrackState, t0: float, t1: float) -> None:
        state.value = self.init_value + (state.value - self.init_value) * self._value_decay(state, t0, t1)
        state.confidence *= math.exp(-(t1 - t0) / self.tau_s)
