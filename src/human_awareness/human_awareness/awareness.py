"""Per-person awareness over time ("knows the robot is there"): the first
dimension of the design doc's stage D, per-ID aggregation
(docs/context/awareness.md). Pure Python, no ROS: `awareness_node` feeds it
from human_gaze's PersonDetectionArray, the video test script straight from
`GazeTrackResult`.

Each track_id has a value and a confidence, both in [0, 1], moved by
whichever evidence holds over each stretch of time. Every source has its own
weight (the design doc's `fusion_weights` file, `fusion_weights.py`):

- a clear look at the robot (`sees_robot` and `clear`, weight w from the
  gaze source): value rises toward 1 with time constant `rise_time_s / w`;
- robot only in view (`sees_robot`, not `clear`): value rises slowly, time
  constant `view_rise_time_s`, and only toward `view_max_value`; a value
  already above that is held, not lowered;
- for `forget_delay_s` after the last moment there was evidence the person
  knew the robot was there (a sighting, a reaction, a gesture), the value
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

Two more kinds of evidence (requirements AW-12, AW-13):

- the proximity prior (robot close and moving, `observe(..., prior=True)`):
  a weak extra pull of the value toward `prior_max_value`, at rate
  `weight_prior / rise_time_s`, added to whatever else holds. It never
  lowers the value, never touches confidence, and adds nothing while the
  person is seen looking (a sighting already says more);
- events (`add_event`: a movement reaction or a gesture toward the robot):
  one-off evidence at a stamp, possibly in the past. The value and
  confidence each close fraction w of their gap to 1, and the forgetting
  hold restarts from the event's stamp. An event older than the track's
  newest observation is applied retroactively: the track is rewound to its
  stamp and its observations since then are replayed.

A cue holds from its stamp until a newer one replaces it or it is
`cue_max_age_s` old, the design doc's "last value" cache: a detection gap of
a frame or two doesn't break a run of evidence, a long one doesn't stretch
it. Every step is the exact solution for constant evidence over its
interval, so the result doesn't depend on the frame rate or on how often
`observe` is called.

When the tracker folds a short-lived track into an older identity (it was
the same person all along), `merge` replays the young track's recent
observations (events and prior included) onto the older one from where they
diverged, so the result is what one continuous identity would have given:
the young track's evidence is transferred, not lost.
"""

import math
from collections import deque
from dataclasses import dataclass, replace

# human_gaze's `gaze_source` values (PersonDetection.msg): which signal produced `sees_robot`.
SOURCE_IRIS = "iris"
SOURCE_HEAD = "head"
# Event sources (`add_event`).
SOURCE_REACTION = "reaction"
SOURCE_GESTURE = "gesture"

GAZE_SOURCES = (SOURCE_IRIS, SOURCE_HEAD)
EVENT_SOURCES = (SOURCE_REACTION, SOURCE_GESTURE)


@dataclass(frozen=True)
class AwarenessCue:
    """One frame's gaze decision for one person."""

    sees_robot: bool  # the robot is in their field of view
    source: str  # SOURCE_IRIS or SOURCE_HEAD
    clear: bool = False  # ...and they are unmistakably looking straight at it


@dataclass(frozen=True)
class AwarenessEvent:
    """One-off evidence that the person knew the robot was there at `stamp_s`."""

    stamp_s: float  # when it started (a reaction is only recognised after the fact)
    source: str  # SOURCE_REACTION or SOURCE_GESTURE


@dataclass(frozen=True)
class AwarenessEstimate:
    value: float  # 0..1, "knows the robot is there"; init_value (0.5) = don't know
    confidence: float  # 0..1, how much recent observation backs `value`; 0 = none
    evidence_source: str = ""  # source of the last evidence of awareness (iris/head/reaction/gesture); "" = none
    evidence_age_s: float = -1.0  # seconds from that evidence to the track's newest stamp; -1 = none


@dataclass
class _TrackState:
    value: float
    confidence: float
    stamp_s: float
    cue: AwarenessCue | None = None
    cue_stamp_s: float = 0.0
    prior_stamp_s: float | None = None  # proximity prior held from this stamp; None = not holding
    last_aware_s: float | None = None  # latest moment of evidence (sighting, event): forgetting waits for it
    evidence_source: str = ""
    evidence_stamp_s: float | None = None


@dataclass(frozen=True)
class _Observation:
    stamp_s: float
    cue: AwarenessCue | None
    prior: bool | None
    event: AwarenessEvent | None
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
        weight_reaction: float = 0.15,
        weight_gesture: float = 0.6,
        weight_prior: float = 0.1,
        prior_max_value: float = 0.55,
        view_rise_time_s: float = 10.0,
        view_max_value: float = 0.7,
    ):
        """`tau_s`, `cue_max_age_s` and `init_value` are the design doc's
        `tau_awareness_s`, `cue_max_age_s` and `init_value`; `weight_*` come
        from its `fusion_weights` file (`fusion_weights.py`).
        `forget_delay_s`, `rise_time_s`, `confidence_time_s`,
        `prior_max_value`, `view_rise_time_s` and `view_max_value` are new
        here (docs/context/awareness.md).
        `merge_history_s` is how far back each track's observations are kept
        for `merge` and retroactive events; it must cover the longest a young
        track can live before the tracker merges it (`reconcile_window_s`
        plus confirmation) and how far back an event can start.

        Gaze weights (iris, head) scale rates and must be in (0, 1]; event
        weights (reaction, gesture) are the fraction of the gap to 1 an event
        closes, and the prior's weight scales its rate: those three are in
        [0, 1], 0 turning the source off."""
        for name, v in (
            ("tau_s", tau_s),
            ("cue_max_age_s", cue_max_age_s),
            ("rise_time_s", rise_time_s),
            ("confidence_time_s", confidence_time_s),
            ("merge_history_s", merge_history_s),
            ("view_rise_time_s", view_rise_time_s),
        ):
            if v <= 0.0:
                raise ValueError(f"{name} must be > 0, got {v}")
        if forget_delay_s < 0.0:
            raise ValueError(f"forget_delay_s must be >= 0, got {forget_delay_s}")
        for name, w in (("weight_iris", weight_iris), ("weight_head", weight_head)):
            if not 0.0 < w <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {w}")
        for name, w in (("weight_reaction", weight_reaction), ("weight_gesture", weight_gesture),
                        ("weight_prior", weight_prior)):
            if not 0.0 <= w <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {w}")
        if not 0.0 <= init_value <= 1.0:
            raise ValueError(f"init_value must be in [0, 1], got {init_value}")
        if not init_value < prior_max_value <= 1.0:
            raise ValueError(f"prior_max_value must be in (init_value, 1], got {prior_max_value}")
        if not init_value <= view_max_value <= 1.0:
            raise ValueError(f"view_max_value must be in [init_value, 1], got {view_max_value}")
        self.tau_s = tau_s
        self.view_rise_time_s = view_rise_time_s
        self.view_max_value = view_max_value
        self.forget_delay_s = forget_delay_s
        self.cue_max_age_s = cue_max_age_s
        self.rise_time_s = rise_time_s
        self.confidence_time_s = confidence_time_s
        self.init_value = init_value
        self.merge_history_s = merge_history_s
        self.weight_prior = weight_prior
        self.prior_max_value = prior_max_value
        self._weights = {
            SOURCE_IRIS: weight_iris,
            SOURCE_HEAD: weight_head,
            SOURCE_REACTION: weight_reaction,
            SOURCE_GESTURE: weight_gesture,
        }
        self._states: dict[int, _TrackState] = {}
        self._history: dict[int, deque[_Observation]] = {}

    def observe(
        self, track_id: int, stamp_s: float, cue: AwarenessCue | None, prior: bool | None = None
    ) -> AwarenessEstimate:
        """Advances `track_id` to `stamp_s`, then records `cue`, which holds
        from `stamp_s` on. `None` means no usable cue this frame: unknown,
        not "doesn't see the robot". `prior` True starts (or refreshes) the
        proximity prior, held like a cue for `cue_max_age_s`; False ends it;
        None leaves it as it is. A new track_id starts at `init_value` with
        confidence 0. A stamp older than the track's current one is out of
        order: nothing changes."""
        if cue is not None and cue.source not in GAZE_SOURCES:
            raise ValueError(f"unknown gaze source {cue.source!r}, expected one of {sorted(GAZE_SOURCES)}")
        state = self._states.get(track_id)
        if state is None:
            state = _TrackState(self.init_value, 0.0, stamp_s)
            self._states[track_id] = state
            self._history[track_id] = deque()
        elif stamp_s < state.stamp_s:
            return self._estimate(state)
        self._step(track_id, state, stamp_s, cue, prior, None)
        return self._estimate(state)

    def add_event(self, track_id: int, event: AwarenessEvent) -> bool:
        """Applies `event` to `track_id` at its stamp. An event older than
        the track's newest observation is applied retroactively (rewind,
        then replay); one older than the kept history is applied at the
        oldest kept observation; one newer than the track's stamp at the
        track's stamp. Returns False (nothing changes) if the track has no
        state, e.g. it was never observed."""
        if event.source not in EVENT_SOURCES:
            raise ValueError(f"unknown event source {event.source!r}, expected one of {sorted(EVENT_SOURCES)}")
        state = self._states.get(track_id)
        if state is None:
            return False
        history = self._history[track_id]
        stamp_s = min(max(event.stamp_s, history[0].stamp_s), state.stamp_s)
        event = replace(event, stamp_s=stamp_s)
        if stamp_s >= state.stamp_s:
            self._step(track_id, state, stamp_s, None, None, event)
            return True
        kept = [obs for obs in history if obs.stamp_s <= stamp_s]
        replay = [_Observation(stamp_s, None, None, event, state)] + [obs for obs in history if obs.stamp_s > stamp_s]
        self._replay(track_id, replace(kept[-1].state_after), kept, replay)
        return True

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
        self._replay(survivor_id, base, kept, replay)
        return True

    def get(self, track_id: int) -> AwarenessEstimate | None:
        state = self._states.get(track_id)
        return self._estimate(state) if state is not None else None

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

    @staticmethod
    def _estimate(state: _TrackState) -> AwarenessEstimate:
        if state.evidence_stamp_s is None:
            return AwarenessEstimate(state.value, state.confidence)
        return AwarenessEstimate(
            state.value, state.confidence, state.evidence_source, state.stamp_s - state.evidence_stamp_s
        )

    def _step(
        self,
        track_id: int,
        state: _TrackState,
        stamp_s: float,
        cue: AwarenessCue | None,
        prior: bool | None,
        event: AwarenessEvent | None,
    ) -> None:
        self._advance(state, stamp_s)
        if cue is not None:
            state.cue = cue
            state.cue_stamp_s = stamp_s
            if cue.sees_robot:
                state.evidence_source, state.evidence_stamp_s = cue.source, stamp_s
        if prior is not None:
            state.prior_stamp_s = stamp_s if prior else None
        if event is not None:
            self._apply_event(state, event)
        self._record(track_id, stamp_s, cue, prior, event, state)

    def _replay(self, track_id: int, base: _TrackState, kept: list, replay: list) -> None:
        self._states[track_id] = base
        self._history[track_id] = deque(kept)
        for obs in replay:
            self._step(track_id, base, obs.stamp_s, obs.cue, obs.prior, obs.event)

    def _record(
        self,
        track_id: int,
        stamp_s: float,
        cue: AwarenessCue | None,
        prior: bool | None,
        event: AwarenessEvent | None,
        state: _TrackState,
    ) -> None:
        """Keeps the observations of the last `merge_history_s`, plus the
        newest one older than that, so `merge` always has a state to rewind
        to from anywhere inside the window."""
        history = self._history[track_id]
        history.append(_Observation(stamp_s, cue, prior, event, replace(state)))
        cutoff = stamp_s - self.merge_history_s
        while len(history) >= 2 and history[1].stamp_s <= cutoff:
            history.popleft()

    def _expire(self, state: _TrackState, t: float) -> None:
        if state.cue is not None and t >= state.cue_stamp_s + self.cue_max_age_s:
            state.cue = None
        if state.prior_stamp_s is not None and t >= state.prior_stamp_s + self.cue_max_age_s:
            state.prior_stamp_s = None

    def _advance(self, state: _TrackState, stamp_s: float) -> None:
        """Splits [state.stamp_s, stamp_s] where the held cue or prior runs
        out or the forgetting hold ends, so each piece has constant evidence."""
        t = state.stamp_s
        while t < stamp_s:
            self._expire(state, t)
            t1 = stamp_s
            ends = [
                state.cue_stamp_s + self.cue_max_age_s if state.cue is not None else None,
                state.prior_stamp_s + self.cue_max_age_s if state.prior_stamp_s is not None else None,
                state.last_aware_s + self.forget_delay_s if state.last_aware_s is not None else None,
            ]
            for end in ends:
                if end is not None and t < end < t1:
                    t1 = end
            self._apply_segment(state, t, t1)
            t = t1
        self._expire(state, stamp_s)
        state.stamp_s = stamp_s

    def _apply_segment(self, state: _TrackState, t0: float, t1: float) -> None:
        dt = t1 - t0
        cue = state.cue
        if cue is not None and cue.sees_robot:
            if cue.clear:
                w = self._weights[cue.source]
                state.value = 1.0 - (1.0 - state.value) * math.exp(-w * dt / self.rise_time_s)
            elif state.value < self.view_max_value:
                gap = self.view_max_value - state.value
                state.value = self.view_max_value - gap * math.exp(-dt / self.view_rise_time_s)
            state.last_aware_s = t1
        else:
            holding = state.last_aware_s is not None and t0 < state.last_aware_s + self.forget_delay_s
            decay = None
            if not holding:
                target = (1.0 - self._weights[cue.source]) * self.init_value if cue is not None else self.init_value
                decay = (1.0 / self.tau_s, target)
            prior = state.prior_stamp_s is not None and self.weight_prior > 0.0
            state.value = self._relax_value(state.value, decay, prior, dt)
        if cue is not None:
            w = self._weights[cue.source]
            state.confidence = 1.0 - (1.0 - state.confidence) * math.exp(-w * dt / self.confidence_time_s)
        else:
            state.confidence *= math.exp(-dt / self.tau_s)

    def _relax_value(self, value: float, decay: tuple[float, float] | None, prior: bool, dt: float) -> float:
        """Exact solution over `dt` of the value pulled by `decay` (rate,
        target) and, if `prior`, by the proximity prior toward
        `prior_max_value` - which only acts while the value is below it, so
        it never lowers the value. Every decay target is at most
        `init_value` < `prior_max_value`, so the value can cross the
        ceiling only downward, at a time solved for exactly."""
        if prior and value >= self.prior_max_value:
            if decay is None:
                return value
            k, target = decay
            t_cross = math.log((value - target) / (self.prior_max_value - target)) / k
            if t_cross >= dt:
                return target + (value - target) * math.exp(-k * dt)
            value, dt = self.prior_max_value, dt - t_cross
        terms = [decay] if decay is not None else []
        if prior:
            terms.append((self.weight_prior / self.rise_time_s, self.prior_max_value))
        if not terms:
            return value
        k = sum(rate for rate, _ in terms)
        target = sum(rate * tgt for rate, tgt in terms) / k
        return target + (value - target) * math.exp(-k * dt)

    def _apply_event(self, state: _TrackState, event: AwarenessEvent) -> None:
        w = self._weights[event.source]
        if w <= 0.0:
            return  # source turned off in fusion_weights: no evidence, and not reported as such
        state.value += w * (1.0 - state.value)
        state.confidence += w * (1.0 - state.confidence)
        if state.last_aware_s is None or event.stamp_s > state.last_aware_s:
            state.last_aware_s = event.stamp_s
        state.evidence_source, state.evidence_stamp_s = event.source, event.stamp_s
