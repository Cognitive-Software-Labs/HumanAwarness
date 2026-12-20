"""Per-track_id position filter, velocity and heading (requirements G2, G3;
docs/context/trajectory.md). Pure numpy: times are header stamps in
seconds, positions are floor (x, y) in one world frame.

- G2: a constant-velocity Kalman filter per ID, each measurement weighted
  by its own covariance (much wider along the camera ray than across it,
  `geometry.NoiseModel`). Velocity is the least-squares slope of the
  accepted measurements over the last `traj_window_s` - only those from
  the newest measurement's distance tier, since the tiers have different
  biases and a switch would read as a step (one refit without outliers
  past 3x the median residual), so "speed" means the same thing
  as the design doc's window, not the filter's lagging internal state; its
  standard error comes from the fit's residuals. Velocity needs
  `min_velocity_window_s` of samples. Heading - and "moving" for the
  collision check - needs the speed to clear both `heading_min_speed_mps`
  and `motion_z` standard errors: a seated person's shifting ankles or a
  short noisy window is not walking. A window velocity faster than
  `max_speed_mps` is not a person (an ankle keypoint sliding up a hidden
  leg moves the floor point metres in a few frames): velocity unknown.
  Nor is a seated person moving: the caller passes each frame's posture
  evidence (`posture.leg_evidence`), and a track whose last
  `posture_window_s` holds at least `seated_min_frames` seated frames,
  making up at least `seated_min_fraction` of the window's frames and
  outnumbering the standing ones, is `seated` - shifting legs move the
  ankle floor point, but not the person. Velocity is still reported.
- G3: a measurement further than `max_distance_m` from the camera, or both
  more than `max_jump_m` from where the filter expected the person and
  statistically implausible there (Mahalanobis distance^2 over `jump_gate`
  with the predicted and measurement covariances - 2 m is ordinary noise
  for a shoulder-width range at 9 m), is rejected, not passed on. If
  `reset_after_rejections` rejected measurements in a row agree with each
  other, the filter was the one that was wrong (e.g. it started on a bad
  frame): it restarts there.

Everything is reported only on a frame with an accepted measurement; a
frame without one (LOST track, no distance tier, rejected) reports nothing
rather than a prediction - downstream must treat that as unknown.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from human_trajectory.posture import SEATED, STANDING

# A stamp more than this far behind the newest one means the source
# restarted (a looping bag); anything closer is a message out of order.
RESTART_JUMP_S = 1.0
STAMP_ADVANCE = "advance"
STAMP_REORDERED = "reordered"
STAMP_RESTART = "restart"


def classify_stamp(stamp_s: float, newest_s: float | None, restart_jump_s: float = RESTART_JUMP_S) -> str:
    """Same rule as human_awareness's adapters.classify_stamp."""
    if newest_s is None or stamp_s >= newest_s:
        return STAMP_ADVANCE
    if newest_s - stamp_s > restart_jump_s:
        return STAMP_RESTART
    return STAMP_REORDERED


@dataclass(frozen=True)
class Measurement:
    xy: np.ndarray  # floor position in the world frame
    covariance: np.ndarray  # 2x2
    method: str
    range_m: float  # horizontal camera-to-person distance


@dataclass(frozen=True)
class TrajectoryEstimate:
    position_valid: bool = False
    x: float = 0.0
    y: float = 0.0
    std_m: float = 0.0
    method: str = ""
    velocity_valid: bool = False
    vx: float = 0.0
    vy: float = 0.0
    heading_valid: bool = False  # also "moving": speed clears the noise (see module doc)
    heading_rad: float = 0.0
    velocity_std_mps: float = 0.0  # 1-sigma of each velocity component, from the fit
    seated: bool = False  # recent frames' legs say seated: never "moving"

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def moving(self) -> bool:
        return self.heading_valid


UNKNOWN = TrajectoryEstimate()


class ConstantVelocityFilter:
    """State [x, y, vx, vy]; white-acceleration process noise."""

    def __init__(self, xy: np.ndarray, covariance: np.ndarray, init_speed_sigma_mps: float):
        self.state = np.array([xy[0], xy[1], 0.0, 0.0])
        self.cov = np.zeros((4, 4))
        self.cov[:2, :2] = covariance
        self.cov[2:, 2:] = np.eye(2) * init_speed_sigma_mps**2

    def predicted_position(self, dt: float) -> np.ndarray:
        return self.state[:2] + self.state[2:] * dt

    def mahalanobis2(self, z: np.ndarray, r: np.ndarray, dt: float, accel_sigma_mps2: float) -> float:
        """Squared Mahalanobis distance of measurement `z` (covariance `r`)
        from the prediction `dt` ahead, without changing the filter."""
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        q1 = accel_sigma_mps2**2 * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        cov = f @ self.cov @ f.T + np.kron(q1, np.eye(2))
        innovation = z - (f @ self.state)[:2]
        return float(innovation @ np.linalg.solve(cov[:2, :2] + r, innovation))

    def predict(self, dt: float, accel_sigma_mps2: float) -> None:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        q1 = accel_sigma_mps2**2 * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        q = np.kron(q1, np.eye(2))  # per-axis [pos, vel] blocks, interleaved to [x, y, vx, vy]
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + q

    def update(self, z: np.ndarray, r: np.ndarray) -> None:
        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1.0
        s = h @ self.cov @ h.T + r
        k = self.cov @ h.T @ np.linalg.inv(s)
        self.state = self.state + k @ (z - h @ self.state)
        i_kh = np.eye(4) - k @ h
        self.cov = i_kh @ self.cov @ i_kh.T + k @ r @ k.T  # Joseph form: stays symmetric positive

    @property
    def position(self) -> np.ndarray:
        return self.state[:2].copy()

    @property
    def position_std(self) -> float:
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov[:2, :2]))))


@dataclass
class _Track:
    filter: ConstantVelocityFilter
    last_s: float
    method: str
    history: deque = field(default_factory=deque)  # (t, x, y, method) accepted measurements
    rejected: list = field(default_factory=list)  # consecutive rejected measurement positions
    posture: deque = field(default_factory=deque)  # (t, posture.SEATED / STANDING / UNKNOWN)


class TrajectoryTracker:
    def __init__(
        self,
        traj_window_s: float = 2.0,
        min_velocity_window_s: float = 1.0,
        min_velocity_samples: int = 5,
        heading_min_speed_mps: float = 0.15,
        motion_z: float = 3.0,
        max_speed_mps: float = 3.0,
        max_distance_m: float = 15.0,
        max_jump_m: float = 2.0,
        jump_gate: float = 13.8,
        reset_after_rejections: int = 3,
        max_gap_s: float = 1.0,
        accel_sigma_mps2: float = 1.0,
        init_speed_sigma_mps: float = 1.0,
        posture_window_s: float = 1.0,
        seated_min_frames: int = 3,
        seated_min_fraction: float = 0.5,
    ):
        self.traj_window_s = traj_window_s
        self.min_velocity_window_s = min_velocity_window_s
        self.min_velocity_samples = max(2, min_velocity_samples)
        self.heading_min_speed_mps = heading_min_speed_mps
        self.motion_z = motion_z
        self.max_speed_mps = max_speed_mps
        self.max_distance_m = max_distance_m
        self.max_jump_m = max_jump_m
        self.jump_gate = jump_gate  # chi-square, 2 dof: 13.8 = 0.1% of genuine measurements rejected
        self.rejections = {"far": 0, "jump": 0, "restart": 0, "too_fast": 0}  # diagnostics
        self.reset_after_rejections = max(1, reset_after_rejections)
        self.max_gap_s = max_gap_s
        self.accel_sigma_mps2 = accel_sigma_mps2
        self.init_speed_sigma_mps = init_speed_sigma_mps
        self.posture_window_s = posture_window_s
        self.seated_min_frames = seated_min_frames  # 0 = never seated (posture gate off)
        self.seated_min_fraction = seated_min_fraction
        self._tracks: dict[int, _Track] = {}

    def _start(self, track_id: int, t: float, m: Measurement) -> _Track:
        old = self._tracks.get(track_id)
        track = _Track(ConstantVelocityFilter(m.xy, m.covariance, self.init_speed_sigma_mps), t, m.method)
        if old is not None:
            track.posture = old.posture  # same person: a filter restart doesn't change how they sit
        track.history.append((t, float(m.xy[0]), float(m.xy[1]), m.method))
        self._tracks[track_id] = track
        return track

    def update(self, track_id: int, t: float, measurement: Measurement | None, posture: str = "") -> TrajectoryEstimate:
        """This frame's estimate for `track_id`. `measurement` None (nothing
        measured this frame) keeps the state and reports unknown. `posture`:
        this frame's `posture.leg_evidence` ("" = unknown)."""
        if measurement is None:
            return UNKNOWN
        track = self._tracks.get(track_id)
        if track is not None:
            self._observe_posture(track, t, posture)
        if not (math.isfinite(measurement.range_m) and measurement.range_m <= self.max_distance_m):
            self.rejections["far"] += 1
            return UNKNOWN  # G3: implausibly far, never filtered in
        if track is None or t - track.last_s > self.max_gap_s:
            track = self._start(track_id, t, measurement)
            if not track.posture or track.posture[-1][0] != t:
                self._observe_posture(track, t, posture)
            return self._estimate(track, t)
        dt = t - track.last_s
        if dt <= 0.0:
            return UNKNOWN  # same instant again: already measured

        z = measurement.xy
        if np.linalg.norm(z - track.filter.predicted_position(dt)) > self.max_jump_m and (
            track.filter.mahalanobis2(z, measurement.covariance, dt, self.accel_sigma_mps2) > self.jump_gate
        ):
            # G3: a jump. Only a run of rejections that agree with each other
            # (the person really is there) restarts the filter.
            if track.rejected and np.linalg.norm(z - track.rejected[-1]) > self.max_jump_m:
                track.rejected.clear()
            track.rejected.append(z.copy())
            if len(track.rejected) >= self.reset_after_rejections:
                self.rejections["restart"] += 1
                return self._estimate(self._start(track_id, t, measurement), t)
            self.rejections["jump"] += 1
            return UNKNOWN

        track.rejected.clear()
        track.filter.predict(dt, self.accel_sigma_mps2)
        track.filter.update(z, measurement.covariance)
        track.last_s = t
        track.method = measurement.method
        track.history.append((t, float(z[0]), float(z[1]), measurement.method))
        while track.history and track.history[0][0] < t - self.traj_window_s:
            track.history.popleft()
        return self._estimate(track, t)

    def _observe_posture(self, track: _Track, t: float, posture: str) -> None:
        track.posture.append((t, posture))
        while track.posture and track.posture[0][0] < t - self.posture_window_s:
            track.posture.popleft()

    def _seated(self, track: _Track) -> bool:
        if self.seated_min_frames <= 0 or not track.posture:
            return False
        seated = sum(1 for _, p in track.posture if p == SEATED)
        standing = sum(1 for _, p in track.posture if p == STANDING)
        return (
            seated >= self.seated_min_frames
            and seated >= self.seated_min_fraction * len(track.posture)
            and seated > standing
        )

    def _estimate(self, track: _Track, t: float) -> TrajectoryEstimate:
        x, y = track.filter.position
        seated = self._seated(track)
        position = (True, float(x), float(y), track.filter.position_std, track.method)
        velocity = self._window_velocity(track, t)
        if velocity is None:
            return TrajectoryEstimate(*position, seated=seated)
        vx, vy, v_std = velocity
        speed = math.hypot(vx, vy)
        if speed > self.max_speed_mps:
            self.rejections["too_fast"] += 1
            return TrajectoryEstimate(*position, seated=seated)
        moving = speed >= self.heading_min_speed_mps and speed >= self.motion_z * v_std and not seated
        return TrajectoryEstimate(
            *position, True, vx, vy, moving, math.atan2(vy, vx) if moving else 0.0, v_std, seated,
        )

    def _window_velocity(self, track: _Track, t: float) -> tuple[float, float, float] | None:
        """(vx, vy, standard error of each) from the window's measurements."""
        method = track.history[-1][3]
        samples = [s[:3] for s in track.history if s[0] >= t - self.traj_window_s and s[3] == method]
        if len(samples) < self.min_velocity_samples or samples[-1][0] - samples[0][0] < self.min_velocity_window_s:
            return None
        arr = np.asarray(samples, dtype=np.float64)
        fit = _line_fit(arr)
        if fit is None:
            return None
        residual = np.hypot(*fit[1].T)
        mad = float(np.median(residual))
        keep = residual <= 3.0 * mad if mad > 0.0 else np.ones(len(arr), bool)
        if keep.sum() >= self.min_velocity_samples and not keep.all():
            fit = _line_fit(arr[keep]) or fit
        (vx, vy, v_std), _ = fit
        return vx, vy, v_std

    def merge(self, young_id: int, survivor_id: int) -> bool:
        """The tracker folded `young_id` into `survivor_id` (same person).
        The survivor keeps whichever of the two was measured most recently:
        the young track is usually the person's current position, the
        survivor's own state the stale one from before it was lost."""
        young = self._tracks.pop(young_id, None)
        if young is None:
            return False
        survivor = self._tracks.get(survivor_id)
        if survivor is None or young.last_s > survivor.last_s:
            self._tracks[survivor_id] = young
        return True

    def prune(self, live_ids: set[int]) -> None:
        for track_id in [i for i in self._tracks if i not in live_ids]:
            del self._tracks[track_id]

    def reset(self) -> None:
        self._tracks.clear()

    def __contains__(self, track_id: int) -> bool:
        return track_id in self._tracks


def _line_fit(arr: np.ndarray):
    """Least-squares x(t), y(t) lines through rows (t, x, y): ((vx, vy,
    slope standard error per axis), residuals (N, 2)), or None."""
    dt = arr[:, 0] - arr[:, 0].mean()
    denom = float(dt @ dt)
    n = len(arr)
    if denom <= 0.0 or n < 3:
        return None
    centred = arr[:, 1:] - arr[:, 1:].mean(axis=0)
    slope = (dt @ centred) / denom
    residuals = centred - np.outer(dt, slope)
    # pooled over both axes: per-axis noise differs (along vs. across the
    # ray) but the window is short; the larger of the two is used
    sigma2 = float((residuals**2).sum(axis=0).max()) / (n - 2)
    return (float(slope[0]), float(slope[1]), math.sqrt(sigma2 / denom)), residuals
