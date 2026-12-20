"""Carried loads and pushing a cart/stroller (requirement AV-3).

Two factors, each first decided per frame (True / False / None = can't
tell) and then held over time per person, like the phone cues (phone.py):

- **carrying**: both hands holding something in front of the body - a box,
  a tray, a crate - while walking. From keypoints: both wrists between
  chest and waist, at a similar height, a hand-width or more apart, on
  bent arms. Or a COCO object detection near the person from
  `object_classes` (by default only "suitcase"), walking or not.
- **pushing_cart**: both arms reaching forward and low, fairly straight,
  wrists well ahead of the torso at hip-to-waist height, while walking.
  There is no cart/stroller class in COCO, so this is keypoints + speed
  only.

What keypoints can and can't tell, and so when the answer is None (the
look-alikes named here are the ones the R1 recordings produced):

- Both wrists, both elbows and the hips are needed; hips give the height
  band (a load is held above the hips, hands in front pockets are at the
  hip line) and, with the shoulders, the view.
- **Standing legs**: a knee at least `min_knee_drop` below the hips on a
  near-straight leg (the image-space half of trajectory's posture rule).
  Legs seen but bent = seated: hands on a keyboard or the lap are not a
  load (False). No whole leg seen = None.
- **Walking** (`speed_mps` >= `carry_min_speed_mps` / `cart_min_speed_mps`):
  standing or sitting still, hands in front are as often on a lap, a desk,
  a railing, or opening a bottle - so the pose without walking (or with no
  velocity yet) is None. This also covers seated people whose occluded
  legs the pose model draws straight.
- **Facing the camera** (shoulder width at least `side_on_max_ratio` body
  units, the person's left shoulder on the image's right, nose seen) -
  carrying looks like: wrists inside the shoulder span, each on its own
  side of the body (crossed arms put each wrist on the other side), elbows
  close to the body (hands on the hips put them far out), arms bent (a
  forearm pointing at the camera is short in the image). **Turned away**:
  hands in front are hidden by the body and the pose model guesses wrists
  on the back - None. Pushing can't be told facing or turned away ("ahead"
  is along the camera ray) - None.
- **Side-on** (narrower shoulders): "ahead" is visible, the side the nose
  is on. Both wrists ahead of the torso line by `side_min_reach` (0.7) on
  bent arms = carrying; by `cart_min_reach` on straight arms at hip height
  = pushing. Hands clasped at the belly or a phone held low reach only
  0.4-0.55; hands clasped behind the back are on the other side from the
  nose; a walking arm swing puts the wrists on opposite sides.
- **Head down** (pitch <= -`head_down_deg`): two hands apart in front plus
  the eyes on them is a tablet or a phone held in both hands - the phone
  factor's business - so carrying from keypoints is None.
- **A held object is rigid**: during a run the wrist-to-wrist distance must
  stay within `max_gap_spread` body units of the run's mean, or the run
  starts over. Hands gesturing in front while talking keep changing it.

Not detected, on purpose: a bag hanging from one straight arm (a shopping
bag, a briefcase) or a laptop carried in one hand looks like an empty
hand; a backpack or a handbag (COCO 24 / 26) leaves the hands and eyes
free, so they are not in `object_classes`.

Sizes are body units (phone.body_frame): the shoulder width, or 0.77 of
the shoulder-to-hip length when that is larger.
"""

import math
from dataclasses import dataclass

from human_availability.phone import CueTimer, body_frame

NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEGS = ((11, 13, 15), (12, 14, 16))  # (hip, knee, ankle), left and right

CARRYING = "carrying"
PUSHING_CART = "pushing_cart"


@dataclass(frozen=True)
class CarryParams:
    min_keypoint_conf: float = 0.4
    side_on_max_ratio: float = 0.45  # shoulder width under this many body units = side-on view
    max_wrist_dy: float = 0.3  # both wrists at a similar height (body units apart vertically)
    min_elbow_bend_deg: float = 45.0  # a holding arm is bent at least this much in the image...
    foreshortened_forearm: float = 0.6  # ...or its forearm is under this fraction of the upper arm (toward the camera)
    head_down_deg: float = 20.0  # head pitch at most -this: hands on a device, not a load (None)
    min_knee_drop: float = 0.75  # standing: a knee at least this far below the hip line...
    max_knee_bend_deg: float = 36.0  # ...on a straight leg (hip-knee-ankle, in the image)
    # carrying, from keypoints
    band_below_shoulder: float = 0.2  # wrists at least this far below the shoulder line...
    band_above_hip: float = 0.2  # ...and this far above the hip line
    min_wrist_gap: float = 0.6  # wrists at least this far apart (clasped hands, a phone: closer)
    side_margin: float = 0.15  # facing: wrists within the shoulder span plus this
    cross_tolerance: float = 0.1  # facing: a wrist may cross the body midline by this much
    max_elbow_out: float = 0.35  # facing: elbows at most this far beyond their shoulder sideways
    side_min_reach: float = 0.7  # side-on: both wrists this far ahead of the torso line
    max_gap_spread: float = 0.3  # wrist distance stays within this of the run's mean (a rigid object)
    carry_min_speed_mps: float = 0.3  # walking; standing still the pose is ambiguous (None)
    # carrying, from an object detector
    object_classes: tuple = ("suitcase",)  # COCO classes near the person that count as carrying
    object_min_conf: float = 0.5
    # pushing a cart / stroller (side-on, walking)
    cart_min_reach: float = 0.7  # both wrists this far ahead of the torso line
    cart_max_elbow_bend_deg: float = 40.0  # arms close to straight
    cart_max_above_hip: float = 0.8  # wrists between this far above...
    cart_max_below_hip: float = 0.3  # ...and this far below the hip line (handle height)
    cart_min_speed_mps: float = 0.3  # walking; standing with arms forward could be a railing
    # holding over time
    carry_min_s: float = 1.5
    cart_min_s: float = 1.5
    max_gap_s: float = 0.5  # a run survives frames without the cue up to this long


Keypoints = list  # COCO-17 [(x, y, confidence)]


def _point(kps: Keypoints, i: int, min_conf: float):
    if i < len(kps) and kps[i][2] >= min_conf:
        return kps[i][0], kps[i][1]
    return None


@dataclass(frozen=True)
class _Pose:
    shoulders: tuple  # (left, right)
    elbows: tuple
    wrists: tuple
    sh_mid: tuple
    hips: tuple
    scale: float

    def torso_x(self, y: float) -> float:
        """x of the shoulder-to-hip line at height y (a forward lean isn't reach)."""
        (sx, sy), (hx, hy) = self.sh_mid, self.hips
        return sx + (hx - sx) * (y - sy) / (hy - sy)

    @property
    def side_on_ratio(self) -> float:
        return math.dist(*self.shoulders) / self.scale


def _pose(kps: Keypoints, c: float) -> _Pose | None:
    body = body_frame(kps, c)
    if body is None:
        return None
    ls, rs, hips, scale = body
    sh_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
    if hips is None or hips[1] <= sh_mid[1]:
        return None  # no height band or view without hips (and not upright)
    points = [_point(kps, i, c) for i in (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST)]
    if any(p is None for p in points):
        return None  # both arms needed
    le, re, lw, rw = points
    return _Pose((ls, rs), (le, re), (lw, rw), sh_mid, hips, scale)


def _elbow_bend_deg(shoulder, elbow, wrist) -> float | None:
    """0 = straight arm, in the image."""
    upper = (elbow[0] - shoulder[0], elbow[1] - shoulder[1])
    fore = (wrist[0] - elbow[0], wrist[1] - elbow[1])
    lu, lf = math.hypot(*upper), math.hypot(*fore)
    if lu <= 0.0 or lf <= 0.0:
        return None
    cos = (upper[0] * fore[0] + upper[1] * fore[1]) / (lu * lf)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _forearm_ratio(shoulder, elbow, wrist) -> float:
    lu = math.dist(shoulder, elbow)
    return math.dist(elbow, wrist) / lu if lu > 0.0 else 0.0


def _arm_bent(shoulder, elbow, wrist, params: CarryParams) -> bool:
    if _forearm_ratio(shoulder, elbow, wrist) < params.foreshortened_forearm:
        return True
    bend = _elbow_bend_deg(shoulder, elbow, wrist)
    return bend is not None and bend >= params.min_elbow_bend_deg


def _arms(pose: _Pose):
    return list(zip(pose.shoulders, pose.elbows, pose.wrists))


def _facing_side(kps: Keypoints, pose: _Pose, c: float) -> int | None:
    """+1 / -1 = the person faces image-right / image-left (side-on view)."""
    nose = _point(kps, NOSE, c)
    if nose is None:
        return None
    off = nose[0] - pose.sh_mid[0]
    if abs(off) < 0.05 * pose.scale:
        return None
    return 1 if off > 0 else -1


def _standing(kps: Keypoints, pose: _Pose, params: CarryParams) -> bool | None:
    """True = a straight leg with the knee well below the hips; False = legs
    seen, none like that (seated); None = no whole leg seen."""
    c, seen = params.min_keypoint_conf, False
    for hip_i, knee_i, ankle_i in LEGS:
        hip, knee, ankle = (_point(kps, i, c) for i in (hip_i, knee_i, ankle_i))
        if hip is None or knee is None or ankle is None:
            continue
        seen = True
        bend = _elbow_bend_deg(hip, knee, ankle)  # same angle, at the knee
        if (knee[1] - pose.hips[1]) >= params.min_knee_drop * pose.scale and bend is not None and (
            bend <= params.max_knee_bend_deg
        ):
            return True
    return False if seen else None


def _faces_camera(kps: Keypoints, pose: _Pose, c: float) -> bool:
    """The person's left shoulder on the image's right, and the nose seen.
    Turned away, hands held in front are hidden behind the body and the pose
    model guesses wrists on the back: no evidence."""
    return pose.shoulders[0][0] > pose.shoulders[1][0] and _point(kps, NOSE, c) is not None


def _reach(pose: _Pose, point, side: int) -> float:
    """How far `point` is ahead of the torso line, in body units."""
    return (point[0] - pose.torso_x(point[1])) * side / pose.scale


def wrist_gap(kps: Keypoints, params: CarryParams = CarryParams()) -> float | None:
    """Wrist-to-wrist distance in body units (None without the pose)."""
    pose = _pose(kps, params.min_keypoint_conf)
    return None if pose is None else math.dist(*pose.wrists) / pose.scale


def carrying_frame(
    kps: Keypoints, head_pitch_deg: float | None, speed_mps: float | None, params: CarryParams = CarryParams()
) -> bool | None:
    """Both hands holding a load in front of the body, from keypoints, while
    walking. Standing or sitting still, the same pose is as often hands on
    the lap or a desk, or a bottle being opened: None."""
    pose = _carrying_pose(kps, head_pitch_deg, params)
    if pose and (speed_mps is None or speed_mps < params.carry_min_speed_mps):
        return None
    return pose


def _carrying_pose(kps: Keypoints, head_pitch_deg: float | None, params: CarryParams) -> bool | None:
    c = params.min_keypoint_conf
    pose = _pose(kps, c)
    if pose is None:
        return None
    if head_pitch_deg is not None and head_pitch_deg <= -params.head_down_deg:
        return None  # two hands + eyes on them: a device (phone factor), not told apart from a load
    standing = _standing(kps, pose, params)
    if not standing:
        return standing  # seated (hands on the lap, on a keyboard): not carrying; no legs: can't tell
    s = pose.scale
    lw, rw = pose.wrists
    top = pose.sh_mid[1] + params.band_below_shoulder * s
    bottom = pose.hips[1] - params.band_above_hip * s
    if not all(top <= w[1] <= bottom for w in pose.wrists) or abs(lw[1] - rw[1]) > params.max_wrist_dy * s:
        return False
    if not all(_arm_bent(*arm, params) for arm in _arms(pose)):
        return False

    if pose.side_on_ratio < params.side_on_max_ratio:
        side = _facing_side(kps, pose, c)
        if side is None:
            return None
        return all(_reach(pose, w, side) >= params.side_min_reach for w in pose.wrists)

    if not _faces_camera(kps, pose, c):
        return None  # turned away: the hands in front are hidden
    if math.dist(lw, rw) < params.min_wrist_gap * s:
        return False  # clasped hands, a cup or a phone in both hands
    left = min(p[0] for p in pose.shoulders) - params.side_margin * s
    right = max(p[0] for p in pose.shoulders) + params.side_margin * s
    if not all(left <= w[0] <= right for w in pose.wrists):
        return False
    for shoulder, elbow, wrist in _arms(pose):
        own_side = math.copysign(1.0, shoulder[0] - pose.sh_mid[0])
        if (wrist[0] - pose.torso_x(wrist[1])) * own_side < -params.cross_tolerance * s:
            return False  # crossed arms
        half_width = abs(shoulder[0] - pose.sh_mid[0])
        if abs(elbow[0] - pose.torso_x(elbow[1])) > half_width + params.max_elbow_out * s:
            return False  # hands on the hips
    return True


def pushing_cart_frame(kps: Keypoints, speed_mps: float | None, params: CarryParams = CarryParams()) -> bool | None:
    """Both arms reaching forward and low on a handle, while walking."""
    c = params.min_keypoint_conf
    pose = _pose(kps, c)
    if pose is None or pose.side_on_ratio >= params.side_on_max_ratio:
        return None  # facing the camera, "ahead" is along the ray: can't tell
    side = _facing_side(kps, pose, c)
    if side is None:
        return None
    standing = _standing(kps, pose, params)
    if not standing:
        return standing
    s = pose.scale
    lw, rw = pose.wrists
    if abs(lw[1] - rw[1]) > params.max_wrist_dy * s:
        return False
    top = pose.hips[1] - params.cart_max_above_hip * s
    bottom = pose.hips[1] + params.cart_max_below_hip * s
    if not all(top <= w[1] <= bottom and _reach(pose, w, side) >= params.cart_min_reach for w in pose.wrists):
        return False
    for arm in _arms(pose):
        bend = _elbow_bend_deg(*arm)
        if bend is None or bend > params.cart_max_elbow_bend_deg:
            return False
        if _forearm_ratio(*arm) < params.foreshortened_forearm:
            return False
    if speed_mps is None or speed_mps < params.cart_min_speed_mps:
        return None  # the pose without walking: a railing, a counter - can't tell
    return True


def object_carry_frame(objects, params: CarryParams = CarryParams()) -> bool | None:
    """`objects` = detections near this person, each with `class_name` and
    `confidence` (or a (class_name, confidence) pair); None = no detector
    ran this frame."""
    if objects is None:
        return None
    for obj in objects:
        name, conf = (obj.class_name, obj.confidence) if hasattr(obj, "class_name") else obj
        if name in params.object_classes and conf >= params.object_min_conf:
            return True
    return False


def _either(a: bool | None, b: bool | None) -> bool | None:
    if a or b:
        return True
    if a is None and b is None:
        return None
    return False


class _HeldCue:
    """CueTimer whose run also needs the wrist distance to stay steady (a
    rigid object): a frame more than `max_spread` from the run's mean
    starts the run over from that frame."""

    def __init__(self, min_s: float, max_gap_s: float, max_spread: float):
        self.min_s, self.max_gap_s, self.max_spread = min_s, max_gap_s, max_spread
        self._timer = CueTimer(min_s, max_gap_s)
        self._last: float | None = None
        self._gaps: list[float] = []

    def update(self, t: float, cue: bool | None, gap: float | None = None) -> bool:
        if cue:
            if self._last is None or t - self._last > self.max_gap_s:
                self._gaps = []
            if gap is not None:
                if self._gaps and abs(gap - sum(self._gaps) / len(self._gaps)) > self.max_spread:
                    self._timer = CueTimer(self.min_s, self.max_gap_s)  # hands moved: not holding one thing
                    self._gaps = []
                self._gaps.append(gap)
            self._last = t
        return self._timer.update(t, cue)


class CarryDetector:
    """Per track_id: which of carrying / pushing_cart are active at a frame."""

    def __init__(self, params: CarryParams = CarryParams()):
        self.params = params
        self._cues: dict[int, tuple[_HeldCue, _HeldCue]] = {}

    def update(
        self,
        track_id: int,
        t: float,
        kps: Keypoints | None,
        head_pitch_deg: float | None,
        speed_mps: float | None,
        objects=None,
    ) -> tuple[str, ...]:
        p = self.params
        cues = self._cues.setdefault(
            track_id,
            (_HeldCue(p.carry_min_s, p.max_gap_s, p.max_gap_spread),
             _HeldCue(p.cart_min_s, p.max_gap_s, p.max_gap_spread)),
        )
        carry_kps = carrying_frame(kps, head_pitch_deg, speed_mps, p) if kps is not None else None
        push = pushing_cart_frame(kps, speed_mps, p) if kps is not None else None
        gap = wrist_gap(kps, p) if kps is not None and (carry_kps or push) else None
        factors = []
        if cues[0].update(t, _either(carry_kps, object_carry_frame(objects, p)), gap if carry_kps else None):
            factors.append(CARRYING)
        if cues[1].update(t, push, gap if push else None):
            factors.append(PUSHING_CART)
        return tuple(factors)

    def merge(self, young_id: int, survivor_id: int) -> None:
        young = self._cues.pop(young_id, None)
        if young is not None and survivor_id not in self._cues:
            self._cues[survivor_id] = young

    def prune(self, live_ids) -> None:
        for track_id in [t for t in self._cues if t not in live_ids]:
            del self._cues[track_id]

    def reset(self) -> None:
        self._cues.clear()
