"""Phone use from body keypoints and head pitch (requirement AV-2).

Two cues, each first decided per frame (True / False / None = can't tell)
and then held over time per person, so a hand brushing past the face or a
glance down doesn't count:

- **phone at the ear**: one wrist held against the side of the head, at
  cheek/jaw height, on an arm with the elbow down and the forearm roughly
  vertical (`_wrist_at_head` and `_arm_holds_up` list the checks). Each
  check removes a pose that put a wrist near an ear on real footage without
  a phone: a fist raised beside the head, a hand at the glasses or on the
  chin, hands on top of or behind the head, an arm round someone's
  shoulders, hidden hands guessed at the shoulders of a person seen from
  behind. A wave is the opposite (the hand well clear of the head, see
  human_awareness.gestures); scratching the head or fixing hair is brief,
  hence `at_ear_min_s`.
- **phone in hand**: a wrist in front of the torso (between the shoulders,
  from chest height down to the lap) on a bent arm, while the head is
  pitched down. The bent arm is what tells it from hands simply hanging at
  the sides, which overlap the torso in a frontal view: the elbow bent by
  `min_elbow_bend_deg` in the image, or the forearm foreshortened to under
  `foreshortened_forearm` of the upper arm (pointing at the camera, as when
  holding a phone in the lap).

Sizes are in body units, not pixels: `scale` is the shoulder width, or 0.77
of the shoulder-to-hip length when that is larger (a person turned side-on
has narrow shoulders in the image but the same torso length; 0.40 / 0.52 m
are the adult priors trajectory uses).

Head pitch is human_head_pose's, relative to the camera-to-head ray (+ =
up), so "down" is down relative to looking at the camera: with the camera
near eye height that is close to down from level. On the R1 footage a head
bent over a phone read -20 to -40.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

NOSE, LEFT_EAR, RIGHT_EAR = 0, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12

PHONE_AT_EAR = "phone_at_ear"
PHONE_IN_HAND = "phone_in_hand"

# shoulder width / torso length of an average adult (0.40 m / 0.52 m)
_SHOULDER_PER_TORSO = 0.40 / 0.52


@dataclass(frozen=True)
class PhoneParams:
    min_keypoint_conf: float = 0.4
    ear_max_dist: float = 0.6  # wrist within this many body units of an ear (or 1.5x that of the nose, no ears)
    wrist_above_shoulder: float = 0.05  # ...at least this far above the shoulder line
    wrist_from_shoulder: float = 0.22  # ...at least this far from its own shoulder (not a hidden hand guessed there)
    wrist_below_ear: float = 0.05  # ...and at least this far below the ears (not on top of / behind the head)
    face_min_frac: float = 0.3  # ...sideways from the face centre at least this fraction of the way to the ear
    beyond_ear_max: float = 0.15  # ...and at most this far out beyond the ear (against the head, not beside it)
    head_half_width: float = 0.2  # face centre to ear, when no ear is seen (adult head ~16 cm / shoulders ~40 cm)
    far_wrist_min_conf: float = 0.6  # side-on: a far-arm wrist at the face below this is ignored (a guess)
    min_head_half_width: float = 0.1  # floor for a measured half-width (a head seen nearly side-on or from behind)
    elbow_max_above_shoulder: float = 0.25  # the holding arm's elbow at most this far above the shoulder line
    elbow_max_behind: float = 0.15  # ...and, side-on, at most this far behind the shoulders
    forearm_max_tilt_deg: float = 50.0  # ...and its forearm pointing up within this of vertical
    lap_below_hip: float = 0.5  # "in front of the torso" reaches this many body units below the hips
    side_margin: float = 0.25  # ...and this far beyond either shoulder sideways
    min_elbow_bend_deg: float = 45.0  # the arm holding it is bent at least this much in the image...
    foreshortened_forearm: float = 0.6  # ...or its forearm is under this fraction of the upper arm (toward the camera)
    head_down_deg: float = 20.0  # head pitch at most -this (ray-relative) counts as looking down
    at_ear_min_s: float = 1.5  # held this long before it counts
    in_hand_min_s: float = 1.0
    max_gap_s: float = 0.5  # a run survives frames without the cue up to this long
    confirmed_min_s: float = 0.5  # hold needed instead when a phone box was seen at the hand during the run


Keypoints = list  # COCO-17 [(x, y, confidence)]


def _point(kps: Keypoints, i: int, min_conf: float):
    if i < len(kps) and kps[i][2] >= min_conf:
        return kps[i][0], kps[i][1]
    return None


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def body_frame(kps: Keypoints, min_conf: float):
    """(left shoulder, right shoulder, hip midpoint or None, scale in px) or
    None when the shoulders aren't both seen - then nothing here can be
    judged."""
    ls, rs = _point(kps, LEFT_SHOULDER, min_conf), _point(kps, RIGHT_SHOULDER, min_conf)
    if ls is None or rs is None:
        return None
    lh, rh = _point(kps, LEFT_HIP, min_conf), _point(kps, RIGHT_HIP, min_conf)
    hips = _mid(lh, rh) if lh is not None and rh is not None else None
    scale = math.dist(ls, rs)
    if hips is not None:
        scale = max(scale, _SHOULDER_PER_TORSO * math.dist(_mid(ls, rs), hips))
    if scale <= 0.0:
        return None
    return ls, rs, hips, scale


class _Head(NamedTuple):
    ears: dict  # {LEFT_EAR: (x, y) or None, RIGHT_EAR: ...}
    nose: tuple | None
    centre_x: float  # the face centre
    half_width: float  # px
    facing: int  # side-on head (one ear + nose): +1 face toward +x, -1 toward -x; else 0


def _head(kps: Keypoints, scale: float, params: PhoneParams) -> "_Head | None":
    """Where the ears and the face are, or None when no part of the head
    is seen.

    The face centre is the nose (else the middle of the two ears, a head
    seen from behind). The half-width is half the ear-to-ear distance, or
    the visible ear's offset from the nose (a head side-on), at least
    `min_head_half_width`; with no ear seen, `head_half_width`. One ear and
    no nose (a head turned away): centred on that ear with `head_half_width`
    and no inner limit, the face's side being unknown."""
    c = params.min_keypoint_conf
    ears = {i: _point(kps, i, c) for i in (LEFT_EAR, RIGHT_EAR)}
    seen = [e for e in ears.values() if e is not None]
    nose = _point(kps, NOSE, c)
    facing = 0
    if not seen and nose is None:
        return None
    if len(seen) == 2:
        centre_x = nose[0] if nose is not None else (seen[0][0] + seen[1][0]) / 2.0
        half_width = abs(seen[0][0] - seen[1][0]) / 2.0
    elif seen and nose is not None:
        centre_x, half_width = nose[0], abs(seen[0][0] - nose[0])
        facing = 1 if nose[0] > seen[0][0] else -1
    elif nose is not None:
        return _Head(ears, nose, nose[0], params.head_half_width * scale, 0)
    else:  # one ear, no nose (head turned away): measure from that ear, face side unknown
        return _Head(ears, None, seen[0][0], params.head_half_width * scale, 0)
    return _Head(ears, nose, centre_x, max(half_width, params.min_head_half_width * scale), facing)


def _wrist_at_head(wrist, target, nose_only: bool, head: _Head, shoulder, shoulder_y: float, scale: float,
                   params: PhoneParams) -> bool:
    """The wrist where a hand holding a phone to the ear `target` puts it:

    - near the ear (`ear_max_dist`; 1.5x that of the nose standing in for
      unseen ears), between the shoulder line (`wrist_above_shoulder`) and a
      little below the ear (`wrist_below_ear`): the hand holds the phone's
      lower end, so the wrist is at cheek/jaw height; a hand on top of or
      behind the head is higher;
    - at least `wrist_from_shoulder` from its own shoulder: seen from behind,
      the wrists of hands hidden in front (typing) are guessed on the
      shoulders;
    - beside the face, not in front of it: sideways from the face centre at
      least `face_min_frac` of the way to the ear (a hand on the chin or
      mouth, at the eyes or glasses is closer to the centre), and no farther
      out than the ear plus `beyond_ear_max` (a fist raised beside the head,
      a hand on someone else's shoulder, guessed wrists of hidden hands at
      the shoulders)."""
    if math.dist(wrist, target) > params.ear_max_dist * scale * (1.5 if nose_only else 1.0):
        return False
    if not (target[1] + params.wrist_below_ear * scale <= wrist[1] <= shoulder_y - params.wrist_above_shoulder * scale):
        return False
    if math.dist(wrist, shoulder) < params.wrist_from_shoulder * scale:
        return False
    side = abs(wrist[0] - head.centre_x)
    inner = params.face_min_frac * head.half_width if head.nose is not None else 0.0
    return inner <= side <= head.half_width + params.beyond_ear_max * scale


def _arm_holds_up(shoulder_x: float, shoulder_y: float, elbow, wrist, head: _Head, scale: float,
                  params: PhoneParams) -> bool:
    """The arm under that wrist is shaped like one holding a phone: the elbow
    not well above the shoulders (`elbow_max_above_shoulder`; a stretch or a
    hand behind the head raises it), nor behind the body in a side-on view
    (`elbow_max_behind`: a hand at the back of the head or neck), and the
    forearm pointing up within `forearm_max_tilt_deg` of vertical (an arm
    over a shoulder is level)."""
    if elbow[1] < shoulder_y - params.elbow_max_above_shoulder * scale:
        return False
    if head.facing and (elbow[0] - shoulder_x) * head.facing < -params.elbow_max_behind * scale:
        return False
    up = elbow[1] - wrist[1]  # image y grows downward
    if up <= 0.0:
        return False
    return math.degrees(math.atan2(abs(wrist[0] - elbow[0]), up)) <= params.forearm_max_tilt_deg


_ARMS = ((LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_EAR, RIGHT_EAR),
         (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_EAR, LEFT_EAR))


def phone_at_ear_frame(kps: Keypoints, params: PhoneParams = PhoneParams()) -> bool | None:
    """True: one hand held at its own side's ear the way a phone is.

    - Each wrist is measured against its own ear (left wrist, left ear).
      With that ear unseen but the other one seen, the head is side-on and
      this is the far arm: a far-side hand at the face can't be told from
      one at the hidden ear (None), and it also can't be the near ear's
      phone (reaching across the head). Only a confidently seen far wrist
      (`far_wrist_min_conf`) counts: a low-confidence one is usually a copy
      of the near wrist.
    - Both hands at the head is not a call (hands over the face or mouth,
      both hands on the head, fixing hair).
    - None: no wrist seen, no face to measure against, a far-side hand at
      the face, or the hand at the ear on an arm whose elbow isn't seen."""
    c = params.min_keypoint_conf
    body = body_frame(kps, c)
    if body is None:
        return None
    ls, rs, _hips, scale = body
    head = _head(kps, scale, params)
    if head is None:
        return None
    shoulder_x, shoulder_y = _mid(ls, rs)
    wrists_seen, at_head, unsure = 0, [], False
    for shoulder_i, elbow_i, wrist_i, own_ear_i, other_ear_i in _ARMS:
        wrist = _point(kps, wrist_i, c)
        if wrist is None:
            continue
        wrists_seen += 1
        own, other = head.ears[own_ear_i], head.ears[other_ear_i]
        shoulder = ls if shoulder_i == LEFT_SHOULDER else rs
        if own is not None:
            if _wrist_at_head(wrist, own, False, head, shoulder, shoulder_y, scale, params):
                at_head.append((_point(kps, elbow_i, c), wrist))
        elif other is not None:  # side-on, far arm
            if kps[wrist_i][2] >= params.far_wrist_min_conf:
                unsure = unsure or _wrist_at_head(wrist, other, False, head, shoulder, shoulder_y, scale, params)
        elif _wrist_at_head(wrist, head.nose, True, head, shoulder, shoulder_y, scale, params):
            at_head.append((_point(kps, elbow_i, c), wrist))
    if not wrists_seen:
        return None
    if len(at_head) == 2:
        return False
    if unsure:
        return None
    if not at_head:
        return False
    elbow, wrist = at_head[0]
    if elbow is None:
        return None
    return _arm_holds_up(shoulder_x, shoulder_y, elbow, wrist, head, scale, params)


def phone_in_hand_frame(
    kps: Keypoints, head_pitch_deg: float | None, params: PhoneParams = PhoneParams()
) -> bool | None:
    body = body_frame(kps, params.min_keypoint_conf)
    if body is None or head_pitch_deg is None:
        return None
    if head_pitch_deg > -params.head_down_deg:
        return False  # not looking down: whatever the hands hold, not using it
    ls, rs, hips, scale = body
    c = params.min_keypoint_conf
    arms = []
    for shoulder, elbow_i, wrist_i in ((ls, LEFT_ELBOW, LEFT_WRIST), (rs, RIGHT_ELBOW, RIGHT_WRIST)):
        elbow, wrist = _point(kps, elbow_i, c), _point(kps, wrist_i, c)
        if elbow is not None and wrist is not None:
            arms.append((shoulder, elbow, wrist))
    if not arms:
        return None  # head down, hands or elbows hidden (behind a desk, in the lap): can't tell
    top = (ls[1] + rs[1]) / 2.0
    bottom = (hips[1] if hips is not None else top + 1.3 * scale) + params.lap_below_hip * scale
    left = min(ls[0], rs[0]) - params.side_margin * scale
    right = max(ls[0], rs[0]) + params.side_margin * scale
    return any(
        top <= w[1] <= bottom and left <= w[0] <= right and _arm_bent(s, e, w, params) for s, e, w in arms
    )


def _arm_bent(shoulder, elbow, wrist, params: PhoneParams) -> bool:
    upper = (elbow[0] - shoulder[0], elbow[1] - shoulder[1])
    fore = (wrist[0] - elbow[0], wrist[1] - elbow[1])
    lu, lf = math.hypot(*upper), math.hypot(*fore)
    if lu <= 0.0:
        return False
    if lf < params.foreshortened_forearm * lu:
        return True
    cos = (upper[0] * fore[0] + upper[1] * fore[1]) / (lu * lf)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos)))) >= params.min_elbow_bend_deg


class CueTimer:
    """A per-frame cue held over time: active once it has been seen for
    `min_s` with no gap longer than `max_gap_s`, and off as soon as a gap
    gets longer than that. Frames that can't tell (None) and frames without
    the cue both count as gap - they never extend a run.

    A run confirmed by other evidence (a phone box at the hand on one of its
    frames) needs only `confirmed_min_s`. Without confirmation nothing
    changes: a missing box never shortens or ends a run."""

    def __init__(self, min_s: float, max_gap_s: float, confirmed_min_s: float | None = None):
        self.min_s, self.max_gap_s = min_s, max_gap_s
        self.confirmed_min_s = min_s if confirmed_min_s is None else min(confirmed_min_s, min_s)
        self._start: float | None = None
        self._last: float | None = None
        self._confirmed = False

    def update(self, t: float, cue: bool | None, confirmed: bool = False) -> bool:
        if cue:
            if self._last is None or t - self._last > self.max_gap_s:
                self._start = t
                self._confirmed = False
            self._last = t
            self._confirmed = self._confirmed or confirmed
        return self.active(t)

    def active(self, t: float) -> bool:
        if self._last is None or t - self._last > self.max_gap_s:
            return False
        return self._last - self._start >= (self.confirmed_min_s if self._confirmed else self.min_s)


class PhoneDetector:
    """Per track_id: which phone factors are active at a frame.

    `phone_seen` is optional evidence from an object detector (objects.py):
    True when a "cell phone" box is at one of the person's hands this frame,
    False / None otherwise. It only shortens the hold of a cue the keypoints
    already show (`confirmed_min_s`); it never creates a cue, and no box
    never vetoes one (a hand around a phone at the ear hides it)."""

    def __init__(self, params: PhoneParams = PhoneParams()):
        self.params = params
        self._timers: dict[int, tuple[CueTimer, CueTimer]] = {}

    def update(self, track_id: int, t: float, kps: Keypoints | None, head_pitch_deg: float | None,
               phone_seen: bool | None = None) -> tuple[str, ...]:
        p = self.params
        timers = self._timers.setdefault(
            track_id,
            (CueTimer(p.at_ear_min_s, p.max_gap_s, p.confirmed_min_s),
             CueTimer(p.in_hand_min_s, p.max_gap_s, p.confirmed_min_s)),
        )
        at_ear = phone_at_ear_frame(kps, self.params) if kps is not None else None
        in_hand = phone_in_hand_frame(kps, head_pitch_deg, self.params) if kps is not None else None
        factors = []
        if timers[0].update(t, at_ear, bool(phone_seen)):
            factors.append(PHONE_AT_EAR)
        if timers[1].update(t, in_hand, bool(phone_seen)):
            factors.append(PHONE_IN_HAND)
        return tuple(factors)

    def merge(self, young_id: int, survivor_id: int) -> None:
        young = self._timers.pop(young_id, None)
        if young is not None and survivor_id not in self._timers:
            self._timers[survivor_id] = young

    def prune(self, live_ids) -> None:
        for track_id in [t for t in self._timers if t not in live_ids]:
            del self._timers[track_id]

    def reset(self) -> None:
        self._timers.clear()
