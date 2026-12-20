"""PersonDetection -> the inputs of the phone cues, and a message's stamp
order. Only an ACTIVE track describes this frame: LOST_* tracks carry the
keypoints of their last match, so they are "can't judge", never evidence."""

ACTIVE = "ACTIVE"

# A stamp more than this far behind the newest one means the source
# restarted (a looping bag); anything closer is a message out of order.
RESTART_JUMP_S = 1.0
STAMP_ADVANCE, STAMP_REORDERED, STAMP_RESTART = "advance", "reordered", "restart"


def classify_stamp(stamp_s: float, newest_s: float | None) -> str:
    if newest_s is None or stamp_s >= newest_s:
        return STAMP_ADVANCE
    return STAMP_RESTART if newest_s - stamp_s > RESTART_JUMP_S else STAMP_REORDERED


def keypoints(det) -> list | None:
    """COCO-17 [(x, y, confidence)] for an ACTIVE track, else None."""
    if det.state != ACTIVE or not det.keypoints:
        return None
    return [(k.x, k.y, k.confidence) for k in det.keypoints]


def head_pitch_deg(det) -> float | None:
    return float(det.head_pitch_deg) if det.state == ACTIVE and det.head_pose_valid else None
