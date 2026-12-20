"""Optional object detection for availability: COCO objects from an
Ultralytics YOLO *detect* model, and which of them belong to a person.

Used to confirm the phone cues (COCO "cell phone"); the same detector can be
asked for other COCO classes ("backpack", "handbag", "suitcase", ...).

The weights are never downloaded here: `ObjectDetector` needs a weights file
that already exists (e.g. yolo26n.pt, ~5 MB, placed by hand). Ultralytics
would otherwise fetch a missing file from the internet at start-up.

A detector is optional evidence only. No box near a hand is not "no phone":
a hand around a phone at the ear hides most of it, and a phone is small at
a few metres.
"""

import math
import os
from collections import deque
from dataclasses import dataclass

LEFT_WRIST, RIGHT_WRIST = 9, 10
CELL_PHONE = "cell phone"


@dataclass(frozen=True)
class DetectedObject:
    class_name: str  # COCO name, e.g. "cell phone"
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # pixels


class ObjectDetector:
    """Ultralytics YOLO detect model restricted to `classes` (COCO names)."""

    def __init__(self, weights_path: str, classes=(CELL_PHONE,), min_confidence: float = 0.25,
                 imgsz: int = 640, device: str | None = None):
        if not weights_path or not os.path.isfile(os.path.expanduser(weights_path)):
            raise FileNotFoundError(
                f"object detection weights '{weights_path}' not found (a YOLO detect model, e.g. yolo26n.pt; "
                "not downloaded automatically)"
            )
        from ultralytics import YOLO  # heavy import, only when enabled

        self.model = YOLO(os.path.expanduser(weights_path))
        names = self.model.names  # {class id: name}
        by_name = {name: i for i, name in names.items()}
        missing = [c for c in classes if c not in by_name]
        if missing:
            raise ValueError(f"classes {missing} not in the model's classes (is '{weights_path}' a COCO detect model?)")
        self._class_ids = [by_name[c] for c in classes]
        self._names = names
        self.min_confidence, self.imgsz, self.device = min_confidence, imgsz, device

    def detect(self, image_bgr) -> list[DetectedObject]:
        result = self.model.predict(
            image_bgr, imgsz=self.imgsz, conf=self.min_confidence, classes=self._class_ids,
            device=self.device, verbose=False,
        )[0]
        boxes = result.boxes
        return [
            DetectedObject(self._names[int(c)], float(p), tuple(float(v) for v in xyxy))
            for xyxy, p, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]


def _distance_to_box(point, box) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - point[0], 0.0, point[0] - x2)
    dy = max(y1 - point[1], 0.0, point[1] - y2)
    return math.hypot(dx, dy)


def objects_near_person(objects, keypoints, scale: float, max_dist: float = 0.4,
                        points=(LEFT_WRIST, RIGHT_WRIST), min_keypoint_conf: float = 0.4,
                        class_name: str | None = None) -> list[DetectedObject] | None:
    """The objects whose box is within `max_dist` body units (`scale` px each)
    of one of the person's `points` (COCO-17 indices; default the wrists: a
    held object). None when none of those keypoints is seen: can't tell."""
    seen = [(keypoints[i][0], keypoints[i][1]) for i in points
            if i < len(keypoints) and keypoints[i][2] >= min_keypoint_conf]
    if not seen:
        return None
    reach = max_dist * scale
    return [
        o for o in objects
        if (class_name is None or o.class_name == class_name)
        and min(_distance_to_box(p, o.bbox_xyxy) for p in seen) <= reach
    ]


class StampedBuffer:
    """The last `maxlen` items (camera images), looked up by exact header
    stamp, as human_visualization pairs images with detections: every node
    in the chain copies the image's header onto its output, so a people
    message has its frame's stamp but arrives later by the pipeline's
    processing time, which the buffer has to cover (60 frames = 2 s at
    30 fps)."""

    def __init__(self, maxlen: int):
        self._items: deque = deque(maxlen=max(1, maxlen))

    def add(self, stamp_ns: int, item) -> None:
        self._items.append((stamp_ns, item))

    def newest(self):
        return self._items[-1][1] if self._items else None

    def pop_match(self, stamp_ns: int):
        """The item with exactly this stamp, or None. Older items are dropped
        too: people messages arrive in order."""
        for i, (s, item) in enumerate(self._items):
            if s == stamp_ns:
                for _ in range(i + 1):
                    self._items.popleft()
                return item
            if s > stamp_ns:
                break
        return None
