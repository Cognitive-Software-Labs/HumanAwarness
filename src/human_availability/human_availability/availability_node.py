"""ROS2 node: per-person availability over time ("can the person react right
now?"), the second dimension of stage D (docs/context/availability.md).

Subscribes to human_awareness's PersonDetectionArray and republishes it, one
message out per message in with the same header, with `availability_value`,
`availability_confidence` and the active `availability_factors` (by name)
filled in for every tracked person. Factors so far: phone at the ear and
phone in hand (`phone.py`), carrying and pushing a cart (`carry.py`), being
in a conversation (`conversation.py`, from everyone in the message at once)
and being in a hurry (`hurry.py`). Time
comes from the header stamps; only an unstamped source (stamp 0) is timed
by arrival.
"""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from human_availability.adapters import STAMP_REORDERED, STAMP_RESTART, classify_stamp, head_pitch_deg, keypoints
from human_availability.availability import AvailabilityAggregator
from human_availability.carry import CARRYING, PUSHING_CART, CarryDetector, CarryParams
from human_availability.conversation import IN_CONVERSATION, ConversationDetector, ConversationParams, person_from_view
from human_availability.hurry import IN_HURRY, HurryDetector, HurryParams
from human_availability.objects import CELL_PHONE, ObjectDetector, StampedBuffer, objects_near_person
from human_availability.phone import PHONE_AT_EAR, PHONE_IN_HAND, PhoneDetector, PhoneParams, body_frame
from human_awareness_msgs.msg import PersonDetectionArray


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _stamp_ns(stamp) -> int:
    return stamp.sec * 1_000_000_000 + stamp.nanosec


# `distance_method` when gaze's distance/decision didn't run: no position.
_NO_DISTANCE = ("", "none")


def conversation_person(det, camera_yaw_deg: float):
    """Where a person stands and faces, or None (not seen this frame, no
    head pose, or no distance)."""
    if det.state != "ACTIVE" or not det.head_pose_valid or det.distance_method in _NO_DISTANCE or det.distance_m <= 0:
        return None
    return person_from_view(det.distance_m, det.bearing_deg, det.head_yaw_deg, camera_yaw_deg)


class AvailabilityNode(Node):
    def __init__(self):
        super().__init__("availability_node")
        defaults = PhoneParams()
        self.declare_parameter("input_topic", "human_awareness/awareness")
        self.declare_parameter("output_topic", "human_availability/people")
        self.declare_parameter("tau_availability_s", 4.0)
        self.declare_parameter("confidence_time_s", 2.0)
        self.declare_parameter("unknown_tau_s", 20.0)
        self.declare_parameter("init_value", 0.5)
        self.declare_parameter("free_value", 0.8)
        self.declare_parameter("weight_phone_at_ear", 0.5)
        self.declare_parameter("weight_phone_in_hand", 0.7)
        self.declare_parameter("weight_carrying", 0.3)
        self.declare_parameter("weight_pushing_cart", 0.4)
        self.declare_parameter("weight_in_conversation", 0.4)
        self.declare_parameter("weight_in_hurry", 0.5)
        for name in PhoneParams.__dataclass_fields__:
            self.declare_parameter(name, getattr(defaults, name))

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.phone_params = PhoneParams(**{name: float(p(name)) for name in PhoneParams.__dataclass_fields__})
        self.phones = PhoneDetector(self.phone_params)
        carry_defaults = CarryParams()
        for name in CarryParams.__dataclass_fields__:  # nested under carry: in the yaml
            default = getattr(carry_defaults, name)
            self.declare_parameter(f"carry.{name}", list(default) if isinstance(default, tuple) else default)
        self.carry = CarryDetector(CarryParams(**{
            name: type(getattr(carry_defaults, name))(p(f"carry.{name}")) for name in CarryParams.__dataclass_fields__
        }))
        self.conversation = ConversationDetector(self._nested_params("conversation", ConversationParams))
        self.hurry = HurryDetector(self._nested_params("hurry", HurryParams, skip=("place_walking_norms",)))
        self.aggregator = AvailabilityAggregator(
            weights={
                PHONE_AT_EAR: p("weight_phone_at_ear"),
                PHONE_IN_HAND: p("weight_phone_in_hand"),
                CARRYING: p("weight_carrying"),
                PUSHING_CART: p("weight_pushing_cart"),
                IN_CONVERSATION: p("weight_in_conversation"),
                IN_HURRY: p("weight_in_hurry"),
            },
            tau_s=p("tau_availability_s"),
            confidence_time_s=p("confidence_time_s"),
            unknown_tau_s=p("unknown_tau_s"),
            init_value=p("init_value"),
            free_value=p("free_value"),
        )
        self._setup_object_detection()
        self._newest_stamp_s: float | None = None
        self.pub = self.create_publisher(PersonDetectionArray, p("output_topic"), 10)
        self.sub = self.create_subscription(PersonDetectionArray, p("input_topic"), self._on_people, 10)
        self.get_logger().info(
            f"Subscribed to '{p('input_topic')}', publishing availability on '{p('output_topic')}'; "
            f"factor weights {self.aggregator.weights}"
        )

    def _nested_params(self, prefix: str, cls, skip=()):
        """A params dataclass from `<prefix>.<field>` ROS parameters (the
        yaml's `<prefix>:` section), its defaults where unset."""
        defaults = cls()
        values = {}
        for name in cls.__dataclass_fields__:
            if name in skip:
                continue
            default = getattr(defaults, name)
            self.declare_parameter(f"{prefix}.{name}", default)
            values[name] = type(default)(self.get_parameter(f"{prefix}.{name}").value)
        return cls(**values)

    def _setup_object_detection(self) -> None:
        """Optional (`object_detection`, default off): a YOLO detect model on
        the camera image, paired with each people message by exact header
        stamp. A "cell phone" box at a hand shortens the phone cues' hold;
        no box changes nothing. Off, or weights missing: no image
        subscription, keypoints only."""
        self.declare_parameter("object_detection", False)
        self.declare_parameter("object_weights", "")  # an existing YOLO detect .pt (e.g. yolo26n.pt); never downloaded
        self.declare_parameter("object_classes", [CELL_PHONE])
        self.declare_parameter("object_min_confidence", 0.25)
        self.declare_parameter("object_imgsz", 640)
        self.declare_parameter("object_device", "")  # "" = Ultralytics' choice
        self.declare_parameter("object_max_dist", 0.4)  # a box this many body units from a wrist is in the hand
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("image_buffer_size", 60)
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.object_detector = None
        if not p("object_detection"):
            return
        try:
            self.object_detector = ObjectDetector(
                p("object_weights"), classes=tuple(p("object_classes")), min_confidence=p("object_min_confidence"),
                imgsz=p("object_imgsz"), device=p("object_device") or None,
            )
        except (FileNotFoundError, ValueError, ImportError) as exc:
            self.get_logger().error(f"Object detection disabled: {exc}")
            return
        from cv_bridge import CvBridge  # only needed with a detector
        from sensor_msgs.msg import Image

        self.bridge = CvBridge()
        self.images = StampedBuffer(p("image_buffer_size"))
        self.image_sub = self.create_subscription(
            Image, p("image_topic"), lambda msg: self.images.add(_stamp_ns(msg.header.stamp), msg), 30
        )
        self.get_logger().info(f"Object detection on '{p('image_topic')}': {list(p('object_classes'))}")

    def _detect_objects(self, stamp):
        """Detections on this message's frame, or None (detector off, or no
        image with this stamp: dropped, or not yet received)."""
        if self.object_detector is None:
            return None
        stamp_ns = _stamp_ns(stamp)
        image = self.images.newest() if stamp_ns == 0 else self.images.pop_match(stamp_ns)
        if image is None:
            self.get_logger().warning(
                "No camera image with this people message's stamp - no object detection on it",
                throttle_duration_sec=5.0,
            )
            return None
        objects = self.object_detector.detect(self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8"))
        self.get_logger().debug(f"Objects on this frame: {[(o.class_name, round(o.confidence, 2)) for o in objects]}")
        return objects

    def _near_objects(self, objects, kps):
        """Detected objects at this person's hands, or None (can't tell)."""
        if objects is None or kps is None:
            return None
        body = body_frame(kps, self.phone_params.min_keypoint_conf)
        if body is None:
            return None
        return objects_near_person(objects, kps, body[3], self.get_parameter("object_max_dist").value,
                                   min_keypoint_conf=self.phone_params.min_keypoint_conf)

    def _message_time_s(self, stamp) -> float:
        if stamp.sec == 0 and stamp.nanosec == 0:
            self.get_logger().warning(
                "Input header stamps are unset (0) - timing availability by message arrival instead", once=True
            )
            return self.get_clock().now().nanoseconds * 1e-9
        return _stamp_s(stamp)

    def _on_people(self, msg: PersonDetectionArray) -> None:
        stamp_s = self._message_time_s(msg.header.stamp)
        order = classify_stamp(stamp_s, self._newest_stamp_s)
        if order == STAMP_REORDERED:
            self.get_logger().warning("Dropping a message delivered out of order", throttle_duration_sec=5.0)
            return
        if order == STAMP_RESTART:
            self.get_logger().warning("Header stamp went back - the source restarted, resetting availability")
            self.aggregator.reset()
            self.phones.reset()
            self.carry.reset()
            self.conversation.reset()
            self.hurry.reset()
        self._newest_stamp_s = stamp_s

        objects = self._detect_objects(msg.header.stamp)
        tracked_ids = {det.track_id for det in msg.detections if det.track_id >= 0}
        for det in msg.detections:
            for young_id in det.merged_track_ids:
                if young_id not in tracked_ids:
                    self.phones.merge(young_id, det.track_id)
                    self.carry.merge(young_id, det.track_id)
                    self.conversation.merge(young_id, det.track_id)
                    self.hurry.merge(young_id, det.track_id)
                    self.aggregator.merge(young_id, det.track_id)
        camera_yaw_deg = self.conversation.params.camera_yaw_deg
        in_conversation = self.conversation.update(stamp_s, {
            det.track_id: conversation_person(det, camera_yaw_deg) for det in msg.detections if det.track_id >= 0
        })
        for det in msg.detections:
            if det.track_id < 0:
                continue
            kps = keypoints(det)
            near_objects = self._near_objects(objects, kps)  # None: no detector / can't tell
            phone_seen = None if near_objects is None else any(o.class_name == CELL_PHONE for o in near_objects)
            factors = self.phones.update(det.track_id, stamp_s, kps, head_pitch_deg(det), phone_seen)
            speed = det.speed_mps if det.velocity_valid else None
            # a suitcase at the hands counts as carrying once "suitcase" is in object_classes
            factors += self.carry.update(det.track_id, stamp_s, kps, head_pitch_deg(det), speed, near_objects)
            factors += in_conversation.get(det.track_id, ())
            factors += self.hurry.update(det.track_id, stamp_s, speed, det.velocity_std_mps if det.velocity_valid else None)
            judged = kps is not None and body_frame(kps, self.phone_params.min_keypoint_conf) is not None
            estimate = self.aggregator.observe(det.track_id, stamp_s, factors if judged else None)
            det.availability_value = estimate.value
            det.availability_confidence = estimate.confidence
            det.availability_factors = list(estimate.factors)
        self.aggregator.prune(tracked_ids)
        self.phones.prune(tracked_ids)
        self.carry.prune(tracked_ids)
        self.conversation.prune(tracked_ids)
        self.hurry.prune(tracked_ids)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = AvailabilityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C / SIGINT from ros2 launch
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
