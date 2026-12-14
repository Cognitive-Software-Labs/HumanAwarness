"""The run's ROS messages other than video, as a rosbag (MCAP, zstd) in
`<run>/bag/`: tf, odometry, the robot's plan, camera_info and every
stage's PersonDetectionArray output. With these a recorded run can be
replayed through any stage that doesn't need the image - trajectory
(needs tf and the plan), awareness - which the video alone can't do.

Topics are subscribed as they appear (a planner may start after the
recorder), with their publishers' QoS, and written as raw CDR - nothing is
deserialized, so this costs the recorder almost nothing.
"""

from pathlib import Path

import rosbag2_py
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

BAG_DIR = "bag"
# zstd per chunk while writing: the bag needs no compression step later.
STORAGE_PRESET = "zstd_fast"


def sibling_camera_info_topic(image_topic: str) -> str:
    """/ns/image_raw -> /ns/camera_info (image_transport's convention, as in
    human_head_pose.camera_info_source)."""
    namespace, _, _ = image_topic.rpartition("/")
    return f"{namespace}/camera_info" if "/" in image_topic else "camera_info"


def subscription_qos(publisher_infos, topic: str) -> QoSProfile:
    """Compatible with every publisher: best effort if any of them is, and
    transient local (to get what was published before the recorder
    subscribed, e.g. /tf_static) only if all of them are."""
    profiles = [info.qos_profile for info in publisher_infos]
    best_effort = any(p.reliability == ReliabilityPolicy.BEST_EFFORT for p in profiles)
    latched = topic == "/tf_static" or (
        bool(profiles) and all(p.durability == DurabilityPolicy.TRANSIENT_LOCAL for p in profiles)
    )
    return QoSProfile(
        depth=100,
        reliability=ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if latched else DurabilityPolicy.VOLATILE,
    )


class TopicBag:
    """Records the given topics (names resolved by the caller) to
    `<run_dir>/bag/`. Call `discover()` periodically to pick up topics
    that start publishing later; `close()` once at shutdown."""

    def __init__(self, node: Node, run_dir: Path, topics: list[str]):
        self._node = node
        self._wanted = list(dict.fromkeys(topics))  # keep order, drop duplicates
        self._recorded: dict[str, str] = {}  # topic -> type
        self._subscriptions = []
        self.messages = 0
        self._writer = rosbag2_py.SequentialWriter()
        self._writer.open(
            rosbag2_py.StorageOptions(
                uri=str(run_dir / BAG_DIR), storage_id="mcap", storage_preset_profile=STORAGE_PRESET
            ),
            rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
        )
        self._closed = False

    @property
    def recorded_topics(self) -> dict[str, str]:
        return dict(self._recorded)

    @property
    def missing_topics(self) -> list[str]:
        return [t for t in self._wanted if t not in self._recorded]

    def discover(self) -> list[str]:
        """Subscribes to every wanted topic that now has a publisher; returns
        the newly recorded ones."""
        if self._closed:
            return []
        types = dict(self._node.get_topic_names_and_types())
        added = []
        for topic in self.missing_topics:
            if not types.get(topic):
                continue
            publishers = self._node.get_publishers_info_by_topic(topic)
            if not publishers:
                continue
            msg_type_name = types[topic][0]
            msg_class = _message_class(msg_type_name)
            if msg_class is None:
                continue
            qos = subscription_qos(publishers, topic)
            self._writer.create_topic(
                rosbag2_py.TopicMetadata(
                    id=len(self._recorded), name=topic, type=msg_type_name, serialization_format="cdr",
                    # `ros2 bag play` republishes with this, e.g. /tf_static latched again.
                    offered_qos_profiles=[_bag_qos(qos)],
                )
            )
            self._subscriptions.append(
                self._node.create_subscription(
                    msg_class, topic, lambda data, t=topic: self._write(t, data), qos, raw=True,
                )
            )
            self._recorded[topic] = msg_type_name
            added.append(topic)
        return added

    def _write(self, topic: str, data: bytes) -> None:
        if self._closed:
            return
        self._writer.write(topic, data, self._node.get_clock().now().nanoseconds)
        self.messages += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for subscription in self._subscriptions:
            self._node.destroy_subscription(subscription)
        self._writer.close()  # flushes and writes metadata.yaml


def _bag_qos(qos: QoSProfile):
    bag_qos = rosbag2_py._storage.QoS(qos.depth)
    bag_qos = bag_qos.best_effort() if qos.reliability == ReliabilityPolicy.BEST_EFFORT else bag_qos.reliable()
    if qos.durability == DurabilityPolicy.TRANSIENT_LOCAL:
        return bag_qos.transient_local()
    return bag_qos.durability_volatile()


def _message_class(type_name: str):
    from rosidl_runtime_py.utilities import get_message

    try:
        return get_message(type_name)
    except (AttributeError, ModuleNotFoundError, ValueError):
        return None
