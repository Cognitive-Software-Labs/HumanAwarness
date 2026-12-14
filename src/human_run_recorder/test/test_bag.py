import time
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
rosbag2_py = pytest.importorskip("rosbag2_py")

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from human_run_recorder.bag import BAG_DIR, TopicBag, sibling_camera_info_topic, subscription_qos  # noqa: E402


def pub(reliability, durability):
    return SimpleNamespace(qos_profile=QoSProfile(depth=10, reliability=reliability, durability=durability))


def test_camera_info_next_to_the_image():
    assert sibling_camera_info_topic("/camera/image_raw") == "/camera/camera_info"
    assert sibling_camera_info_topic("/r1/front/image") == "/r1/front/camera_info"


def test_qos_accepts_every_publisher():
    reliable = pub(ReliabilityPolicy.RELIABLE, DurabilityPolicy.VOLATILE)
    sensor = pub(ReliabilityPolicy.BEST_EFFORT, DurabilityPolicy.VOLATILE)
    latched = pub(ReliabilityPolicy.RELIABLE, DurabilityPolicy.TRANSIENT_LOCAL)
    assert subscription_qos([reliable], "/odom").reliability == ReliabilityPolicy.RELIABLE
    assert subscription_qos([reliable, sensor], "/odom").reliability == ReliabilityPolicy.BEST_EFFORT
    assert subscription_qos([latched], "/plan").durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert subscription_qos([latched, reliable], "/plan").durability == DurabilityPolicy.VOLATILE
    assert subscription_qos([], "/tf_static").durability == DurabilityPolicy.TRANSIENT_LOCAL


@pytest.fixture
def node():
    rclpy.init()
    n = rclpy.create_node("test_bag_recorder")
    yield n
    n.destroy_node()
    rclpy.try_shutdown()


def spin(node, seconds):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


def test_records_topics_that_appear_later_and_lists_the_rest(node, tmp_path):
    bag = TopicBag(node, tmp_path, ["/test_bag/late", "/test_bag/never"])
    assert bag.discover() == []  # nothing publishes yet

    publisher = node.create_publisher(String, "/test_bag/late", 10)
    spin(node, 0.3)
    assert bag.discover() == ["/test_bag/late"]
    spin(node, 0.3)
    for i in range(5):
        publisher.publish(String(data=f"m{i}"))
        spin(node, 0.05)
    spin(node, 0.3)
    bag.close()

    assert bag.missing_topics == ["/test_bag/never"]
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(tmp_path / BAG_DIR), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    got = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        got.append((topic, deserialize_message(data, String).data))
    assert got == [("/test_bag/late", f"m{i}") for i in range(5)]
