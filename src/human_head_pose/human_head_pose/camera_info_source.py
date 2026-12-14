"""Which camera model a node uses to turn pixels into rays (`camera_model`),
shared by head_pose_node and gaze_node so both always agree.

Picked per image, in this order:
1. `camera_info_file` - a calibration YAML, if the parameter is set (a bad
   file stops the node at startup rather than silently using the wrong lens);
2. the latest valid `sensor_msgs/CameraInfo` on `camera_info_topic` (default:
   the `camera_info` next to the image topic, after remapping - the ROS
   convention, e.g. /camera/image_raw -> /camera/camera_info);
3. `camera_hfov_deg` as an undistorted pinhole (the old behaviour) until a
   camera_info arrives, or forever on a camera that doesn't publish one.
The model in use is logged once, and again whenever it changes.
"""

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo

from human_head_pose.camera_model import (
    CameraIntrinsics,
    intrinsics_from_camera_info,
    intrinsics_from_hfov,
    load_camera_info_yaml,
)


def sibling_camera_info_topic(image_topic: str) -> str:
    """/ns/image_raw -> /ns/camera_info (image_transport's convention)."""
    namespace, _, _ = image_topic.rpartition("/")
    return f"{namespace}/camera_info" if "/" in image_topic else "camera_info"


class CameraModelSource:
    def __init__(self, node: Node, image_topic: str, camera_hfov_deg: float):
        self._node = node
        self._logger = node.get_logger()
        self._hfov_deg = camera_hfov_deg
        node.declare_parameter("camera_info_topic", "")
        node.declare_parameter("camera_info_file", "")
        node.declare_parameter("image_is_rectified", False)
        self._rectified = node.get_parameter("image_is_rectified").value
        info_file = node.get_parameter("camera_info_file").value

        self._fixed: CameraIntrinsics | None = None
        self._from_topic: CameraIntrinsics | None = None
        self._last_info_key = None
        self._logged_description: str | None = None
        self._logged_rescale: tuple | None = None
        self._subscription = None

        if info_file:
            self._fixed = load_camera_info_yaml(info_file, self._rectified)
            self._origin = f"camera_info_file '{info_file}'"
            return

        topic = node.get_parameter("camera_info_topic").value or sibling_camera_info_topic(
            node.resolve_topic_name(image_topic)
        )
        self._origin = f"camera_info topic '{topic}'"
        # Sensor-data QoS (best effort) matches drivers publishing either way.
        self._subscription = node.create_subscription(CameraInfo, topic, self._on_camera_info, qos_profile_sensor_data)
        self._logger.info(
            f"Listening for camera intrinsics on '{topic}'"
            f"{' (image is rectified: using P, no distortion)' if self._rectified else ''}; "
            f"until one arrives, pinhole from camera_hfov_deg={self._hfov_deg}"
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        key = (tuple(msg.k), tuple(msg.d), msg.distortion_model, tuple(msg.p), msg.width, msg.height)
        if key == self._last_info_key:
            return
        self._last_info_key = key
        try:
            self._from_topic = intrinsics_from_camera_info(msg, self._rectified, source=self._origin)
        except ValueError as e:
            self._from_topic = None
            self._logger.warning(f"Ignoring camera_info from {self._origin}: {e}")

    def model_for(self, image_width: int, image_height: int) -> CameraIntrinsics:
        model = self._fixed or self._from_topic
        if model is None:
            model = intrinsics_from_hfov(image_width, image_height, self._hfov_deg)
            model.source = f"camera_hfov_deg={self._hfov_deg}, no camera_info from {self._origin}"
        else:
            scaled = model.scaled_to(image_width, image_height)
            if scaled is not model and self._logged_rescale != (model.width, model.height, image_width, image_height):
                self._logged_rescale = (model.width, model.height, image_width, image_height)
                self._logger.warning(
                    f"Camera intrinsics are for {model.width}x{model.height} but images are "
                    f"{image_width}x{image_height}: scaling K to match"
                )
            model = scaled
        description = model.describe()
        if description != self._logged_description:
            self._logged_description = description
            self._logger.info(f"Camera model in use: {description}")
        return model
