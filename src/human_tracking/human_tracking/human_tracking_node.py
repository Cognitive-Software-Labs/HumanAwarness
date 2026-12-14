"""ROS2 node: persistent person identity across occlusion.

Subscribes to a raw camera image and human_perception's per-frame
PersonDetectionArray (time-synchronized, since ReID needs actual pixel
crops that the detections message alone doesn't carry), runs them through
the same Tracker/ReIDEmbedder used by scripts/test_human_tracking_on_video.py,
and republishes a PersonDetectionArray - reusing the existing message type
rather than introducing a parallel one, since PersonDetection already has
`track_id` and a `state` field is all tracking adds - with track_id and
state populated for every currently-confirmed identity (ACTIVE or a still-
recoverable LOST_KALMAN/LOST_GALLERY; see docs/context/human_tracking.md
for why NEW/FORGOTTEN are never published).
"""

import message_filters
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformException, TransformListener

from human_awareness_msgs.msg import Keypoint2D, PersonDetection, PersonDetectionArray
from human_head_pose.camera_info_source import CameraModelSource
from human_tracking.camera_motion import PixelWarp, rotation_angle_deg, rotation_delta, rotation_from_quaternion
from human_tracking.reid_embedder import ReIDEmbedder
from human_tracking.track import EDGE_SIDES_OFF, torso_crop_bbox, touches_image_edge
from human_tracking.tracker import Detection, Tracker

# Same list, same order, as human_perception's bbox_keypoints_node.py - this
# is the COCO-17 wire-format contract both packages agree on (how `keypoints`
# is indexed matters here, e.g. for torso_crop_bbox), not an implementation
# detail private to either package, so it's kept in sync by convention
# rather than imported across packages.
COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def _stamp_to_seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class HumanTrackingNode(Node):
    def __init__(self):
        super().__init__("human_tracking_node")

        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("detections_topic", "human_perception/detections")
        self.declare_parameter("tracked_topic", "human_tracking/tracked_detections")
        self.declare_parameter("sync_slop_s", 0.05)
        self.declare_parameter("reid_weights_path", "")
        self.declare_parameter("reid_model", "osnet_x1_0")
        self.declare_parameter("reid_normalize", True)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("gallery_size", 8)
        self.declare_parameter("iou_threshold", 0.3)
        self.declare_parameter("reid_threshold", 0.65)
        self.declare_parameter("reid_margin", 0.08)
        self.declare_parameter("max_speed_bbox_heights_per_sec", 3.0)
        self.declare_parameter("confirm_frames", 3)
        self.declare_parameter("kalman_timeout_s", 2.5)
        self.declare_parameter("gallery_timeout_s", 45.0)
        self.declare_parameter("reconcile_window_s", 1.5)
        self.declare_parameter("density_threshold_step", 0.05)
        self.declare_parameter("density_margin_step", 0.05)
        self.declare_parameter("orientation_relief", 0.12)
        self.declare_parameter("containment_suppression_threshold", 0.9)
        self.declare_parameter("torso_rescue_weight", 0.4)
        self.declare_parameter("reconcile_heading_rank_weight", 0.15)
        self.declare_parameter("reconcile_orientation_rank_weight", 0.12)
        self.declare_parameter("cooccurrence_veto", True)
        self.declare_parameter("cooccurrence_max_overlap", 0.5)
        self.declare_parameter("bystander_negative_check", False)
        self.declare_parameter("bystander_margin", 0.0)
        self.declare_parameter("assignment_method", "greedy")
        self.declare_parameter("edge_embedding_sides", EDGE_SIDES_OFF)
        self.declare_parameter("edge_embedding_margin_px", 2.0)
        self.declare_parameter("edge_defers_reconcile_window", True)
        # Camera-motion compensation (G5): camera rotation between frames from tf.
        self.declare_parameter("cmc_source", "odom")  # odom (tf) | none
        self.declare_parameter("world_frame", "odom")  # "" / none = CMC off
        self.declare_parameter("camera_frame", "")  # "" = the image's header.frame_id
        self.declare_parameter("tf_timeout_s", 0.05)
        self.declare_parameter("camera_hfov_deg", 70.0)  # pinhole fallback until a camera_info arrives

        image_topic = self.get_parameter("image_topic").value
        detections_topic = self.get_parameter("detections_topic").value
        tracked_topic = self.get_parameter("tracked_topic").value
        sync_slop_s = self.get_parameter("sync_slop_s").value
        reid_weights_path = self.get_parameter("reid_weights_path").value or None
        device = self.get_parameter("device").value

        reid_model = self.get_parameter("reid_model").value
        reid_normalize = self.get_parameter("reid_normalize").value

        self.get_logger().info(f"Loading {reid_model} ReID embedder on device '{device}'")
        self.embedder = ReIDEmbedder(
            weights_path=reid_weights_path, device=device, model=reid_model, normalize=reid_normalize
        )

        self.tracker = Tracker(
            gallery_size=self.get_parameter("gallery_size").value,
            iou_threshold=self.get_parameter("iou_threshold").value,
            reid_threshold=self.get_parameter("reid_threshold").value,
            reid_margin=self.get_parameter("reid_margin").value,
            max_speed_bbox_heights_per_sec=self.get_parameter("max_speed_bbox_heights_per_sec").value,
            confirm_frames=self.get_parameter("confirm_frames").value,
            kalman_timeout_s=self.get_parameter("kalman_timeout_s").value,
            gallery_timeout_s=self.get_parameter("gallery_timeout_s").value,
            reconcile_window_s=self.get_parameter("reconcile_window_s").value,
            density_threshold_step=self.get_parameter("density_threshold_step").value,
            density_margin_step=self.get_parameter("density_margin_step").value,
            orientation_relief=self.get_parameter("orientation_relief").value,
            containment_suppression_threshold=self.get_parameter("containment_suppression_threshold").value,
            torso_rescue_weight=self.get_parameter("torso_rescue_weight").value,
            reconcile_heading_rank_weight=self.get_parameter("reconcile_heading_rank_weight").value,
            reconcile_orientation_rank_weight=self.get_parameter("reconcile_orientation_rank_weight").value,
            cooccurrence_veto=self.get_parameter("cooccurrence_veto").value,
            cooccurrence_max_overlap=self.get_parameter("cooccurrence_max_overlap").value,
            bystander_negative_check=self.get_parameter("bystander_negative_check").value,
            bystander_margin=self.get_parameter("bystander_margin").value,
            assignment_method=self.get_parameter("assignment_method").value,
            edge_embedding_sides=self.get_parameter("edge_embedding_sides").value,
            edge_embedding_margin_px=self.get_parameter("edge_embedding_margin_px").value,
            edge_defers_reconcile_window=self.get_parameter("edge_defers_reconcile_window").value,
        )

        self.bridge = CvBridge()
        self._last_stamp_s: float | None = None

        world_frame = self.get_parameter("world_frame").value.strip()
        cmc_on = self.get_parameter("cmc_source").value.strip().lower() == "odom" and world_frame.lower() not in (
            "", "none", "''", '""'
        )
        self._cmc_world_frame = world_frame if cmc_on else ""
        self._cmc_camera_frame = self.get_parameter("camera_frame").value
        self._tf_timeout = Duration(seconds=self.get_parameter("tf_timeout_s").value)
        # World-from-camera rotation the tracks' pixel coordinates refer to.
        self._cmc_rotation = None
        self._cmc_warned = False
        # After 10 failed lookups in a row tf is taken to be absent: stop
        # waiting tf_timeout_s every frame until one succeeds again.
        self._tf_failures = 0
        if cmc_on:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.camera_models = CameraModelSource(self, image_topic, self.get_parameter("camera_hfov_deg").value)
            self.get_logger().info(f"Camera-motion compensation: camera rotation in '{world_frame}' via tf")
        else:
            self.get_logger().info("Camera-motion compensation off (cmc_source none or no world_frame)")

        self.tracked_pub = self.create_publisher(PersonDetectionArray, tracked_topic, 10)

        image_sub = message_filters.Subscriber(self, Image, image_topic)
        detections_sub = message_filters.Subscriber(self, PersonDetectionArray, detections_topic)
        # Approximate, not exact: a detections message's header stamp is
        # copied from the image it was computed from (see bbox_keypoints_node),
        # so timestamps should match closely, but allow a small slop for
        # clock/serialization jitter between the two separate topics rather
        # than silently dropping every pair that isn't bit-for-bit aligned.
        # Keeping this as self._sync (not a local variable) matters: it's
        # the only thing keeping the two message_filters.Subscriber objects
        # (and the real rclpy subscriptions they wrap) alive - letting it
        # get garbage-collected silently drops both subscriptions.
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [image_sub, detections_sub], queue_size=10, slop=sync_slop_s
        )
        self._sync.registerCallback(self._on_synced_pair)

        self.get_logger().info(
            f"Subscribed to '{image_topic}' + '{detections_topic}', publishing tracked identities on '{tracked_topic}'"
        )

    def _on_synced_pair(self, image_msg: Image, detections_msg: PersonDetectionArray) -> None:
        frame = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
        frame_area = frame.shape[0] * frame.shape[1]
        frame_size = (frame.shape[1], frame.shape[0])

        stamp_s = _stamp_to_seconds(image_msg.header.stamp)
        dt_seconds = (stamp_s - self._last_stamp_s) if self._last_stamp_s is not None else (1.0 / 30.0)
        self._last_stamp_s = stamp_s
        if dt_seconds <= 0.0:
            # Out-of-order or duplicate stamp - still advance the tracker
            # with a small nominal step rather than feeding it a zero/
            # negative dt, which would break the spatial-gate and timeout
            # math elsewhere (both assume time moves forward).
            dt_seconds = 1.0 / 30.0

        crops, torso_crops, dets_meta = [], [], []
        for det in detections_msg.detections:
            x1, y1 = det.bbox_x, det.bbox_y
            x2, y2 = x1 + det.bbox_width, y1 + det.bbox_height
            bbox = (x1, y1, x2, y2)
            keypoints = [(kp.x, kp.y, kp.confidence) for kp in det.keypoints]
            dets_meta.append((bbox, det.confidence, keypoints))

            # A box cut off by the image border gets no embedding at all (the
            # tracker would withhold it anyway - see track.touches_image_edge),
            # which also skips its OSNet forward pass.
            at_edge = touches_image_edge(
                bbox, frame_size, self.tracker.edge_embedding_margin_px, self.tracker.edge_embedding_sides
            )
            crops.append(None if at_edge else frame[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)])
            torso_bbox = torso_crop_bbox(keypoints, bbox) if (keypoints and not at_edge) else None
            if torso_bbox is not None:
                tx1, ty1, tx2, ty2 = torso_bbox
                torso_crops.append(frame[max(0, int(ty1)) : int(ty2), max(0, int(tx1)) : int(tx2)])
            else:
                torso_crops.append(None)

        n = len(crops)
        all_embeddings = self.embedder.embed(crops + torso_crops) if crops else []
        embeddings, torso_embeddings = all_embeddings[:n], all_embeddings[n:]

        detections = [
            Detection(bbox_xyxy=bbox, confidence=conf, keypoints=kp, embedding=emb, torso_embedding=temb)
            for (bbox, conf, kp), emb, temb in zip(dets_meta, embeddings, torso_embeddings)
        ]

        published = self.tracker.update(
            detections,
            frame_area=frame_area,
            dt_seconds=dt_seconds,
            frame_size=frame_size,
            camera_motion=self._camera_motion(image_msg, frame_size),
        )

        merged_into: dict[int, list[int]] = {}
        for young_id, survivor_id in self.tracker.merged_ids.items():
            merged_into.setdefault(survivor_id, []).append(young_id)

        out = PersonDetectionArray()
        out.header = image_msg.header
        out.image_width = image_msg.width
        out.image_height = image_msg.height
        for t in published:
            detection = PersonDetection()
            detection.track_id = t.track_id
            detection.state = t.state
            detection.merged_track_ids = sorted(merged_into.get(t.track_id, []))
            detection.confidence = t.last_confidence

            x1, y1, x2, y2 = t.kalman.bbox
            detection.bbox_x = float(x1)
            detection.bbox_y = float(y1)
            detection.bbox_width = float(x2 - x1)
            detection.bbox_height = float(y2 - y1)

            for i, (kx, ky, kconf) in enumerate(t.last_keypoints):
                kp = Keypoint2D()
                kp.name = COCO_KEYPOINT_NAMES[i] if i < len(COCO_KEYPOINT_NAMES) else f"kp_{i}"
                kp.x = float(kx)
                kp.y = float(ky)
                kp.confidence = float(kconf)
                detection.keypoints.append(kp)

            out.detections.append(detection)

        self.tracked_pub.publish(out)


    def _camera_motion(self, image_msg: Image, frame_size: tuple[int, int]) -> PixelWarp | None:
        """PixelWarp for the camera's rotation since the last frame whose
        pose tf could give; None (no compensation) without tf."""
        if not self._cmc_world_frame:
            return None
        camera_frame = self._cmc_camera_frame or image_msg.header.frame_id
        timeout = self._tf_timeout if self._tf_failures < 10 else Duration()
        try:
            tf = self.tf_buffer.lookup_transform(
                self._cmc_world_frame, camera_frame, Time.from_msg(image_msg.header.stamp), timeout
            )
            self._tf_failures = 0
        except TransformException as e:
            self._tf_failures += 1
            if not self._cmc_warned:
                self._cmc_warned = True
                self.get_logger().warning(
                    f"No tf '{self._cmc_world_frame}' <- '{camera_frame}' ({e}); tracking without "
                    "camera-motion compensation until it appears"
                )
            return None
        q = tf.transform.rotation
        rotation = rotation_from_quaternion(q.x, q.y, q.z, q.w)
        if self._cmc_rotation is None:
            self._cmc_rotation = rotation
            return None
        delta = rotation_delta(self._cmc_rotation, rotation)
        if rotation_angle_deg(delta) < 0.05:
            # Too small to bother; keep the reference so slow turns add up.
            return None
        self._cmc_rotation = rotation
        return PixelWarp(delta, self.camera_models.model_for(*frame_size))


def main(args=None):
    rclpy.init(args=args)
    node = HumanTrackingNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C / SIGINT from ros2 launch
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()  # the SIGINT handler may already have shut the context down


if __name__ == "__main__":
    main()
