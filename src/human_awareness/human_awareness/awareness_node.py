"""ROS2 node: per-person awareness over time ("knows the robot is there"),
the first dimension of stage D (docs/context/awareness.md).

Subscribes to human_trajectory's PersonDetectionArray (human_gaze's, with
positions added) and republishes it, one message out per message in with the
same header, with `awareness_value` / `awareness_confidence` and the last
evidence's source and age filled in for every tracked person (ACTIVE and LOST_*). Time comes from the header stamps,
not the node clock, so a recorded stream gives the same result at any
playback speed. Only an unstamped source (stamp 0) is timed by arrival
instead.

Evidence: the gaze cue (`sees_robot`), a gesture toward the robot and a
movement reaction to it (`gestures.py`, `reaction.py`), and a weak prior
while the robot is close and moving. The last two need the robot's motion,
from an optional nav_msgs/Odometry topic (`odom_topic`, "" = off) matched to
each frame by stamp; without fresh odometry they are simply off. Every
source's weight comes from one file, `fusion_weights_file`.
"""

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from human_awareness.adapters import (
    STAMP_REORDERED,
    STAMP_RESTART,
    classify_stamp,
    gesture_inputs,
    person_detection_to_cue,
    person_position_robot,
    proximity_prior,
)
from human_awareness.awareness import SOURCE_GESTURE, SOURCE_REACTION, AwarenessAggregator, AwarenessEvent
from human_awareness.fusion_weights import load_fusion_weights
from human_awareness.gestures import GestureDetector
from human_awareness.reaction import ReactionDetector
from human_awareness.robot_motion import OdometryBuffer, yaw_from_quaternion
from human_awareness_msgs.msg import PersonDetectionArray


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class AwarenessNode(Node):
    def __init__(self):
        super().__init__("awareness_node")

        self.declare_parameter("gazes_topic", "human_trajectory/people")
        self.declare_parameter("awareness_topic", "human_awareness/awareness")
        self.declare_parameter("tau_awareness_s", 20.0)
        self.declare_parameter("forget_delay_s", 4.0)
        self.declare_parameter("cue_max_age_s", 0.5)
        self.declare_parameter("rise_time_s", 0.5)
        self.declare_parameter("view_rise_time_s", 10.0)
        self.declare_parameter("view_max_value", 0.7)
        self.declare_parameter("confidence_time_s", 2.0)
        self.declare_parameter("init_value", 0.5)
        self.declare_parameter("merge_history_s", 5.0)
        self.declare_parameter("fusion_weights_file", "")
        # Robot motion (AW-12a, AW-13).
        self.declare_parameter("odom_topic", "odom")
        self.declare_parameter("odom_max_age_s", 0.2)
        self.declare_parameter("robot_moving_speed_mps", 0.1)
        self.declare_parameter("camera_yaw_deg", 0.0)
        # Proximity prior (AW-13).
        self.declare_parameter("prior_max_distance_m", 1.5)
        self.declare_parameter("prior_max_value", 0.55)
        # Gesture (AW-12b).
        self.declare_parameter("gesture_min_frames", 3)
        self.declare_parameter("gesture_max_gap_s", 0.5)
        self.declare_parameter("gesture_max_theta_deg", 45.0)
        self.declare_parameter("gesture_min_keypoint_conf", 0.5)
        self.declare_parameter("gesture_min_raise_sw", 0.3)
        self.declare_parameter("gesture_head_clearance_sw", 0.7)
        # Movement reaction (AW-12a).
        self.declare_parameter("reaction_window_s", 2.0)
        self.declare_parameter("reaction_min_samples_per_half", 4)
        self.declare_parameter("reaction_max_gap_s", 0.5)
        self.declare_parameter("reaction_max_distance_m", 3.0)
        self.declare_parameter("reaction_min_walk_speed_mps", 0.6)
        self.declare_parameter("reaction_slow_down_ratio", 0.3)
        self.declare_parameter("reaction_deviation_min_m", 0.3)
        self.declare_parameter("reaction_path_half_width_m", 0.6)
        self.declare_parameter("reaction_distance_methods", ["ground_plane"])

        def p(name):
            return self.get_parameter(name).value

        gazes_topic = p("gazes_topic")
        awareness_topic = p("awareness_topic")
        weights_file = p("fusion_weights_file") or os.path.join(
            get_package_share_directory("human_awareness"), "config", "fusion_weights.yaml"
        )
        weights = load_fusion_weights(weights_file)
        self.aggregator = AwarenessAggregator(
            tau_s=p("tau_awareness_s"),
            forget_delay_s=p("forget_delay_s"),
            cue_max_age_s=p("cue_max_age_s"),
            rise_time_s=p("rise_time_s"),
            view_rise_time_s=p("view_rise_time_s"),
            view_max_value=p("view_max_value"),
            confidence_time_s=p("confidence_time_s"),
            init_value=p("init_value"),
            merge_history_s=p("merge_history_s"),
            prior_max_value=p("prior_max_value"),
            **weights,
        )
        self.moving_speed_mps = p("robot_moving_speed_mps")
        self.camera_yaw_deg = p("camera_yaw_deg")
        self.prior_max_distance_m = p("prior_max_distance_m")
        self.reaction_distance_methods = tuple(p("reaction_distance_methods"))
        self.gestures = GestureDetector(
            min_frames=p("gesture_min_frames"),
            max_gap_s=p("gesture_max_gap_s"),
            max_theta_deg=p("gesture_max_theta_deg"),
            min_conf=p("gesture_min_keypoint_conf"),
            min_raise_sw=p("gesture_min_raise_sw"),
            head_clearance_sw=p("gesture_head_clearance_sw"),
        )
        self.reactions = ReactionDetector(
            window_s=p("reaction_window_s"),
            min_samples_per_half=p("reaction_min_samples_per_half"),
            max_gap_s=p("reaction_max_gap_s"),
            max_distance_m=p("reaction_max_distance_m"),
            robot_moving_speed_mps=self.moving_speed_mps,
            min_walk_speed_mps=p("reaction_min_walk_speed_mps"),
            slow_down_ratio=p("reaction_slow_down_ratio"),
            deviation_min_m=p("reaction_deviation_min_m"),
            path_half_width_m=p("reaction_path_half_width_m"),
        )
        self.odometry = OdometryBuffer(max_age_s=p("odom_max_age_s"))
        self._newest_stamp_s: float | None = None

        self.awareness_pub = self.create_publisher(PersonDetectionArray, awareness_topic, 10)
        self.gazes_sub = self.create_subscription(PersonDetectionArray, gazes_topic, self._on_gazes, 10)
        odom_topic = p("odom_topic")
        if odom_topic:
            self.odom_sub = self.create_subscription(Odometry, odom_topic, self._on_odometry, 50)

        self.get_logger().info(
            f"Subscribed to '{gazes_topic}', publishing awareness on '{awareness_topic}'; fusion weights from "
            f"'{weights_file}': {weights}; robot motion "
            + (f"from '{odom_topic}' (prior and reaction off until it arrives)" if odom_topic else
               "off (odom_topic empty): proximity prior and reactions disabled")
        )

    def _on_odometry(self, msg: Odometry) -> None:
        stamp_s = _stamp_s(msg.header.stamp)
        if stamp_s == 0.0:
            self.get_logger().warning("Odometry header stamps are unset (0) - ignoring odometry", once=True)
            return
        q = msg.pose.pose.orientation
        self.odometry.add(
            stamp_s,
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_from_quaternion(q.x, q.y, q.z, q.w),
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
        )

    def _message_time_s(self, stamp) -> float:
        if stamp.sec == 0 and stamp.nanosec == 0:
            # Unstamped source: every message would be the same instant and
            # awareness would never move, so use when it arrived instead.
            self.get_logger().warning(
                "Input header stamps are unset (0) - timing awareness by message arrival instead", once=True
            )
            return self.get_clock().now().nanoseconds * 1e-9
        return _stamp_s(stamp)

    def _reset(self) -> None:
        self.aggregator.reset()
        self.gestures.reset()
        self.reactions.reset()

    def _on_gazes(self, msg: PersonDetectionArray) -> None:
        stamp_s = self._message_time_s(msg.header.stamp)
        order = classify_stamp(stamp_s, self._newest_stamp_s)
        if order == STAMP_REORDERED:
            self.get_logger().warning(
                f"Dropping a message {self._newest_stamp_s - stamp_s:.3f}s older than the newest one "
                "(delivered out of order)",
                throttle_duration_sec=5.0,
            )
            return
        if order == STAMP_RESTART:
            self.get_logger().warning(
                f"Header stamp went back {self._newest_stamp_s - stamp_s:.3f}s - the source restarted, "
                "resetting all awareness state"
            )
            self._reset()
            self.odometry.clear()
        self._newest_stamp_s = stamp_s
        motion = self.odometry.at(stamp_s)  # None: robot motion unknown, prior and reactions off

        tracked_ids = {det.track_id for det in msg.detections if det.track_id >= 0}
        # Before this frame's cues: a merged-away track's evidence belongs to
        # its surviving identity's history, which this frame then extends.
        for det in msg.detections:
            for young_id in det.merged_track_ids:
                if young_id not in tracked_ids and self.aggregator.merge(young_id, det.track_id):
                    self.get_logger().info(f"Track {young_id} was merged into {det.track_id}: awareness evidence moved")
        for det in msg.detections:
            if det.track_id < 0:
                continue  # untracked: no identity to accumulate over
            track_id = det.track_id
            prior = proximity_prior(det, motion, self.prior_max_distance_m, self.moving_speed_mps)
            self.aggregator.observe(track_id, stamp_s, person_detection_to_cue(det), prior)
            onset = self.gestures.update(track_id, stamp_s, *gesture_inputs(det))
            if onset is not None:
                self.aggregator.add_event(track_id, AwarenessEvent(onset, SOURCE_GESTURE))
                self.get_logger().info(f"Track {track_id}: gesture toward the robot")
            position = person_position_robot(det, self.camera_yaw_deg, self.reaction_distance_methods)
            onset = self.reactions.update(track_id, stamp_s, position, motion, det.distance_method)
            if onset is not None:
                self.aggregator.add_event(track_id, AwarenessEvent(onset, SOURCE_REACTION))
                self.get_logger().info(f"Track {track_id}: movement reaction to the robot")
            estimate = self.aggregator.get(track_id)
            det.awareness_value = estimate.value
            det.awareness_confidence = estimate.confidence
            det.awareness_evidence_source = estimate.evidence_source
            det.awareness_evidence_age_s = estimate.evidence_age_s
        # human_tracking publishes every live track (LOST_* included) in every
        # message, so an ID missing here was forgotten (or merged, handled above).
        self.aggregator.prune(tracked_ids)
        self.gestures.prune(tracked_ids)
        self.reactions.prune(tracked_ids)

        self.awareness_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = AwarenessNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C / SIGINT from ros2 launch
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()  # the SIGINT handler may already have shut the context down


if __name__ == "__main__":
    main()
