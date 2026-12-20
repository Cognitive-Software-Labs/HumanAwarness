"""ROS2 node: each tracked person's position on the floor, velocity and
heading in a world frame (requirements G1-G3, docs/context/trajectory.md).

Subscribes to human_gaze's PersonDetectionArray and republishes it, one
message out per message in with the same header, with `position_*`,
`velocity_*`, `speed_mps` and `heading_*` filled in, and the array's
`position_frame` naming their frame.

Camera pose, per frame, at the header stamp:
- with tf (`world_frame` set, default "odom"): the camera (header.frame_id,
  or `camera_frame`) in `ground_frame` (z = 0 on the floor, e.g.
  base_footprint) gives its height and full orientation for the
  ground-plane tier, and `ground_frame` in `world_frame` places the person
  in the world, taking the robot's own motion out. Odometry is read this
  way, through tf, as every ROS2 odometry source publishes it. No transform
  at a frame's stamp = no positions that frame.
- without (`world_frame` "" or "none"): the static rig's `camera_height_m` and
  `camera_pitch_deg` (robot_rig.yaml), positions in "camera_ground", a floor
  frame under the camera - only meaningful while the camera doesn't move.

A person whose legs have mostly said "seated" over the last
`posture_window_s` (posture.py) is never "moving": their shifting ankles
are not walking.

Collision course (G4): each person with a position this frame is checked
against the robot's future motion over `collision_horizon_s`
(human_trajectory/collision.py): along the planned path on `path_topic`
(nav_msgs/Path, default Nav2's /plan, transformed into `world_frame`) while
one arrived within `path_timeout_s`; else the robot's own velocity from tf;
without tf, a robot standing at the static rig's position. The array's
`robot_motion_source` says which. `in_robot_path` needs only the position;
`on_collision_course` is unknown until the velocity is known (unless the
person is already on course standing still), and is steadied per track
(`collision_raise_s` / `collision_clear_s` / `collision_imminent_s`).

Time comes from header stamps, not the node clock (the path's age excepted).
"""

import numpy as np

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from nav_msgs.msg import Path

from human_awareness_msgs.msg import PersonDetectionArray
from human_head_pose.camera_info_source import CameraModelSource
from human_trajectory import collision
from human_trajectory.adapters import (
    detection_measurement,
    detection_posture,
    fill_collision,
    fill_detection,
    transform_from_msg,
)
from human_trajectory.geometry import (
    GROUND_PLANE,
    HEIGHT,
    SHOULDER_WIDTH,
    TORSO,
    NoiseModel,
    Transform,
    static_camera_pose,
)
from human_trajectory.posture import UNKNOWN as POSTURE_UNKNOWN
from human_trajectory.posture import PostureParams
from human_trajectory.trajectory import (
    STAMP_REORDERED,
    STAMP_RESTART,
    UNKNOWN,
    TrajectoryTracker,
    classify_stamp,
)

STATIC_FRAME = "camera_ground"
_TF_PATIENCE = 10


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class TrajectoryNode(Node):
    def __init__(self):
        super().__init__("trajectory_node")

        self.declare_parameter("detections_topic", "human_gaze/gazes")
        self.declare_parameter("trajectory_topic", "human_trajectory/people")
        self.declare_parameter("image_topic", "/camera/image_raw")  # only to find the camera_info next to it
        self.declare_parameter("camera_hfov_deg", 70.0)
        # Frames (G1).
        self.declare_parameter("world_frame", "odom")
        self.declare_parameter("ground_frame", "base_footprint")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("tf_timeout_s", 0.05)
        # Static rig, used only when world_frame is "" (robot_rig.yaml).
        self.declare_parameter("camera_height_m", 1.0)
        self.declare_parameter("camera_pitch_deg", 0.0)
        # Distance tiers.
        self.declare_parameter("min_keypoint_conf", 0.3)
        self.declare_parameter("shoulder_width_prior_m", 0.40)
        self.declare_parameter("person_height_prior_m", 1.70)
        self.declare_parameter("torso_length_prior_m", 0.52)  # shoulder-to-hip height; 0 = torso tier off
        # Measurement noise (G2).
        self.declare_parameter("ground_plane_range_sigma_frac", 0.05)
        self.declare_parameter("ground_plane_pitch_sigma_deg", 1.0)
        self.declare_parameter("torso_range_sigma_frac", 0.12)
        self.declare_parameter("shoulder_width_range_sigma_frac", 0.15)
        self.declare_parameter("height_range_sigma_frac", 0.20)
        self.declare_parameter("bearing_sigma_deg", 2.0)
        self.declare_parameter("min_position_sigma_m", 0.05)
        # Filter (G2).
        self.declare_parameter("accel_sigma_mps2", 1.0)
        self.declare_parameter("init_speed_sigma_mps", 1.0)
        self.declare_parameter("traj_window_s", 2.0)
        self.declare_parameter("min_velocity_window_s", 1.0)
        self.declare_parameter("min_velocity_samples", 5)
        self.declare_parameter("heading_min_speed_mps", 0.15)
        self.declare_parameter("motion_z", 3.0)
        self.declare_parameter("max_speed_mps", 3.0)
        self.declare_parameter("max_gap_s", 1.0)
        # Seated people are not walking (posture.py).
        self.declare_parameter("seated_thigh_shank_ratio", 0.6)
        self.declare_parameter("standing_thigh_shank_ratio", 0.8)
        self.declare_parameter("seated_knee_bend_deg", 45.0)
        self.declare_parameter("standing_knee_bend_deg", 25.0)
        self.declare_parameter("posture_window_s", 1.0)
        self.declare_parameter("seated_min_frames", 3)  # 0 = posture gate off
        self.declare_parameter("seated_min_fraction", 0.5)
        # Plausibility (G3).
        self.declare_parameter("max_distance_m", 15.0)
        self.declare_parameter("max_jump_m", 2.0)
        self.declare_parameter("jump_gate", 13.8)
        self.declare_parameter("reset_after_rejections", 3)
        # Collision course (G4).
        self.declare_parameter("path_topic", "/plan")  # "" = no plan: robot's own motion only
        self.declare_parameter("path_timeout_s", 10.0)  # older plan = ignored; 0 = never stale
        self.declare_parameter("collision_horizon_s", 5.0)
        self.declare_parameter("collision_step_s", 0.1)
        self.declare_parameter("robot_radius_m", 0.3)  # robot_rig.yaml
        self.declare_parameter("person_radius_m", 0.25)
        self.declare_parameter("collision_margin_m", 0.2)
        self.declare_parameter("stop_speed_mps", 0.15)  # slower = standing, not extrapolated
        self.declare_parameter("path_speed_floor_mps", 0.3)
        self.declare_parameter("robot_velocity_window_s", 0.5)
        self.declare_parameter("collision_raise_s", 0.3)  # raw flag must hold this long before it is raised
        self.declare_parameter("collision_clear_s", 0.5)  # ...and be clear this long before it is cleared
        self.declare_parameter("collision_imminent_s", 2.5)  # contact predicted sooner: raised at once
        # Static rig only: where the robot's centre is relative to the camera
        # (robot_rig.yaml: + = robot centre right of / below / in front of the camera).
        self.declare_parameter("camera_offset_right_m", 0.0)
        self.declare_parameter("camera_offset_down_m", 0.0)
        self.declare_parameter("camera_offset_forward_m", 0.0)

        def p(name):
            return self.get_parameter(name).value

        detections_topic = p("detections_topic")
        trajectory_topic = p("trajectory_topic")
        # "" or "none" = no tf (also a literal '' that survived shell quoting).
        world_frame = p("world_frame").strip()
        self.world_frame = "" if world_frame.lower() in ("", "none", "''", '""') else world_frame
        self.ground_frame = p("ground_frame")
        self.camera_frame = p("camera_frame")
        self.tf_timeout = Duration(seconds=p("tf_timeout_s"))
        # After this many failed lookups in a row tf is taken to be absent:
        # stop waiting tf_timeout_s per lookup until one succeeds again.
        self._tf_failures = 0
        self.static_pose = static_camera_pose(p("camera_height_m"), p("camera_pitch_deg"))
        self.min_keypoint_conf = p("min_keypoint_conf")
        self.shoulder_width_prior_m = p("shoulder_width_prior_m")
        self.person_height_prior_m = p("person_height_prior_m")
        self.torso_length_prior_m = p("torso_length_prior_m")
        self.noise = NoiseModel(
            range_sigma_frac={
                GROUND_PLANE: p("ground_plane_range_sigma_frac"),
                TORSO: p("torso_range_sigma_frac"),
                SHOULDER_WIDTH: p("shoulder_width_range_sigma_frac"),
                HEIGHT: p("height_range_sigma_frac"),
            },
            ground_plane_pitch_sigma_deg=p("ground_plane_pitch_sigma_deg"),
            bearing_sigma_deg=p("bearing_sigma_deg"),
            min_sigma_m=p("min_position_sigma_m"),
        )
        self.tracker = TrajectoryTracker(
            traj_window_s=p("traj_window_s"),
            min_velocity_window_s=p("min_velocity_window_s"),
            min_velocity_samples=p("min_velocity_samples"),
            heading_min_speed_mps=p("heading_min_speed_mps"),
            motion_z=p("motion_z"),
            max_speed_mps=p("max_speed_mps"),
            max_distance_m=p("max_distance_m"),
            max_jump_m=p("max_jump_m"),
            jump_gate=p("jump_gate"),
            reset_after_rejections=p("reset_after_rejections"),
            max_gap_s=p("max_gap_s"),
            accel_sigma_mps2=p("accel_sigma_mps2"),
            init_speed_sigma_mps=p("init_speed_sigma_mps"),
            posture_window_s=p("posture_window_s"),
            seated_min_frames=p("seated_min_frames"),
            seated_min_fraction=p("seated_min_fraction"),
        )
        self.posture_params = PostureParams(
            seated_thigh_shank_ratio=p("seated_thigh_shank_ratio"),
            standing_thigh_shank_ratio=p("standing_thigh_shank_ratio"),
            seated_knee_bend_deg=p("seated_knee_bend_deg"),
            standing_knee_bend_deg=p("standing_knee_bend_deg"),
            min_keypoint_conf=p("min_keypoint_conf"),
        )
        self.camera_models = CameraModelSource(self, p("image_topic"), p("camera_hfov_deg"))
        self.collision_args = dict(
            horizon_s=p("collision_horizon_s"),
            step_s=p("collision_step_s"),
            clearance_m=p("robot_radius_m") + p("person_radius_m") + p("collision_margin_m"),
            stop_speed_mps=p("stop_speed_mps"),
            path_speed_floor_mps=p("path_speed_floor_mps"),
        )
        self.path_timeout_s = p("path_timeout_s")
        self.robot_velocity = collision.RobotVelocity(p("robot_velocity_window_s"))
        self.course_hysteresis = collision.CourseHysteresis(
            raise_s=p("collision_raise_s"),
            clear_s=p("collision_clear_s"),
            imminent_s=p("collision_imminent_s"),
            max_gap_s=p("max_gap_s"),
        )
        # Robot centre in camera_ground: the offset is in the camera's optical
        # axes (x right, y down, z forward), so it goes through the static pose.
        self.static_robot_xy = self.static_pose.apply(
            [p("camera_offset_right_m"), p("camera_offset_down_m"), p("camera_offset_forward_m")]
        )[:2]
        self._path: tuple[str, np.ndarray, float] | None = None  # (frame, (N, 2) points, received at)
        path_topic = p("path_topic")
        if path_topic and self.world_frame:
            self.create_subscription(Path, path_topic, self._on_path, 10)
        self._newest_stamp_s: float | None = None

        if self.world_frame:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pub = self.create_publisher(PersonDetectionArray, trajectory_topic, 10)
        self.sub = self.create_subscription(PersonDetectionArray, detections_topic, self._on_detections, 10)
        where = (
            f"in '{self.world_frame}' via tf (camera -> '{self.ground_frame}' -> '{self.world_frame}')"
            if self.world_frame
            else f"in '{STATIC_FRAME}' from the static rig (camera_height_m={p('camera_height_m')}, "
            f"camera_pitch_deg={p('camera_pitch_deg')}); robot motion is not taken out"
        )
        self.get_logger().info(
            f"Subscribed to '{detections_topic}', publishing positions {where} on '{trajectory_topic}'"
        )

    def _message_time_s(self, stamp) -> float:
        if stamp.sec == 0 and stamp.nanosec == 0:
            self.get_logger().warning(
                "Input header stamps are unset (0) - timing trajectories by message arrival instead", once=True
            )
            return self.get_clock().now().nanoseconds * 1e-9
        return _stamp_s(stamp)

    def _camera_pose(self, msg: PersonDetectionArray) -> tuple[Transform, Transform] | None:
        """(camera in ground frame, ground frame in world frame) at the
        message's stamp, or None if tf can't say."""
        if not self.world_frame:
            return self.static_pose, Transform.identity()
        camera_frame = self.camera_frame or msg.header.frame_id
        if not camera_frame:
            self.get_logger().warning(
                "Detections have no header.frame_id and camera_frame is unset - no positions",
                throttle_duration_sec=10.0,
            )
            return None
        when = Time.from_msg(msg.header.stamp)
        timeout = self.tf_timeout if self._tf_failures < _TF_PATIENCE else Duration()
        try:
            camera = self.tf_buffer.lookup_transform(self.ground_frame, camera_frame, when, timeout)
            ground = self.tf_buffer.lookup_transform(self.world_frame, self.ground_frame, when, timeout)
            self._tf_failures = 0
        except TransformException as e:
            self._tf_failures += 1
            self.get_logger().warning(
                f"No transform at this frame's stamp ({e}) - no positions. On a rig without tf, set "
                "world_frame:=none to use the static camera_height_m / camera_pitch_deg instead.",
                throttle_duration_sec=10.0,
            )
            return None
        return transform_from_msg(camera.transform), transform_from_msg(ground.transform)

    def _on_path(self, msg: Path) -> None:
        points = []
        for pose in msg.poses:
            xy = (pose.pose.position.x, pose.pose.position.y)
            if not points or np.hypot(xy[0] - points[-1][0], xy[1] - points[-1][1]) > 0.05:
                points.append(xy)
        self._path = (msg.header.frame_id, np.array(points), self.get_clock().now().nanoseconds * 1e-9)

    def _fresh_path_in_world(self) -> np.ndarray | None:
        if self._path is None:
            return None
        frame, points, received = self._path
        if len(points) < 2:
            return None
        if self.path_timeout_s > 0 and self.get_clock().now().nanoseconds * 1e-9 - received > self.path_timeout_s:
            return None
        if not frame or frame == self.world_frame:
            return points
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, frame, Time(), self.tf_timeout)
        except TransformException as e:
            self.get_logger().warning(f"Planned path frame '{frame}' not in tf ({e}) - ignoring the plan",
                                      throttle_duration_sec=10.0)
            return None
        world_from_path = transform_from_msg(tf.transform)
        xyz = np.column_stack((points, np.zeros(len(points))))
        return (xyz @ world_from_path.rotation.T + world_from_path.translation)[:, :2]

    def _robot_motion(self, stamp_s: float, pose) -> collision.RobotMotion | None:
        if not self.world_frame:
            return collision.RobotMotion(self.static_robot_xy, np.zeros(2), None, collision.STATIC)
        if pose is None:
            return None
        position = pose[1].translation[:2].copy()
        velocity = self.robot_velocity.update(stamp_s, position)
        path = self._fresh_path_in_world()
        if path is not None:
            return collision.RobotMotion(position, velocity, path, collision.PATH)
        return collision.RobotMotion(position, velocity, None, collision.VELOCITY)

    def _on_detections(self, msg: PersonDetectionArray) -> None:
        stamp_s = self._message_time_s(msg.header.stamp)
        order = classify_stamp(stamp_s, self._newest_stamp_s)
        if order == STAMP_REORDERED:
            self.get_logger().warning("Dropping a message delivered out of order", throttle_duration_sec=5.0)
            return
        if order == STAMP_RESTART:
            self.get_logger().warning("Header stamp went back - the source restarted, resetting all trajectories")
            self.tracker.reset()
            self.robot_velocity.reset()
            self.course_hysteresis.reset()
        self._newest_stamp_s = stamp_s

        tracked_ids = {det.track_id for det in msg.detections if det.track_id >= 0}
        for det in msg.detections:
            for young_id in det.merged_track_ids:
                if young_id not in tracked_ids and self.tracker.merge(young_id, det.track_id):
                    self.course_hysteresis.merge(young_id, det.track_id)
                    self.get_logger().info(f"Track {young_id} was merged into {det.track_id}: trajectory kept")

        pose = self._camera_pose(msg)
        intrinsics = None
        if pose is not None:
            if msg.image_width and msg.image_height:
                intrinsics = self.camera_models.model_for(msg.image_width, msg.image_height)
            else:
                self.get_logger().warning(
                    "Detections carry no image size (image_width/height 0) - no positions", throttle_duration_sec=10.0
                )
        msg.position_frame = (self.world_frame or STATIC_FRAME) if intrinsics is not None else ""
        robot = self._robot_motion(stamp_s, pose) if intrinsics is not None else None
        msg.robot_motion_source = robot.source if robot is not None else ""

        for det in msg.detections:
            if det.track_id < 0:
                fill_detection(det, UNKNOWN)
                fill_collision(det, collision.UNKNOWN)
                continue
            measurement, posture = None, POSTURE_UNKNOWN
            if intrinsics is not None:
                measurement = detection_measurement(
                    det, intrinsics, pose[0], pose[1], self.noise,
                    self.shoulder_width_prior_m, self.person_height_prior_m, self.min_keypoint_conf,
                    self.torso_length_prior_m,
                )
                posture = detection_posture(det, intrinsics, pose[0], self.posture_params)
            estimate = self.tracker.update(det.track_id, stamp_s, measurement, posture)
            fill_detection(det, estimate)
            course = collision.assess_estimate(estimate, robot, **self.collision_args)
            fill_collision(det, self.course_hysteresis.update(det.track_id, stamp_s, course))
        # human_tracking publishes every live track (LOST_* included) in every
        # message, so an ID missing here was forgotten.
        self.tracker.prune(tracked_ids)
        self.course_hysteresis.prune(tracked_ids)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C / SIGINT from ros2 launch
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()  # the SIGINT handler may already have shut the context down


if __name__ == "__main__":
    main()
