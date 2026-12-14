import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(get_package_share_directory("human_trajectory"), "config", "human_trajectory.yaml"),
        description="Path to a yaml file with trajectory_node parameters.",
    )
    # The static camera height/tilt (used only with world_frame:=none) come from
    # the same rig file the gaze stage reads.
    robot_rig_file_arg = DeclareLaunchArgument(
        "robot_rig_file",
        default_value=os.path.join(get_package_share_directory("human_gaze"), "config", "robot_rig.yaml"),
        description="Your robot's camera height/tilt calibration - see human_gaze/config/robot_rig.yaml.",
    )
    world_frame_arg = DeclareLaunchArgument(
        "world_frame",
        default_value="odom",
        description="World frame for positions, via tf; none = no tf, static rig from robot_rig_file.",
    )
    ground_frame_arg = DeclareLaunchArgument(
        "ground_frame",
        default_value="base_footprint",
        description="A tf frame whose z = 0 plane is the floor, z up (gives the camera's height and tilt).",
    )

    node = Node(
        package="human_trajectory",
        executable="trajectory_node",
        name="trajectory_node",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            LaunchConfiguration("robot_rig_file"),
            {
                "world_frame": ParameterValue(LaunchConfiguration("world_frame"), value_type=str),
                "ground_frame": ParameterValue(LaunchConfiguration("ground_frame"), value_type=str),
            },
        ],
    )

    return LaunchDescription([params_file_arg, robot_rig_file_arg, world_frame_arg, ground_frame_arg, node])
