import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_config_path = os.path.join(
        get_package_share_directory("human_tracking"),
        "config",
        "human_tracking.yaml",
    )

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_config_path,
        description="Path to a yaml file with human_tracking_node parameters.",
    )

    world_frame_arg = DeclareLaunchArgument(
        "world_frame",
        default_value="odom",
        description="Frame the camera's rotation is read in for camera-motion compensation (via tf); "
        "none = compensation off.",
    )

    node = Node(
        package="human_tracking",
        executable="human_tracking_node",
        name="human_tracking_node",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"world_frame": ParameterValue(LaunchConfiguration("world_frame"), value_type=str)},
        ],
    )

    return LaunchDescription([params_file_arg, world_frame_arg, node])
