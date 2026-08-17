"""
replay.launch.py — Full pipeline: bag playback + EKF localization.

Usage (inside Docker ros container):
  ros2 launch nclt_localization replay.launch.py bag_path:=/bags/2012-01-08

Arguments:
  bag_path   Path to the ROS2 bag directory (default: /bags/2012-01-08)
  rate       Playback rate multiplier (default: 1.0)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg = get_package_share_directory('nclt_localization')

    bag_path_arg = DeclareLaunchArgument(
        'bag_path',
        default_value='/bags/2012-01-08',
        description='Path to the ROS2 bag directory to replay',
    )

    rate_arg = DeclareLaunchArgument(
        'rate',
        default_value='1.0',
        description='Bag playback rate multiplier (e.g. 0.5 for half speed)',
    )

    # ros2 bag play with --clock so all nodes use sim time from the bag
    bag_play = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'play',
            LaunchConfiguration('bag_path'),
            '--clock',
            '--rate', LaunchConfiguration('rate'),
        ],
        output='screen',
    )

    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg, 'launch', 'localization.launch.py')
        ),
    )

    return LaunchDescription([
        bag_path_arg,
        rate_arg,
        bag_play,
        localization,
    ])
