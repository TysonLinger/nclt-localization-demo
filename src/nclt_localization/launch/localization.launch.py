"""
localization.launch.py — EKF localization pipeline (without bag playback).

Launches:
  - Static transforms (base_link → imu_link, gps_link)
  - robot_localization ekf_node (IMU + wheels + GPS fusion)
  - robot_localization navsat_transform_node (GPS lat/lon → local frame)
  - evaluation_node (logs EKF vs ground truth to CSV)

Can be included from replay.launch.py (which adds bag playback).
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _euler_to_quat(roll, pitch, yaw):
    """Convert ZYX Euler angles (radians) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def generate_launch_description():
    pkg = get_package_share_directory('nclt_localization')
    ekf_params = os.path.join(pkg, 'config', 'ekf.yaml')
    navsat_params = os.path.join(pkg, 'config', 'navsat.yaml')

    # ── Sensor-to-body transforms (NCLT Table 4, converted FRD→FLU) ──────────
    #
    # FRD→FLU: negate y and z translations; pitch and roll swap signs on y/z.
    #   translation: (x_flu, y_flu, z_flu) = (x_frd, -y_frd, -z_frd)
    #   rotation:    (roll_flu, pitch_flu, yaw_flu) = (roll_frd, -pitch_frd, yaw_frd)
    #
    # IMU (Microstrain): FRD (-0.11, -0.18, -0.71), no rotation
    imu_xyz = [-0.11, 0.18, 0.71]
    imu_q = _euler_to_quat(0.0, 0.0, 0.0)

    # GPS RTK (NovAtel): FRD (-0.24, 0, -1.24), no rotation
    gps_xyz = [-0.24, 0.0, 1.24]
    gps_q = _euler_to_quat(0.0, 0.0, 0.0)

    def _tf_args(xyz, qxyzw, parent, child):
        """Build static_transform_publisher argument list (named flags, Humble format)."""
        return [
            '--x', str(xyz[0]),
            '--y', str(xyz[1]),
            '--z', str(xyz[2]),
            '--qx', str(qxyzw[0]),
            '--qy', str(qxyzw[1]),
            '--qz', str(qxyzw[2]),
            '--qw', str(qxyzw[3]),
            '--frame-id', parent,
            '--child-frame-id', child,
        ]

    return LaunchDescription([

        # ── Static transforms ─────────────────────────────────────────────────
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='imu_tf',
            arguments=_tf_args(imu_xyz, imu_q, 'base_link', 'imu_link'),
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='gps_tf',
            arguments=_tf_args(gps_xyz, gps_q, 'base_link', 'gps_link'),
            parameters=[{'use_sim_time': True}],
        ),
        # ── EKF localization node ─────────────────────────────────────────────
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[ekf_params, {'use_sim_time': True}],
        ),

        # ── NavSat transform: GPS lat/lon → local EKF frame ───────────────────
        # Subscribes to /gps/fix and /odometry/filtered, publishes /odometry/gps.
        Node(
            package='robot_localization',
            executable='navsat_transform_node',
            name='navsat_transform_node',
            output='screen',
            parameters=[navsat_params, {'use_sim_time': True}],
            remappings=[
                # navsat_transform subscribes to 'imu' (not 'imu/data') in
                # ROS2. With use_odometry_yaw=true it creates no IMU
                # subscription at all, but the remap must target the right
                # name so flipping that flag doesn't silently break.
                ('imu', '/imu/data'),
                ('gps/fix', '/gps/fix'),
                ('odometry/filtered', '/odometry/filtered'),
                ('odometry/gps', '/odometry/gps'),
            ],
        ),

        # ── Evaluation node: log EKF vs ground truth to CSV ───────────────────
        Node(
            package='nclt_localization',
            executable='evaluation_node',
            name='evaluation_node',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
    ])
