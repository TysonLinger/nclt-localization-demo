"""
localization_custom.launch.py — Custom 2D EKF pipeline (without bag playback).

Identical to localization.launch.py EXCEPT the localization filter: this swaps
robot_localization's ekf_node for our custom_ekf_node (nclt_localization). The
static transforms, navsat_transform_node, and evaluation_node are unchanged, so
the only thing differing between the two pipelines is the filter — a clean
baseline-vs-custom comparison. The robot_localization ekf.yaml is not loaded.

Can be included from replay_custom.launch.py (which adds bag playback).
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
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
    custom_ekf_params = os.path.join(pkg, 'config', 'custom_ekf.yaml')
    navsat_params = os.path.join(pkg, 'config', 'navsat.yaml')

    # ── Sensor-to-body transforms (NCLT Table 4, converted FRD→FLU) ──────────
    # (Identical to localization.launch.py.)
    imu_xyz = [-0.11, 0.18, 0.71]
    imu_q = _euler_to_quat(0.0, 0.0, 0.0)

    gps_xyz = [-0.24, 0.0, 1.24]
    gps_q = _euler_to_quat(0.0, 0.0, 0.0)

    def _tf_args(xyz, qxyzw, parent, child):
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
        # ── Custom 2D EKF localization node (replaces ekf_node) ───────────────
        Node(
            package='nclt_localization',
            executable='custom_ekf_node',
            name='custom_ekf_node',
            output='screen',
            parameters=[custom_ekf_params, {'use_sim_time': True}],
        ),

        # ── NavSat transform: GPS lat/lon → local EKF frame ───────────────────
        # Unchanged from the baseline: subscribes to /gps/fix and
        # /odometry/filtered, publishes /odometry/gps.
        Node(
            package='robot_localization',
            executable='navsat_transform_node',
            name='navsat_transform_node',
            output='screen',
            parameters=[navsat_params, {'use_sim_time': True}],
            remappings=[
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
