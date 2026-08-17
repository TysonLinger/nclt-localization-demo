"""
evaluation_node.py — Log EKF pose vs ground truth to CSV for offline analysis.

Subscribes to:
  /odometry/filtered  (nav_msgs/Odometry) — EKF output, frame: odom
  /ground_truth       (nav_msgs/Odometry) — NCLT ground truth, frame: map
  /odometry/gps       (nav_msgs/Odometry) — GPS projected into odom frame

For each EKF message, finds the nearest ground truth by timestamp and writes
a row to the output CSV. Raw positions from both frames are logged as-is;
frame alignment for ATE computation is handled offline in scripts/evaluate.py.

Output CSV columns:
  timestamp, ekf_x, ekf_y, ekf_z, ekf_yaw,
  gt_x, gt_y, gt_z, gt_yaw,
  dt_gt_sec, cov_x, cov_y, cov_yaw,
  ekf_vx, ekf_vy, gps_x, gps_y, dt_gps_sec

The cov_* columns are the EKF's reported pose covariance diagonal elements
(variances in m² or rad²). These show when the filter is uncertain — large
values indicate dead-reckoning periods without GPS correction.

ekf_vx/ekf_vy are the EKF body-frame velocities. vy should stay near zero
for a differential-drive platform — a growing |vy| is the signature of an
unobserved lateral velocity state carrying the filter away.

gps_x/gps_y are the most recent /odometry/gps position (the GPS fix as the
EKF actually receives it, in the odom frame); dt_gps_sec is its age relative
to the row's EKF timestamp (NaN until the first GPS message). Large EKF-vs-GPS
disagreement with small dt_gps_sec identifies GPS-vs-prediction conflicts
directly.
"""

import csv
import math
import os
from collections import deque

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


class EvaluationNode(Node):

    def __init__(self):
        super().__init__('evaluation_node')

        self.declare_parameter('output_csv', '/figures/evaluation.csv')
        output_path = self.get_parameter('output_csv').get_parameter_value().string_value

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        self._gt_buffer = deque(maxlen=300)  # ~3 s of ground truth at 100 Hz
        self._last_gps = None                # most recent /odometry/gps message
        self._row_count = 0

        self._csv_file = open(output_path, 'w', newline='')
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow([
            'timestamp',
            'ekf_x', 'ekf_y', 'ekf_z', 'ekf_yaw',
            'gt_x', 'gt_y', 'gt_z', 'gt_yaw',
            'dt_gt_sec',
            'cov_x', 'cov_y', 'cov_yaw',
            'ekf_vx', 'ekf_vy',
            'gps_x', 'gps_y', 'dt_gps_sec',
        ])

        self.create_subscription(Odometry, '/ground_truth', self._gt_cb, 200)
        self.create_subscription(Odometry, '/odometry/filtered', self._ekf_cb, 100)
        self.create_subscription(Odometry, '/odometry/gps', self._gps_cb, 50)

        self.get_logger().info(f'Evaluation node writing to: {output_path}')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _gt_cb(self, msg: Odometry) -> None:
        self._gt_buffer.append(msg)

    def _gps_cb(self, msg: Odometry) -> None:
        self._last_gps = msg

    def _ekf_cb(self, msg: Odometry) -> None:
        if not self._gt_buffer:
            return

        ekf_t = _stamp_to_sec(msg.header.stamp)

        # Nearest ground truth by timestamp
        nearest = min(
            self._gt_buffer,
            key=lambda m: abs(_stamp_to_sec(m.header.stamp) - ekf_t),
        )
        gt_t = _stamp_to_sec(nearest.header.stamp)
        dt = gt_t - ekf_t

        # Skip if ground truth is more than 1 s away (pipeline not yet synced)
        if abs(dt) > 1.0:
            return

        ekf_pos = msg.pose.pose.position
        ekf_yaw = _quat_to_yaw(msg.pose.pose.orientation)

        gt_pos = nearest.pose.pose.position
        gt_yaw = _quat_to_yaw(nearest.pose.pose.orientation)

        # EKF pose covariance: 6x6 row-major [x, y, z, roll, pitch, yaw]
        # Extract diagonal variances for x (index 0), y (index 7), yaw (index 35)
        cov = msg.pose.covariance
        cov_x   = cov[0]    # x variance (m²)
        cov_y   = cov[7]    # y variance (m²)
        cov_yaw = cov[35]   # yaw variance (rad²)

        # EKF body-frame velocity (vy should stay ~0 on a nonholonomic platform)
        ekf_vx = msg.twist.twist.linear.x
        ekf_vy = msg.twist.twist.linear.y

        # Most recent GPS position as projected into the odom frame
        if self._last_gps is not None:
            gps_pos = self._last_gps.pose.pose.position
            gps_x, gps_y = f'{gps_pos.x:.4f}', f'{gps_pos.y:.4f}'
            dt_gps = ekf_t - _stamp_to_sec(self._last_gps.header.stamp)
            dt_gps_s = f'{dt_gps:.6f}'
        else:
            gps_x, gps_y, dt_gps_s = 'nan', 'nan', 'nan'

        self._writer.writerow([
            f'{ekf_t:.6f}',
            f'{ekf_pos.x:.4f}', f'{ekf_pos.y:.4f}', f'{ekf_pos.z:.4f}',
            f'{ekf_yaw:.6f}',
            f'{gt_pos.x:.4f}', f'{gt_pos.y:.4f}', f'{gt_pos.z:.4f}',
            f'{gt_yaw:.6f}',
            f'{dt:.6f}',
            f'{cov_x:.6f}', f'{cov_y:.6f}', f'{cov_yaw:.6f}',
            f'{ekf_vx:.4f}', f'{ekf_vy:.4f}',
            gps_x, gps_y, dt_gps_s,
        ])

        self._row_count += 1
        # Flush periodically so data is visible if the node is killed mid-run
        if self._row_count % 50 == 0:
            self._csv_file.flush()
            self.get_logger().info(
                f'Evaluation: {self._row_count} rows logged',
                throttle_duration_sec=10.0,
            )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def destroy_node(self):
        self._csv_file.flush()
        self._csv_file.close()
        self.get_logger().info(
            f'Evaluation node shutting down — {self._row_count} rows written.'
        )
        super().destroy_node()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _quat_to_yaw(q) -> float:
    """Extract yaw from a quaternion (ZYX convention)."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = EvaluationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
