"""
custom_ekf_node.py — ROS2 wrapper around the custom 2D EKF (nclt_tools.ekf2d).

A drop-in alternative to the robot_localization ``ekf_node``: it consumes the
SAME inputs and publishes the SAME ``/odometry/filtered`` + ``odom→base_link``
TF, so the rest of the pipeline (navsat_transform, evaluation_node,
evaluate.py / diagnose_divergence.py / classify_spikes.py) is unchanged and the
two filters can be compared apples-to-apples. The robot_localization config is
left completely untouched; selecting this node is purely a launch-file choice.

All estimation lives in ``nclt_tools.ekf2d.EKF2D`` (pure NumPy, unit-tested
offline). This node is only plumbing: unpack messages → call predict/update →
pack the result back into ROS messages.

Inputs:
  /imu/data       sensor_msgs/Imu       gyro yaw rate (angular_velocity.z) → predict
  /odometry/gps   nav_msgs/Odometry     navsat-projected x/y (odom frame)  → update_gps
  /odom/wheels    geometry_msgs/TwistWithCovarianceStamped  forward speed  → update_speed
  /imu/yaw        sensor_msgs/Imu       decimated declination-corrected mag yaw → update_yaw

Outputs:
  /odometry/filtered  nav_msgs/Odometry  fused pose+twist (frame odom, child base_link)
  TF odom→base_link
  (optional) a per-GPS-update state CSV with the b_gyro trajectory + gate stats.

Initialization (breaks the navsat chicken-and-egg): navsat_transform_node needs
a /odometry/filtered message before it can compute its one-time UTM→odom
transform and start emitting /odometry/gps. So we initialize on the first
/imu/yaw — heading from that message, position at the ORIGIN — and begin
publishing immediately. navsat then anchors the GPS datum to our origin, so the
first /odometry/gps arrives near (0,0): initializing at the origin is equivalent
to "anchor at the first GPS fix," without the deadlock. Heading comes from the
magnetometer anchor, so there is no uncorrected init heading offset (the
failure mode of initializing yaw to 0 instead).
"""

import csv
import math
import os

import rclpy
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from nclt_tools.ekf2d import EKF2D, IDX_B, IDX_PSI, IDX_V, IDX_X, IDX_Y


class CustomEkfNode(Node):

    def __init__(self):
        super().__init__('custom_ekf_node')

        # ── Frames / TF ──────────────────────────────────────────────────────
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_link_frame', 'base_link')
        self.declare_parameter('publish_tf', True)
        self._odom_frame = self.get_parameter('odom_frame').value
        self._base_frame = self.get_parameter('base_link_frame').value
        self._publish_tf = self.get_parameter('publish_tf').value

        # ── Filter tuning (forwarded straight into EKF2D) ────────────────────
        self.declare_parameter('q_xy', 0.01)
        self.declare_parameter('q_psi', 1.0e-5)
        self.declare_parameter('q_v', 1.0)
        self.declare_parameter('q_b', 1.0e-8)
        self.declare_parameter('sigma_gyro', 0.01)
        self.declare_parameter('gate_gps', 13.8)
        self.declare_parameter('gate_speed', 10.0)
        self.declare_parameter('gate_yaw', 10.0)
        self.declare_parameter('reanchor_timeout', 5.0)
        self.declare_parameter('reanchor_position_var', 1.0e4)

        self._ekf = EKF2D(
            q_xy=self.get_parameter('q_xy').value,
            q_psi=self.get_parameter('q_psi').value,
            q_v=self.get_parameter('q_v').value,
            q_b=self.get_parameter('q_b').value,
            sigma_gyro=self.get_parameter('sigma_gyro').value,
            gate_gps=self.get_parameter('gate_gps').value,
            gate_speed=self.get_parameter('gate_speed').value,
            gate_yaw=self.get_parameter('gate_yaw').value,
            reanchor_timeout=self.get_parameter('reanchor_timeout').value,
            reanchor_position_var=self.get_parameter('reanchor_position_var').value,
        )

        # ── Initial covariances ──────────────────────────────────────────────
        self.declare_parameter('init_var_xy', 25.0)
        self.declare_parameter('init_var_psi', 0.04)
        self.declare_parameter('init_var_v', 1.0)
        self.declare_parameter('init_var_b', 2.5e-6)

        # Fallback measurement variances if a message carries none (cov all 0).
        self.declare_parameter('default_yaw_var', 0.04)
        self.declare_parameter('default_speed_var', 0.05)
        self.declare_parameter('default_gps_var', 1.0)
        self._default_yaw_var = self.get_parameter('default_yaw_var').value
        self._default_speed_var = self.get_parameter('default_speed_var').value
        self._default_gps_var = self.get_parameter('default_gps_var').value

        # Floor on the GPS position variance. The converter hands mode-3 RTK an
        # extremely tight 0.04 m^2 (0.2 m) covariance; fused repeatedly that
        # collapses the position covariance toward zero, where floating-point
        # noise dips it NEGATIVE — a non-PSD P then yields a corrupted Kalman
        # gain that flings the state kilometres (the 4.8 km dead-reckon spikes).
        # Flooring at (0.5 m)^2 keeps the filter from becoming overconfident and
        # keeps P safely positive-definite, at negligible cost to accuracy.
        self.declare_parameter('min_gps_var', 0.25)
        self._min_gps_var = self.get_parameter('min_gps_var').value

        # Skip a predict across a suspiciously large time gap (treat as a
        # discontinuity rather than dumping a huge dt into the motion model).
        self.declare_parameter('max_predict_dt', 1.0)
        self._max_predict_dt = self.get_parameter('max_predict_dt').value

        # ── Optional state log (b_gyro trajectory + GPS gate stats) ──────────
        self.declare_parameter('state_log_csv', '/figures/custom_ekf_state.csv')
        self._state_log_path = self.get_parameter('state_log_csv').value
        self._state_writer = None
        self._state_file = None
        self._state_rows = 0

        self._last_imu_t = None
        self._gps_accepted = 0
        self._gps_rejected = 0
        self._gps_reanchored = 0

        # ── Pub/sub ──────────────────────────────────────────────────────────
        self._odom_pub = self.create_publisher(Odometry, '/odometry/filtered', 10)
        self._tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(Imu, '/imu/data', self._imu_cb, 50)
        self.create_subscription(Imu, '/imu/yaw', self._yaw_cb, 10)
        self.create_subscription(Odometry, '/odometry/gps', self._gps_cb, 10)
        self.create_subscription(
            TwistWithCovarianceStamped, '/odom/wheels', self._wheel_cb, 10
        )

        self.get_logger().info(
            'Custom 2D EKF node up; waiting for first /imu/yaw to initialize '
            '(heading anchor, position at origin).'
        )

    # ── Initialization ───────────────────────────────────────────────────────
    def _maybe_init(self, psi0: float, stamp) -> None:
        self._ekf.initialize(
            0.0, 0.0, psi0,
            v0=0.0, b0=0.0,
            var_xy=self.get_parameter('init_var_xy').value,
            var_psi=self.get_parameter('init_var_psi').value,
            var_v=self.get_parameter('init_var_v').value,
            var_b=self.get_parameter('init_var_b').value,
        )
        self._open_state_log()
        # Publish immediately so navsat_transform can compute its UTM→odom
        # transform and begin emitting /odometry/gps.
        self._publish(stamp)
        self.get_logger().info(
            f'Initialized: psi0 = {math.degrees(psi0):.1f}° (from /imu/yaw), '
            'position at origin.'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def _imu_cb(self, msg: Imu) -> None:
        """Gyro yaw rate drives the prediction step."""
        if not self._ekf.initialized:
            return
        t = _stamp_to_sec(msg.header.stamp)
        if self._last_imu_t is not None:
            dt = t - self._last_imu_t
            if 0.0 < dt <= self._max_predict_dt:
                self._ekf.predict(msg.angular_velocity.z, dt)
        self._last_imu_t = t
        self._publish(msg.header.stamp)

    def _yaw_cb(self, msg: Imu) -> None:
        """Absolute heading anchor (and the initialization trigger)."""
        yaw = _quat_to_yaw(msg.orientation)
        if not self._ekf.initialized:
            self._maybe_init(yaw, msg.header.stamp)
            return
        var = msg.orientation_covariance[8]
        if not var > 0.0:
            var = self._default_yaw_var
        self._ekf.update_yaw(yaw, var)

    def _wheel_cb(self, msg: TwistWithCovarianceStamped) -> None:
        """Forward wheel speed."""
        if not self._ekf.initialized:
            return
        var = msg.twist.covariance[0]
        if not var > 0.0:
            var = self._default_speed_var
        self._ekf.update_speed(msg.twist.twist.linear.x, var)

    def _gps_cb(self, msg: Odometry) -> None:
        """Absolute position fix (navsat-projected into the odom frame)."""
        if not self._ekf.initialized:
            return
        cov = msg.pose.covariance
        # Diagonal GPS covariance, floored at min_gps_var. Diagonal (we drop
        # navsat's x-y cross term) guarantees R is positive-definite — keeping
        # the off-diagonal while flooring only the diagonal can make R, and thus
        # the innovation covariance S, indefinite, which yields a negative
        # chi-square distance and a corrupted gain. The floor keeps the position
        # covariance from collapsing to where it goes non-PSD numerically.
        if cov[0] > 0.0 and cov[7] > 0.0:
            R = [[max(cov[0], self._min_gps_var), 0.0],
                 [0.0, max(cov[7], self._min_gps_var)]]
        else:
            R = max(self._default_gps_var, self._min_gps_var)
        t = _stamp_to_sec(msg.header.stamp)
        res = self._ekf.update_gps(
            t, msg.pose.pose.position.x, msg.pose.pose.position.y, R
        )

        if res.reanchored:
            self._gps_reanchored += 1
            self.get_logger().warn(
                f'GPS re-anchor (rejection streak exceeded timeout); '
                f'mahalanobis²={res.mahalanobis:.1f}'
            )
        elif res.accepted:
            self._gps_accepted += 1
        else:
            self._gps_rejected += 1

        self._log_state(t, res)

    # ── Publishing ─────────────────────────────────────────────────────────────
    def _publish(self, stamp) -> None:
        x = self._ekf.x
        P = self._ekf.P
        psi = x[IDX_PSI]
        qz, qw = math.sin(psi / 2.0), math.cos(psi / 2.0)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame
        odom.pose.pose.position.x = float(x[IDX_X])
        odom.pose.pose.position.y = float(x[IDX_Y])
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        # Map the (x, y, psi) covariance block into the 6x6 pose covariance
        # ([x, y, z, roll, pitch, yaw], row-major). evaluation_node reads the
        # x/y/yaw diagonals (indices 0, 7, 35).
        pc = [0.0] * 36
        pc[0], pc[1], pc[5] = P[IDX_X, IDX_X], P[IDX_X, IDX_Y], P[IDX_X, IDX_PSI]
        pc[6], pc[7], pc[11] = P[IDX_Y, IDX_X], P[IDX_Y, IDX_Y], P[IDX_Y, IDX_PSI]
        pc[30], pc[31], pc[35] = P[IDX_PSI, IDX_X], P[IDX_PSI, IDX_Y], P[IDX_PSI, IDX_PSI]
        odom.pose.covariance = [float(v) for v in pc]

        # Forward speed only; vy is 0 by construction (nonholonomic model) — a
        # flat-zero ekf_vy column in the evaluation CSV is the visible proof
        # that lateral velocity can never run away here.
        odom.twist.twist.linear.x = float(x[IDX_V])
        odom.twist.twist.linear.y = 0.0
        tc = [0.0] * 36
        tc[0] = float(P[IDX_V, IDX_V])
        odom.twist.covariance = tc

        self._odom_pub.publish(odom)

        if self._publish_tf:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = self._odom_frame
            tf.child_frame_id = self._base_frame
            tf.transform.translation.x = float(x[IDX_X])
            tf.transform.translation.y = float(x[IDX_Y])
            tf.transform.translation.z = 0.0
            tf.transform.rotation.z = qz
            tf.transform.rotation.w = qw
            self._tf_broadcaster.sendTransform(tf)

    # ── State logging ──────────────────────────────────────────────────────────
    def _open_state_log(self) -> None:
        if not self._state_log_path:
            return
        os.makedirs(os.path.dirname(self._state_log_path), exist_ok=True)
        self._state_file = open(self._state_log_path, 'w', newline='')
        self._state_writer = csv.writer(self._state_file)
        self._state_writer.writerow([
            'timestamp', 'x', 'y', 'psi', 'v',
            'b_gyro', 'b_gyro_deg_per_hr',
            'gps_accepted', 'gps_reanchored', 'gps_mahalanobis',
        ])

    def _log_state(self, t: float, res) -> None:
        if self._state_writer is None:
            return
        x = self._ekf.x
        b = x[IDX_B]
        self._state_writer.writerow([
            f'{t:.6f}',
            f'{x[IDX_X]:.4f}', f'{x[IDX_Y]:.4f}', f'{x[IDX_PSI]:.6f}',
            f'{x[IDX_V]:.4f}',
            f'{b:.8f}', f'{math.degrees(b) * 3600.0:.2f}',
            int(res.accepted), int(res.reanchored), f'{res.mahalanobis:.3f}',
        ])
        # Flush periodically so the b_gyro trajectory and gate stats are
        # inspectable mid-run (e.g. to validate a tuning change in ~10 min
        # rather than waiting for the full replay).
        self._state_rows += 1
        if self._state_rows % 25 == 0:
            self._state_file.flush()

    # ── Lifecycle ──────────────────────────────────────────────────────────────
    def destroy_node(self):
        if self._state_file is not None:
            self._state_file.flush()
            self._state_file.close()
        if self._ekf.initialized:
            b = self._ekf.x[IDX_B]
            self.get_logger().info(
                f'Custom EKF shutdown. GPS accepted={self._gps_accepted}, '
                f'rejected={self._gps_rejected}, reanchored={self._gps_reanchored}. '
                f'Final b_gyro={b:.6f} rad/s ({math.degrees(b) * 3600.0:.1f} °/hr).'
            )
        super().destroy_node()


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _quat_to_yaw(q) -> float:
    """Extract yaw from a quaternion (ZYX convention)."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


# ── Entry point ─────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = CustomEkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
