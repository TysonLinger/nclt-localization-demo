"""
Coordinate frame conversions for the NCLT dataset.

NCLT raw data uses:
  World frame: NED  (x=North, y=East,    z=Down)
  Body frame:  FRD  (x=Forward, y=Right, z=Down)

ROS2 conventions (REP-103):
  World frame: ENU  (x=East, y=North,   z=Up)
  Body frame:  FLU  (x=Forward, y=Left, z=Up)

All functions operate element-wise on numpy scalars or arrays.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------


def ned_to_enu_position(
    x_ned: np.ndarray, y_ned: np.ndarray, z_ned: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a 3-D position vector from NED to ENU.

        x_enu =  y_ned   (East  = NED East)
        y_enu =  x_ned   (North = NED North)
        z_enu = -z_ned   (Up    = -NED Down)
    """
    return y_ned.copy(), x_ned.copy(), -z_ned


# ---------------------------------------------------------------------------
# Body-frame vectors (FRD → FLU)
# ---------------------------------------------------------------------------


def frd_to_flu_vector(
    x_frd: np.ndarray, y_frd: np.ndarray, z_frd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a 3-D vector expressed in FRD body frame to FLU body frame.

        x_flu =  x_frd   (Forward unchanged)
        y_flu = -y_frd   (Left = -Right)
        z_flu = -z_frd   (Up   = -Down)
    """
    return x_frd.copy(), -y_frd, -z_frd


# Convenience aliases used in bag_converter
def frd_to_flu_accel(
    ax: np.ndarray, ay: np.ndarray, az: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert linear acceleration from FRD to FLU body frame."""
    return frd_to_flu_vector(ax, ay, az)


def frd_to_flu_gyro(
    gx: np.ndarray, gy: np.ndarray, gz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert angular velocity from FRD to FLU body frame."""
    return frd_to_flu_vector(gx, gy, gz)


# ---------------------------------------------------------------------------
# Euler angles
# ---------------------------------------------------------------------------


def ned_to_enu_euler(
    roll: np.ndarray, pitch: np.ndarray, heading: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert Euler angles from the NED/FRD convention used by NCLT to the
    ENU/FLU convention expected by ROS2.

        roll_enu  =  roll_ned
        pitch_enu = -pitch_ned
        yaw_enu   =  π/2 - heading_ned   (heading from North CW → from East CCW)
    """
    roll_enu = roll.copy() if hasattr(roll, "copy") else np.asarray(roll)
    pitch_enu = -np.asarray(pitch)
    yaw_enu = math.pi / 2.0 - np.asarray(heading)
    return roll_enu, pitch_enu, yaw_enu


# ---------------------------------------------------------------------------
# Euler → quaternion
# ---------------------------------------------------------------------------


def euler_to_quaternion(
    roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert ZYX Euler angles (roll=φ, pitch=θ, yaw=ψ) to unit quaternion.

    Follows the aerospace / ROS2 ZYX intrinsic convention:
        q = R_z(ψ) · R_y(θ) · R_x(φ)

    Inputs may be numpy scalars or arrays.

    Returns:
        qx, qy, qz, qw  — components of the unit quaternion
    """
    roll = np.asarray(roll, dtype=np.float64)
    pitch = np.asarray(pitch, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)

    cr = np.cos(roll  * 0.5)
    sr = np.sin(roll  * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw   * 0.5)
    sy = np.sin(yaw   * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return qx, qy, qz, qw


# ---------------------------------------------------------------------------
# GPS
# ---------------------------------------------------------------------------


def gps_rad_to_deg(
    lat_rad: np.ndarray, lon_rad: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert GPS latitude/longitude from radians to degrees."""
    return np.degrees(lat_rad), np.degrees(lon_rad)


# ---------------------------------------------------------------------------
# Timestamp utilities
# ---------------------------------------------------------------------------


def decimate_by_time(ts_us: np.ndarray, period_us: int) -> np.ndarray:
    """
    Indices of a near-uniform time subsample of a sorted timestamp array.

    Keeps the first sample, then the next sample whose timestamp is at least
    ``period_us`` after the last kept one, and so on. Used to thin the ~48 Hz
    magnetometer stream down to ~1 Hz before fusing it as an absolute heading
    anchor: fusing all 48 Hz samples treats correlated magnetometer noise as
    independent and over-weights it (the failure mode that previously pinned
    EKF heading to the raw magnetometer).

    Args:
        ts_us: (N,) ascending timestamps (microseconds)
        period_us: minimum spacing between kept samples (microseconds)

    Returns:
        (M,) int array of kept indices (M ≤ N).
    """
    ts = np.asarray(ts_us)
    if len(ts) == 0:
        return np.array([], dtype=int)
    keep = []
    next_t = int(ts[0])
    period = int(period_us)
    for i in range(len(ts)):
        t = int(ts[i])
        if t >= next_t:
            keep.append(i)
            next_t = t + period
    return np.array(keep, dtype=int)


def utime_to_ros_stamp(utime_us: int) -> Tuple[int, int]:
    """
    Convert a NCLT microsecond timestamp to a ROS2 (sec, nanosec) pair.

    Args:
        utime_us — integer microseconds since UNIX epoch

    Returns:
        (sec, nanosec) — both non-negative integers
    """
    sec = int(utime_us) // 1_000_000
    nanosec = (int(utime_us) % 1_000_000) * 1_000
    return sec, nanosec


def utime_to_ns(utime_us: int) -> int:
    """Convert microseconds to nanoseconds (for rosbags Writer.write())."""
    return int(utime_us) * 1_000
