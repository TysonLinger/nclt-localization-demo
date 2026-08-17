"""
NCLT dataset file readers.

All readers return numpy arrays.  Timestamps are in microseconds (uint64).
Raw values are returned as-is from the files — unit conversion and coordinate
frame changes happen in transforms.py and bag_converter.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


def read_wheels(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read wheel encoder velocities.

    File format (wheels.csv):
        col 1: utime   — microseconds since UNIX epoch
        col 2: v_left  — left wheel speed  (m/s)
        col 3: v_right — right wheel speed (m/s)

    Returns:
        timestamps  — (N,) uint64, microseconds
        v_left      — (N,) float64, m/s
        v_right     — (N,) float64, m/s
    """
    data = np.loadtxt(path, delimiter=",", dtype=np.float64)
    timestamps = data[:, 0].astype(np.uint64)
    v_left = data[:, 1]
    v_right = data[:, 2]
    return timestamps, v_left, v_right


def read_imu(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read IMU raw measurements (Microstrain 3DM-GX3-45).

    File format (ms25.csv), 10 columns:
        col 1:   utime          — microseconds
        col 2-4: mag_x/y/z     — Gauss (not used in EKF)
        col 5-7: accel_x/y/z   — m/s², body FRD frame
        col 8-10: gyro_x/y/z   — rad/s, body FRD frame
                                  (called rot_r, rot_p, rot_h in the paper)

    Returns:
        timestamps  — (N,) uint64, microseconds
        accel_xyz   — (N, 3) float64, m/s², FRD frame
        gyro_xyz    — (N, 3) float64, rad/s, FRD frame
    """
    data = np.loadtxt(path, delimiter=",", dtype=np.float64)
    timestamps = data[:, 0].astype(np.uint64)
    accel_xyz = data[:, 4:7]   # cols 5-7 (0-indexed 4:7)
    gyro_xyz = data[:, 7:10]   # cols 8-10 (0-indexed 7:10)
    return timestamps, accel_xyz, gyro_xyz


def read_imu_euler(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read IMU Euler angles from the IMU's internal filter.

    File format (ms25_euler.csv), 4 columns:
        col 1: utime    — microseconds
        col 2: roll     — radians, NED body frame
        col 3: pitch    — radians, NED body frame
        col 4: heading  — radians, NED body frame (yaw from North, clockwise)

    Returns:
        timestamps — (N,) uint64, microseconds
        roll       — (N,) float64, radians
        pitch      — (N,) float64, radians
        heading    — (N,) float64, radians
    """
    data = np.loadtxt(path, delimiter=",", dtype=np.float64)
    timestamps = data[:, 0].astype(np.uint64)
    roll = data[:, 1]
    pitch = data[:, 2]
    heading = data[:, 3]
    return timestamps, roll, pitch, heading


def read_gps_rtk(
    path: Path | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read RTK GPS fixes (NovAtel DL-4, ~1 Hz).

    File format (gps_rtk.csv), 8 columns:
        col 1: utime     — microseconds
        col 2: mode      — 0=no update, 1=no fix, 2=lat/lon valid, 3=altitude valid
        col 3: num_sats  — satellite count
        col 4: latitude  — radians (NOT degrees)
        col 5: longitude — radians (NOT degrees)
        col 6: altitude  — meters
        col 7: track     — meters (may be NaN)
        col 8: speed     — m/s (may be NaN)

    Returns only rows where mode >= 2 (valid position fix).

    Returns:
        timestamps — (M,) uint64, microseconds
        mode       — (M,) uint8
        lat_rad    — (M,) float64, radians
        lon_rad    — (M,) float64, radians
        alt_m      — (M,) float64, meters
    """
    data = np.genfromtxt(path, delimiter=",", dtype=np.float64)
    mode = data[:, 1].astype(np.int32)
    valid = mode >= 2
    data = data[valid]
    timestamps = data[:, 0].astype(np.uint64)
    lat_rad = data[:, 3]
    lon_rad = data[:, 4]
    alt_m = data[:, 5]
    return timestamps, mode[valid].astype(np.uint8), lat_rad, lon_rad, alt_m


def read_ground_truth(
    path: Path | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read SLAM ground truth poses.

    File format (groundtruth_YYYY-MM-DD.csv), 7 columns:
        col 1: utime    — microseconds
        col 2: x        — meters, NED local frame (North)
        col 3: y        — meters, NED local frame (East)
        col 4: z        — meters, NED local frame (Down)
        col 5: roll     — radians
        col 6: pitch    — radians
        col 7: heading  — radians (yaw from North, clockwise)

    NaN rows (present at the start of some sessions) are dropped.

    Returns:
        timestamps — (N,) uint64, microseconds
        x          — (N,) float64, meters (North)
        y          — (N,) float64, meters (East)
        z          — (N,) float64, meters (Down)
        roll       — (N,) float64, radians
        pitch      — (N,) float64, radians
        heading    — (N,) float64, radians
    """
    data = np.genfromtxt(path, delimiter=",", dtype=np.float64)
    # Drop rows where any value is NaN
    valid = ~np.any(np.isnan(data), axis=1)
    data = data[valid]
    timestamps = data[:, 0].astype(np.uint64)
    x = data[:, 1]
    y = data[:, 2]
    z = data[:, 3]
    roll = data[:, 4]
    pitch = data[:, 5]
    heading = data[:, 6]
    return timestamps, x, y, z, roll, pitch, heading
