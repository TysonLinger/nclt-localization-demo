"""
NCLT session → ROS2 bag converter.

Reads NCLT CSV and binary files from a session directory, applies coordinate
frame conversions (NED/FRD → ENU/FLU), and writes a ROS2 bag using the
rosbags pure-Python library.

Usage:
    python -m nclt_tools.bag_converter \\
        --session data/2012-01-08 \\
        --output  bags/2012-01-08

Or via the installed script:
    nclt-convert --session data/2012-01-08 --output bags/2012-01-08
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np

from .gps_filtering import (
    gap_inflated_covariance,
    mode_covariance,
    velocity_gate_mask,
)
from .readers import (
    read_ground_truth,
    read_gps_rtk,
    read_imu,
    read_imu_euler,
    read_wheels,
)
from .transforms import (
    decimate_by_time,
    euler_to_quaternion,
    frd_to_flu_accel,
    frd_to_flu_gyro,
    gps_rad_to_deg,
    ned_to_enu_euler,
    ned_to_enu_position,
    utime_to_ns,
    utime_to_ros_stamp,
)

# ---------------------------------------------------------------------------
# IMU covariance estimates (diagonal 3×3 → 9-element row-major)
# ---------------------------------------------------------------------------
# Microstrain 3DM-GX3-45 typical noise specs.
#
# Orientation covariance: roll and pitch come from accelerometers (very stable,
# ~2.9° std is close to spec). Heading (yaw, index [2,2]) comes from the
# magnetometer, which is declination-biased (~-7° in this dataset's region/era)
# and disturbance-prone near buildings and vehicles — the EKF config fuses only
# the gyro yaw rate, not this absolute orientation. The orientation is still
# stamped into the message (with a 10° yaw std reflecting its true quality)
# for visualization and for any consumer that opts in.
_ORIENT_COV = np.diag([0.0025, 0.0025, 0.030]).flatten()   # roll/pitch ~2.9°, yaw ~10°
_GYRO_COV   = np.diag([1e-5,   1e-5,   1e-5]).flatten()    # ~0.003 deg/s std
_ACCEL_COV  = np.diag([0.0025, 0.0025, 0.0025]).flatten()  # ~0.05 m/s² std

# ---------------------------------------------------------------------------
# Absolute heading anchor — /imu/yaw (see _imu_yaw_messages)
# ---------------------------------------------------------------------------
# Gyro-only yaw (the original fix set) has no absolute reference, so EKF
# heading is both offset by the unknown initial heading (as much as ~91° when
# left uninitialized) and free to drift at the gyro bias rate (measured
# ~-145°/hr).
# GPS-position-via-cross-covariance did NOT make yaw observable in practice
# (heading RMSE 89°). This stream re-introduces a *weak* absolute yaw anchor:
#   - declination-corrected: the magnetometer heading reads -7.43° vs ground
#     truth (scripts/audit_sensors.py), so +7.43° (0.1297 rad) restores true
#     heading;
#   - decimated to ~1 Hz so the ~48 Hz correlated magnetometer noise is not
#     fused as 48 independent samples (which would pin heading to the raw
#     magnetometer — the very failure the gyro-only design avoided);
#   - honest variance 0.04 rad² (≈11.5° std, the audit's magnetometer spread).
# The gyro (imu0 yaw rate) still carries heading between anchors; this stream
# only stops it drifting and fixes the initial-heading offset.
_MAG_DECLINATION_RAD  = 0.1297        # +7.43°, measured mag-yaw bias correction
_YAW_ANCHOR_PERIOD_US = 1_000_000     # decimate ~48 Hz euler stream to ~1 Hz
_YAW_ANCHOR_VAR       = 0.04          # yaw variance (rad²) ≈ (11.5°)²
# orientation_covariance: roll/pitch huge (not fused), yaw = honest variance.
_YAW_ANCHOR_COV = np.diag([1e6, 1e6, _YAW_ANCHOR_VAR]).flatten()
# angular-velocity / linear-accel marked "no data" per REP-145 (first elem -1).
_NO_DATA_COV = np.zeros(9)
_NO_DATA_COV[0] = -1.0

# Wheel odometry velocity variance (m/s)²  — 36-element 6×6 covariance.
# vy is published as an explicit zero (nonholonomic constraint: a
# differential-drive platform cannot move sideways). Fusing that zero keeps
# the EKF's lateral velocity state observed during GPS outages; without it
# vy is a free state that can carry the filter away unbounded.
_WHEEL_COV = np.zeros(36)
_WHEEL_COV[0] = 0.01   # vx variance
_WHEEL_COV[7] = 0.01   # vy variance (pseudo-measurement of 0 m/s)

# GPS position covariance (m²) — per-fix, mode-scaled (see gps_filtering.py):
#   mode 3 (full 3D RTK fix)        → 1.0 m² horizontal (~1 m std)
#   mode 2 (lat/lon valid, degraded) → 25 m² horizontal  (~5 m std)
# The mode-3 value is calibrated from the data, not from the receiver spec:
# the sensor audit (scripts/audit_sensors.py, 2012-01-08) shows fix-to-fix
# jumps regularly implying 5–13 m/s at ~2.4 Hz, i.e. meters-level jitter in
# degraded stretches. Spec-sheet 0.2 m std made the EKF whipsaw on jitter.
# Post-gap fixes are additionally inflated (RTK receivers re-converge through
# a float solution after an outage, so the first fixes after a gap can be
# biased while still reporting a valid mode), decaying back over a few fixes.
# Physically impossible fixes (implied speed > _GPS_MAX_SPEED_MPS vs the last
# accepted fix) are dropped entirely before covariance assignment. The gate
# is set well above the routine jitter band (which covariance absorbs) and
# catches only gross re-acquisition outliers (observed up to ~95 m/s); at
# 5 m/s it would have dropped 31% of all fixes — re-creating the GPS
# starvation it was meant to prevent.
_GPS_POS_COV_TYPE = 2     # COVARIANCE_TYPE_DIAGONAL_KNOWN
_GPS_COV_MODE3_H = 1.0    # horizontal variance, mode-3 fixes
_GPS_COV_MODE2_H = 25.0   # horizontal variance, mode-2 fixes
_GPS_POS_COV_V = 0.25     # vertical variance (~0.5 m std)
_GPS_MAX_SPEED_MPS = 15.0 # velocity gate: gross outliers only (see above)
_GPS_GAP_THRESHOLD_S = 5.0   # gaps longer than this trigger inflation
_GPS_GAP_INFLATED_H  = 100.0 # post-gap horizontal variance (m²) — ~10 m std
_GPS_GAP_DECAY       = 0.5   # multiply inflation by this each fix


# ---------------------------------------------------------------------------
# Helper: merge ms25 and ms25_euler by nearest timestamp
# ---------------------------------------------------------------------------

def _merge_imu(
    ts_raw: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    ts_euler: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    heading: np.ndarray,
    tol_us: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For each row in ms25 (raw), find the nearest row in ms25_euler.
    Both arrays are already sorted by timestamp.
    All raw rows are kept; orientation fields are filled with the nearest
    available euler value regardless of distance (both streams are ~48 Hz,
    so the nearest match is at most ~10 ms away in practice).

    Returns:
        timestamps (from ms25), accel, gyro, roll_matched, pitch_matched, heading_matched
    """
    # Use searchsorted to find the nearest euler timestamp for each raw timestamp
    idx = np.searchsorted(ts_euler, ts_raw)
    idx = np.clip(idx, 0, len(ts_euler) - 1)

    # Also check the previous index and pick whichever is closer
    idx_prev = np.maximum(idx - 1, 0)
    dist_next = np.abs(ts_euler[idx].astype(np.int64) - ts_raw.astype(np.int64))
    dist_prev = np.abs(ts_euler[idx_prev].astype(np.int64) - ts_raw.astype(np.int64))
    better = dist_prev < dist_next
    idx = np.where(better, idx_prev, idx)

    return (
        ts_raw,
        accel,
        gyro,
        roll[idx],
        pitch[idx],
        heading[idx],
    )


# ---------------------------------------------------------------------------
# Message builders — return (timestamp_ns, topic, serialized_bytes)
# ---------------------------------------------------------------------------

def _imu_messages(
    session_dir: Path,
    typestore,
) -> Iterator[Tuple[int, str, bytes]]:
    """Yield serialized sensor_msgs/Imu messages."""
    ImuMsg   = typestore.types["sensor_msgs/msg/Imu"]
    Header   = typestore.types["std_msgs/msg/Header"]
    Time     = typestore.types["builtin_interfaces/msg/Time"]
    Vector3  = typestore.types["geometry_msgs/msg/Vector3"]
    Quat     = typestore.types["geometry_msgs/msg/Quaternion"]

    ts_raw, accel_frd, gyro_frd = read_imu(session_dir / "sensor_data" / "ms25.csv")
    ts_euler, roll_ned, pitch_ned, heading_ned = read_imu_euler(
        session_dir / "sensor_data" / "ms25_euler.csv"
    )

    ts, accel_frd, gyro_frd, roll_ned, pitch_ned, heading_ned = _merge_imu(
        ts_raw, accel_frd, gyro_frd, ts_euler, roll_ned, pitch_ned, heading_ned
    )

    # Convert to ENU/FLU
    ax, ay, az = frd_to_flu_accel(accel_frd[:, 0], accel_frd[:, 1], accel_frd[:, 2])
    gx, gy, gz = frd_to_flu_gyro(gyro_frd[:, 0], gyro_frd[:, 1], gyro_frd[:, 2])
    roll_enu, pitch_enu, yaw_enu = ned_to_enu_euler(roll_ned, pitch_ned, heading_ned)
    qx, qy, qz, qw = euler_to_quaternion(roll_enu, pitch_enu, yaw_enu)

    topic = "/imu/data"
    msgtype = "sensor_msgs/msg/Imu"

    for i in range(len(ts)):
        sec, nanosec = utime_to_ros_stamp(ts[i])
        msg = ImuMsg(
            header=Header(
                stamp=Time(sec=sec, nanosec=nanosec),
                frame_id="imu_link",
            ),
            orientation=Quat(x=qx[i], y=qy[i], z=qz[i], w=qw[i]),
            orientation_covariance=_ORIENT_COV.copy(),
            angular_velocity=Vector3(x=gx[i], y=gy[i], z=gz[i]),
            angular_velocity_covariance=_GYRO_COV.copy(),
            linear_acceleration=Vector3(x=ax[i], y=ay[i], z=az[i]),
            linear_acceleration_covariance=_ACCEL_COV.copy(),
        )
        yield utime_to_ns(ts[i]), topic, typestore.serialize_cdr(msg, msgtype)


def _imu_yaw_messages(
    session_dir: Path,
    typestore,
) -> Iterator[Tuple[int, str, bytes]]:
    """Yield decimated (~1 Hz) absolute-heading anchors as sensor_msgs/Imu.

    Orientation-only: declination-corrected magnetometer yaw with an honest
    0.04 rad² variance; angular velocity and linear acceleration are flagged
    "no data". The EKF fuses yaw (and only yaw) from this topic — see the
    _YAW_ANCHOR_* notes above and imu1 in config/ekf.yaml.
    """
    ImuMsg  = typestore.types["sensor_msgs/msg/Imu"]
    Header  = typestore.types["std_msgs/msg/Header"]
    Time    = typestore.types["builtin_interfaces/msg/Time"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Quat    = typestore.types["geometry_msgs/msg/Quaternion"]

    ts_euler, roll_ned, pitch_ned, heading_ned = read_imu_euler(
        session_dir / "sensor_data" / "ms25_euler.csv"
    )

    # Declination-corrected ENU yaw. Roll/pitch are zeroed: only yaw is fused
    # and two_d_mode constrains the rest, so a yaw-only quaternion is cleanest.
    _, _, yaw_enu = ned_to_enu_euler(roll_ned, pitch_ned, heading_ned)
    yaw_corr = yaw_enu + _MAG_DECLINATION_RAD
    zeros = np.zeros_like(yaw_corr)
    qx, qy, qz, qw = euler_to_quaternion(zeros, zeros, yaw_corr)

    keep = decimate_by_time(ts_euler, _YAW_ANCHOR_PERIOD_US)

    topic = "/imu/yaw"
    msgtype = "sensor_msgs/msg/Imu"

    for i in keep:
        sec, nanosec = utime_to_ros_stamp(ts_euler[i])
        msg = ImuMsg(
            header=Header(
                stamp=Time(sec=sec, nanosec=nanosec),
                frame_id="imu_link",
            ),
            orientation=Quat(x=qx[i], y=qy[i], z=qz[i], w=qw[i]),
            orientation_covariance=_YAW_ANCHOR_COV.copy(),
            angular_velocity=Vector3(x=0.0, y=0.0, z=0.0),
            angular_velocity_covariance=_NO_DATA_COV.copy(),
            linear_acceleration=Vector3(x=0.0, y=0.0, z=0.0),
            linear_acceleration_covariance=_NO_DATA_COV.copy(),
        )
        yield utime_to_ns(ts_euler[i]), topic, typestore.serialize_cdr(msg, msgtype)


def _wheel_messages(
    session_dir: Path,
    typestore,
) -> Iterator[Tuple[int, str, bytes]]:
    """Yield serialized geometry_msgs/TwistWithCovarianceStamped messages."""
    TwistCovStamped = typestore.types["geometry_msgs/msg/TwistWithCovarianceStamped"]
    TwistCov        = typestore.types["geometry_msgs/msg/TwistWithCovariance"]
    Twist           = typestore.types["geometry_msgs/msg/Twist"]
    Vector3         = typestore.types["geometry_msgs/msg/Vector3"]
    Header          = typestore.types["std_msgs/msg/Header"]
    Time            = typestore.types["builtin_interfaces/msg/Time"]

    ts, v_left, v_right = read_wheels(session_dir / "sensor_data" / "wheels.csv")
    v_center = (v_left + v_right) * 0.5

    topic = "/odom/wheels"
    msgtype = "geometry_msgs/msg/TwistWithCovarianceStamped"

    for i in range(len(ts)):
        sec, nanosec = utime_to_ros_stamp(ts[i])
        msg = TwistCovStamped(
            header=Header(
                stamp=Time(sec=sec, nanosec=nanosec),
                frame_id="base_link",
            ),
            twist=TwistCov(
                twist=Twist(
                    # y=0.0 is a real pseudo-measurement (nonholonomic
                    # constraint), fused by the EKF with _WHEEL_COV[7].
                    linear=Vector3(x=float(v_center[i]), y=0.0, z=0.0),
                    angular=Vector3(x=0.0, y=0.0, z=0.0),
                ),
                covariance=_WHEEL_COV.copy(),
            ),
        )
        yield utime_to_ns(ts[i]), topic, typestore.serialize_cdr(msg, msgtype)


def _gps_messages(
    session_dir: Path,
    typestore,
) -> Iterator[Tuple[int, str, bytes]]:
    """Yield serialized sensor_msgs/NavSatFix messages."""
    NavSatFix    = typestore.types["sensor_msgs/msg/NavSatFix"]
    NavSatStatus = typestore.types["sensor_msgs/msg/NavSatStatus"]
    Header       = typestore.types["std_msgs/msg/Header"]
    Time         = typestore.types["builtin_interfaces/msg/Time"]

    ts, mode, lat_rad, lon_rad, alt_m = read_gps_rtk(
        session_dir / "sensor_data" / "gps_rtk.csv"
    )

    # read_gps_rtk already drops mode < 2 (no position at all). Mode-2 fixes
    # (lat/lon valid, degraded accuracy) are KEPT: their reduced accuracy is
    # expressed through covariance, not by dropping data. Discarding them
    # converts "noisier GPS" into "no GPS", which starves the EKF — the long
    # mode-2 stretch at the end of a session would otherwise leave the filter
    # dead-reckoning for tens of minutes.

    # Velocity gate: drop fixes physically inconsistent with their neighbors
    # (e.g. RTK re-convergence outliers after an outage).
    keep = velocity_gate_mask(ts, lat_rad, lon_rad, max_speed_mps=_GPS_MAX_SPEED_MPS)
    n_gated = int(np.sum(~keep))
    if n_gated > 0:
        print(f"    GPS velocity gate: dropped {n_gated} fixes "
              f"(implied speed > {_GPS_MAX_SPEED_MPS} m/s)")
    ts      = ts[keep]
    mode    = mode[keep]
    lat_rad = lat_rad[keep]
    lon_rad = lon_rad[keep]
    alt_m   = alt_m[keep]

    lat_deg, lon_deg = gps_rad_to_deg(lat_rad, lon_rad)

    # Mode-2 fixes carry no valid altitude (may be NaN). navsat_transform
    # ignores altitude (zero_altitude: true), but NaN must not reach the
    # message — substitute 0.0.
    alt_m = np.where(np.isnan(alt_m), 0.0, alt_m)

    # Per-fix horizontal covariance: mode-scaled base, inflated after gaps.
    base_cov = mode_covariance(mode, _GPS_COV_MODE3_H, _GPS_COV_MODE2_H)
    cov_h = gap_inflated_covariance(
        ts, base_cov,
        gap_threshold_s=_GPS_GAP_THRESHOLD_S,
        inflated_h=_GPS_GAP_INFLATED_H,
        decay=_GPS_GAP_DECAY,
    )

    n_mode2 = int(np.sum(mode == 2))
    n_inflated = int(np.sum(cov_h > base_cov))
    print(f"    GPS fixes: {len(ts)} kept ({n_mode2} mode-2 with inflated "
          f"covariance), {n_inflated} post-gap inflated")

    topic = "/gps/fix"
    msgtype = "sensor_msgs/msg/NavSatFix"

    # STATUS_GBAS_FIX = 2 (RTK augmented), STATUS_FIX = 0 (unaugmented);
    # SERVICE_GPS = 1
    status_rtk      = NavSatStatus(status=np.int8(2), service=np.uint16(1))
    status_degraded = NavSatStatus(status=np.int8(0), service=np.uint16(1))

    for i in range(len(ts)):
        sec, nanosec = utime_to_ros_stamp(ts[i])
        pos_cov = np.array([cov_h[i], cov_h[i], _GPS_POS_COV_V,
                             0.0,      0.0,      0.0,
                             0.0,      0.0,      0.0])
        msg = NavSatFix(
            header=Header(
                stamp=Time(sec=sec, nanosec=nanosec),
                frame_id="gps_link",
            ),
            status=status_rtk if mode[i] >= 3 else status_degraded,
            latitude=float(lat_deg[i]),
            longitude=float(lon_deg[i]),
            altitude=float(alt_m[i]),
            position_covariance=pos_cov,
            position_covariance_type=np.uint8(_GPS_POS_COV_TYPE),
        )
        yield utime_to_ns(ts[i]), topic, typestore.serialize_cdr(msg, msgtype)


def _ground_truth_messages(
    session_dir: Path,
    typestore,
) -> Iterator[Tuple[int, str, bytes]]:
    """Yield serialized nav_msgs/Odometry messages for ground truth."""
    OdometryMsg = typestore.types["nav_msgs/msg/Odometry"]
    Header      = typestore.types["std_msgs/msg/Header"]
    Time        = typestore.types["builtin_interfaces/msg/Time"]
    PoseCov     = typestore.types["geometry_msgs/msg/PoseWithCovariance"]
    Pose        = typestore.types["geometry_msgs/msg/Pose"]
    Point       = typestore.types["geometry_msgs/msg/Point"]
    Quat        = typestore.types["geometry_msgs/msg/Quaternion"]
    TwistCov    = typestore.types["geometry_msgs/msg/TwistWithCovariance"]
    Twist       = typestore.types["geometry_msgs/msg/Twist"]
    Vector3     = typestore.types["geometry_msgs/msg/Vector3"]

    # Ground truth CSV is at session root (naming: groundtruth_YYYY-MM-DD.csv)
    gt_files = sorted(session_dir.glob("groundtruth_*.csv"))
    if not gt_files:
        raise FileNotFoundError(
            f"No groundtruth_*.csv file found in {session_dir}"
        )
    gt_path = gt_files[0]

    ts, x_ned, y_ned, z_ned, roll_ned, pitch_ned, heading_ned = read_ground_truth(gt_path)

    x_enu, y_enu, z_enu = ned_to_enu_position(x_ned, y_ned, z_ned)
    roll_enu, pitch_enu, yaw_enu = ned_to_enu_euler(roll_ned, pitch_ned, heading_ned)
    qx, qy, qz, qw = euler_to_quaternion(roll_enu, pitch_enu, yaw_enu)

    zero_pose_cov = np.zeros(36)
    zero_twist_cov = np.zeros(36)

    topic = "/ground_truth"
    msgtype = "nav_msgs/msg/Odometry"

    for i in range(len(ts)):
        sec, nanosec = utime_to_ros_stamp(ts[i])
        msg = OdometryMsg(
            header=Header(
                stamp=Time(sec=sec, nanosec=nanosec),
                frame_id="map",
            ),
            child_frame_id="base_link_gt",
            pose=PoseCov(
                pose=Pose(
                    position=Point(x=float(x_enu[i]), y=float(y_enu[i]), z=float(z_enu[i])),
                    orientation=Quat(x=qx[i], y=qy[i], z=qz[i], w=qw[i]),
                ),
                covariance=zero_pose_cov.copy(),
            ),
            twist=TwistCov(
                twist=Twist(
                    linear=Vector3(x=0.0, y=0.0, z=0.0),
                    angular=Vector3(x=0.0, y=0.0, z=0.0),
                ),
                covariance=zero_twist_cov.copy(),
            ),
        )
        yield utime_to_ns(ts[i]), topic, typestore.serialize_cdr(msg, msgtype)


# ---------------------------------------------------------------------------
# Main conversion logic
# ---------------------------------------------------------------------------

def convert(session_dir: Path, output_dir: Path, verbose: bool = True) -> None:
    """
    Convert an NCLT session directory to a ROS2 bag.

    Args:
        session_dir: path to the NCLT session root (e.g. data/2012-01-08)
        output_dir:  path where the ROS2 bag will be written (e.g. bags/2012-01-08)
        verbose:     print progress to stdout
    """
    try:
        from rosbags.rosbag2 import Writer
        from rosbags.typesys import Stores, get_typestore
    except ImportError:
        sys.exit(
            "rosbags is not installed.  Inside Docker, run:\n"
            "  pip install rosbags\n"
            "Or install the nclt_tools package with its dependencies."
        )

    # rosbags >= 0.10 requires an explicit version= on Writer.
    # version=8 → SQLite3 rosbag2 format (readable by ros2 bag in Humble).
    # Fall back to no argument for older rosbags (< 0.10).
    import inspect as _inspect
    _writer_kwargs: dict = (
        {"version": 8}
        if "version" in _inspect.signature(Writer.__init__).parameters
        else {}
    )

    session_dir = Path(session_dir)
    output_dir = Path(output_dir)

    if verbose:
        print(f"Session dir : {session_dir}")
        print(f"Output bag  : {output_dir}")

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    # Define all topics and their message types
    topics = [
        ("/imu/data",    "sensor_msgs/msg/Imu"),
        ("/imu/yaw",     "sensor_msgs/msg/Imu"),
        ("/odom/wheels", "geometry_msgs/msg/TwistWithCovarianceStamped"),
        ("/gps/fix",     "sensor_msgs/msg/NavSatFix"),
        ("/ground_truth","nav_msgs/msg/Odometry"),
    ]

    # Generator factories in the same order as topics
    generator_fns = [
        lambda: _imu_messages(session_dir, typestore),
        lambda: _imu_yaw_messages(session_dir, typestore),
        lambda: _wheel_messages(session_dir, typestore),
        lambda: _gps_messages(session_dir, typestore),
        lambda: _ground_truth_messages(session_dir, typestore),
    ]

    if verbose:
        print("Loading sensor data …")

    # Collect all messages into memory, sort by timestamp, then write.
    # For 93-minute sessions this is ~600 K messages — manageable in RAM.
    all_messages: List[Tuple[int, int, bytes]] = []  # (ts_ns, topic_idx, data)

    counts = [0] * len(topics)
    for topic_idx, gen_fn in enumerate(generator_fns):
        topic_name, _ = topics[topic_idx]
        if verbose:
            print(f"  Reading {topic_name} …", end=" ", flush=True)
        for ts_ns, _, data in gen_fn():
            all_messages.append((ts_ns, topic_idx, data))
            counts[topic_idx] += 1
        if verbose:
            print(f"{counts[topic_idx]:,} messages")

    if verbose:
        print(f"Sorting {len(all_messages):,} messages by timestamp …")
    all_messages.sort(key=lambda m: m[0])

    # Compute duration
    if all_messages:
        t_start = all_messages[0][0]
        t_end   = all_messages[-1][0]
        duration_s = (t_end - t_start) / 1e9
    else:
        duration_s = 0.0

    if verbose:
        print(f"Writing bag to {output_dir} …")

    with Writer(output_dir, **_writer_kwargs) as writer:
        connections = []
        for topic_name, msgtype in topics:
            conn = writer.add_connection(topic_name, msgtype, typestore=typestore)
            connections.append(conn)

        for ts_ns, topic_idx, data in all_messages:
            writer.write(connections[topic_idx], ts_ns, data)

    if verbose:
        print()
        print("Bag summary")
        print("-----------")
        total = sum(counts)
        for i, (topic_name, _) in enumerate(topics):
            rate = counts[i] / duration_s if duration_s > 0 else 0
            print(f"  {topic_name:<30} {counts[i]:>8,} msgs  (~{rate:.0f} Hz)")
        print(f"  {'TOTAL':<30} {total:>8,} msgs")
        print(f"  Duration: {duration_s / 60:.1f} minutes")
        print(f"\nDone. Bag written to: {output_dir}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert an NCLT session to a ROS2 bag."
    )
    parser.add_argument(
        "--session",
        required=True,
        metavar="DIR",
        help="Path to the NCLT session directory (e.g. data/2012-01-08)",
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="Output ROS2 bag directory (e.g. bags/2012-01-08)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )
    args = parser.parse_args(argv)
    convert(
        session_dir=Path(args.session),
        output_dir=Path(args.output),
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
