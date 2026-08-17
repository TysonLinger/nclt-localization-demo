"""
generate_figures.py — Generate evaluation figures from evaluation.csv.

Usage:
    python scripts/generate_figures.py [--csv docs/figures/evaluation.csv]
                                       [--outdir docs/figures]
                                       [--gps-csv data/2012-01-08/sensor_data/gps_rtk.csv]

Figures produced:
    Figure 1 — Trajectory overlay: EKF vs ground truth, GPS fix locations
    Figure 2 — Error over time: XY position error (m) and heading error (deg)
    Figure 3 — Sensor timeline: activity bars for each sensor stream

All figures are saved to --outdir as high-resolution PNG files.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for Docker / headless use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import AutoMinorLocator

# Allow running from the repo root without installing nclt_tools
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'nclt_tools'))
from nclt_tools.alignment import align_se2_robust, se2_umeyama  # noqa: E402


# ── Constants ─────────────────────────────────────────────────────────────────

FIGURE_DPI = 150
FIGURE_SIZE_SQUARE = (7, 7)
FIGURE_SIZE_WIDE = (10, 6)
FIGURE_SIZE_TIMELINE = (10, 4)

# Colour palette — consistent across all figures
C_EKF = '#2166ac'      # blue
C_GT  = '#1a9850'      # green
C_GPS = '#d73027'      # red
C_ERR_POS = '#4393c3'  # light blue
C_ERR_HDG = '#f4a582'  # salmon


# ── Data loading ──────────────────────────────────────────────────────────────

def load_evaluation_csv(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size == 0:
        print(f"ERROR: {path} is empty.", file=sys.stderr)
        sys.exit(1)
    return data


def load_gps_csv(path: Path) -> tuple:
    """
    Load GPS RTK CSV and return (timestamps_sec, lat_deg, lon_deg).
    Columns: utime, mode, sats, lat_rad, lon_rad, alt, track, speed
    Only includes rows with mode >= 2 (valid fix).
    """
    raw = np.genfromtxt(path, delimiter=',')
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]
    mask = raw[:, 1] >= 2
    raw = raw[mask]
    t = raw[:, 0] / 1e6          # microseconds → seconds
    lat_deg = np.degrees(raw[:, 3])
    lon_deg = np.degrees(raw[:, 4])
    return t, lat_deg, lon_deg


# ── Alignment ─────────────────────────────────────────────────────────────────

def align_ekf_to_gt(ekf_xy: np.ndarray, gt_xy: np.ndarray) -> tuple:
    """
    Robust SE(2) alignment (rotation + translation, no scale; inlier refit).
    The odom frame's orientation is arbitrary relative to the map frame, so a
    translation-only alignment manufactures position error proportional to
    distance from the origin, and a non-robust fit is dragged by a single
    large divergence event. The transform is fit on inliers and applied to
    all samples. Returns (aligned_ekf_xy, theta_rad, translation, inlier_mask).
    """
    return align_se2_robust(ekf_xy, gt_xy)


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    return (angles + math.pi) % (2 * math.pi) - math.pi


# ── GPS → local ENU ───────────────────────────────────────────────────────────

def gps_to_enu(lat_deg: np.ndarray, lon_deg: np.ndarray,
               lat0_deg: float, lon0_deg: float) -> tuple:
    """
    Convert GPS lat/lon to approximate local ENU (x=East, y=North) in metres.
    Uses a flat-earth approximation valid over the ~2 km NCLT campus area.
    """
    R = 6_378_137.0  # WGS-84 equatorial radius
    dlat = np.radians(lat_deg - lat0_deg)
    dlon = np.radians(lon_deg - lon0_deg)
    lat0_rad = np.radians(lat0_deg)
    x_east  =  dlon * R * math.cos(lat0_rad)
    y_north =  dlat * R
    return x_east, y_north


# ── Figure 1 — Trajectory overlay ─────────────────────────────────────────────

def figure_trajectory(ekf_xy_aligned: np.ndarray, gt_xy: np.ndarray,
                       gps_xy: tuple | None, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE, dpi=FIGURE_DPI)

    ax.plot(gt_xy[:, 0], gt_xy[:, 1],
            color=C_GT, linewidth=1.2, label='Ground truth', zorder=2)
    ax.plot(ekf_xy_aligned[:, 0], ekf_xy_aligned[:, 1],
            color=C_EKF, linewidth=1.0, alpha=0.85, label='EKF estimate', zorder=3)

    if gps_xy is not None:
        ax.scatter(gps_xy[0], gps_xy[1],
                   s=4, color=C_GPS, alpha=0.6, label='GPS fixes', zorder=4,
                   linewidths=0)

    # Start / end markers
    ax.plot(*gt_xy[0], 'o', color=C_GT, markersize=7, zorder=5)
    ax.plot(*gt_xy[-1], 's', color=C_GT, markersize=7, zorder=5)
    ax.plot(*ekf_xy_aligned[0], 'o', color=C_EKF, markersize=7, zorder=5)

    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_title('Figure 1 — EKF Trajectory vs Ground Truth\nNCLT Campus, 2012-01-08')
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    fig.tight_layout()
    fig.savefig(outpath, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Figure 2 — Error over time ────────────────────────────────────────────────

def figure_error_over_time(timestamps: np.ndarray,
                            ekf_xy_aligned: np.ndarray, gt_xy: np.ndarray,
                            ekf_yaw: np.ndarray, gt_yaw: np.ndarray,
                            outpath: Path) -> None:
    t = timestamps - timestamps[0]  # seconds from session start
    t_min = t / 60.0               # minutes

    pos_err = np.linalg.norm(ekf_xy_aligned - gt_xy, axis=1)
    hdg_err_deg = np.degrees(wrap_to_pi(ekf_yaw - gt_yaw))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGURE_SIZE_WIDE, dpi=FIGURE_DPI,
                                    sharex=True)

    ax1.plot(t_min, pos_err, color=C_ERR_POS, linewidth=0.7)
    ax1.axhline(np.sqrt(np.mean(pos_err ** 2)), color=C_EKF,
                linestyle='--', linewidth=1.0, label=f'RMSE = {np.sqrt(np.mean(pos_err**2)):.2f} m')
    ax1.set_ylabel('Position error (m)')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)
    ax1.set_title('Figure 2 — EKF Error Over Time\nNCLT Campus, 2012-01-08')

    ax2.plot(t_min, hdg_err_deg, color=C_ERR_HDG, linewidth=0.7)
    hdg_rmse = np.sqrt(np.mean(hdg_err_deg ** 2))
    ax2.axhline(0, color='black', linewidth=0.5, alpha=0.4)
    ax2.axhline( hdg_rmse, color='#d6604d', linestyle='--', linewidth=1.0,
                 label=f'±RMSE = {hdg_rmse:.1f}°')
    ax2.axhline(-hdg_rmse, color='#d6604d', linestyle='--', linewidth=1.0)
    ax2.set_ylabel('Heading error (°)')
    ax2.set_xlabel('Time (minutes)')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, linestyle='--', linewidth=0.4, alpha=0.6)

    for ax in (ax1, ax2):
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    fig.tight_layout()
    fig.savefig(outpath, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Figure 3 — Sensor timeline ────────────────────────────────────────────────

def figure_sensor_timeline(eval_data: np.ndarray,
                            gps_timestamps: np.ndarray | None,
                            outpath: Path) -> None:
    """
    Show horizontal activity bars for each sensor stream.
    Timestamps from eval_data are used to infer IMU/wheels/GT coverage.
    GPS timestamps come from gps_rtk.csv if available.
    """
    t_start = float(eval_data['timestamp'][0])
    t_end   = float(eval_data['timestamp'][-1])
    duration_min = (t_end - t_start) / 60.0

    # Sensor streams: (label, t_start_min, t_end_min, color, alpha)
    sensors = []

    # EKF output mirrors the eval window
    sensors.append(('EKF output\n(/odometry/filtered)', 0.0, duration_min, C_EKF, 0.7))

    # Ground truth — same window
    sensors.append(('Ground truth\n(/ground_truth)', 0.0, duration_min, C_GT, 0.7))

    # IMU and wheels assumed to span the full session
    sensors.append(('IMU\n(/imu/data)', 0.0, duration_min, '#762a83', 0.65))
    sensors.append(('Wheel odometry\n(/odom/wheels)', 0.0, duration_min, '#af8dc3', 0.65))

    fig, ax = plt.subplots(figsize=FIGURE_SIZE_TIMELINE, dpi=FIGURE_DPI)

    bar_height = 0.5
    yticks = []
    ylabels = []

    for i, (label, t0, t1, color, alpha) in enumerate(sensors):
        y = i * 1.2
        ax.barh(y, t1 - t0, left=t0, height=bar_height,
                color=color, alpha=alpha, edgecolor='none')
        yticks.append(y)
        ylabels.append(label)

    # GPS fixes as individual tick marks if available
    if gps_timestamps is not None:
        gps_t_min = (gps_timestamps - t_start) / 60.0
        gps_t_min = gps_t_min[(gps_t_min >= 0) & (gps_t_min <= duration_min)]
        gps_y = len(sensors) * 1.2
        ax.scatter(gps_t_min, np.full_like(gps_t_min, gps_y),
                   s=6, color=C_GPS, alpha=0.7, linewidths=0, zorder=3)
        # Add a thin background bar for context
        ax.barh(gps_y, duration_min, left=0, height=bar_height,
                color=C_GPS, alpha=0.12, edgecolor='none')
        yticks.append(gps_y)
        ylabels.append('GPS RTK\n(/gps/fix)')

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel('Time (minutes)')
    ax.set_xlim(0, duration_min)
    ax.set_title('Figure 3 — Sensor Activity Timeline\nNCLT Campus, 2012-01-08')
    ax.grid(True, axis='x', linestyle='--', linewidth=0.4, alpha=0.6)
    ax.xaxis.set_minor_locator(AutoMinorLocator())

    fig.tight_layout()
    fig.savefig(outpath, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--csv', default='docs/figures/evaluation.csv',
                        help='Path to evaluation.csv (default: docs/figures/evaluation.csv)')
    parser.add_argument('--outdir', default='docs/figures',
                        help='Output directory for figures (default: docs/figures)')
    parser.add_argument('--gps-csv', default=None,
                        help='Optional path to gps_rtk.csv for GPS fix overlay')
    args = parser.parse_args()

    csv_path = Path(args.csv)
    outdir   = Path(args.outdir)

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.", file=sys.stderr)
        print("Run the full pipeline first to generate evaluation.csv.", file=sys.stderr)
        sys.exit(1)

    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {csv_path} ...")
    data = load_evaluation_csv(csv_path)

    timestamps = data['timestamp'].astype(float)
    ekf_xy     = np.column_stack([data['ekf_x'], data['ekf_y']]).astype(float)
    gt_xy      = np.column_stack([data['gt_x'],  data['gt_y']]).astype(float)
    ekf_yaw    = data['ekf_yaw'].astype(float)
    gt_yaw     = data['gt_yaw'].astype(float)

    n = len(timestamps)
    duration_sec = float(timestamps[-1] - timestamps[0])
    print(f"  {n:,d} rows, {duration_sec:.1f} s ({duration_sec/60:.1f} min)")

    ekf_xy_aligned, theta, offset, inliers = align_ekf_to_gt(ekf_xy, gt_xy)
    n_inliers = int(np.count_nonzero(inliers))
    theta_full, _, _ = se2_umeyama(ekf_xy, gt_xy)
    print(f"  Robust SE(2) alignment: rotation={math.degrees(theta):.2f}°, "
          f"translation=({offset[0]:.2f}, {offset[1]:.2f}) m, "
          f"inliers={n_inliers:,d}/{n:,d}")
    print(f"  (non-robust full-fit rotation for comparison: "
          f"{math.degrees(theta_full):.2f}°)")
    # The recovered frame rotation applies to yaw too
    ekf_yaw = ekf_yaw + theta

    # Load GPS fixes if available
    gps_xy_local = None
    gps_timestamps = None
    if args.gps_csv:
        gps_csv_path = Path(args.gps_csv)
        if gps_csv_path.exists():
            print(f"Loading GPS fixes from {gps_csv_path} ...")
            gps_t, gps_lat, gps_lon = load_gps_csv(gps_csv_path)
            gps_timestamps = gps_t

            # Use ground truth initial position to define local ENU origin
            # The GPS lat/lon origin for NCLT is the RTK base position.
            # We approximate here by computing relative to session mean,
            # then align to the ground truth frame using the same t=0 offset.
            lat0 = float(np.mean(gps_lat))
            lon0 = float(np.mean(gps_lon))
            gps_east, gps_north = gps_to_enu(gps_lat, gps_lon, lat0, lon0)

            # Align GPS cloud to ground truth using the same offset applied to EKF.
            # Find the EKF position at the time nearest to each GPS fix and use
            # the already-aligned EKF position as the reference.
            # Simple approach: shift GPS so that median GPS position ≈ median GT position
            gps_east_shift  = gps_east  + (np.median(gt_xy[:, 0]) - np.median(gps_east))
            gps_north_shift = gps_north + (np.median(gt_xy[:, 1]) - np.median(gps_north))
            gps_xy_local = (gps_east_shift, gps_north_shift)
        else:
            print(f"  GPS CSV not found at {gps_csv_path}, skipping GPS overlay.")

    print("Generating figures ...")

    figure_trajectory(
        ekf_xy_aligned, gt_xy, gps_xy_local,
        outdir / 'fig1_trajectory.png',
    )

    figure_error_over_time(
        timestamps, ekf_xy_aligned, gt_xy, ekf_yaw, gt_yaw,
        outdir / 'fig2_error_over_time.png',
    )

    figure_sensor_timeline(
        data, gps_timestamps,
        outdir / 'fig3_sensor_timeline.png',
    )

    print("Done.")


if __name__ == '__main__':
    main()
