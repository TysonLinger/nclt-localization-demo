"""
evaluate.py — Compute ATE and heading error statistics from evaluation.csv.

Usage:
    python scripts/evaluate.py [--csv docs/figures/evaluation.csv]

The evaluation CSV is written by evaluation_node.py during bag replay.
EKF positions are in the `odom` frame; ground truth positions are in the
`map` frame. The odom frame's orientation is set by the EKF yaw at
navsat_transform initialization, so the two frames differ by an unknown
rigid SE(2) transform (rotation AND translation). This script estimates
that transform with a least-squares fit (Umeyama/Horn, no scale) over the
whole trajectory and reports the recovered rotation explicitly — it
measures the odom frame's orientation offset from true ENU.

Translation-only ATE is also reported for comparison; the gap between the
two numbers is the error manufactured by frame rotation, not by the filter.

Output:
    - ATE (Absolute Trajectory Error): RMSE of XY position error after
      SE(2) alignment (plus translation-only numbers for reference)
    - Heading error: raw and rotation-corrected, mean/std/max (degrees)
    - EKF lateral velocity (vy) sanity check, when the column is present
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Allow running from the repo root without installing nclt_tools
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'nclt_tools'))
from nclt_tools.alignment import se2_umeyama, align_se2_robust, apply_se2  # noqa: E402


def load_csv(path: Path) -> np.ndarray:
    """Load evaluation CSV, return structured array."""
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size == 0:
        print(f"ERROR: {path} is empty or has only a header row.", file=sys.stderr)
        sys.exit(1)
    return data


def compute_ate(ekf_xy_aligned: np.ndarray, gt_xy: np.ndarray) -> dict:
    """
    Compute Absolute Trajectory Error (ATE) metrics.

    ATE is defined as the RMSE of per-sample Euclidean position errors after
    trajectory alignment. This is a standard localization evaluation metric
    (Sturm et al., 2012).
    """
    errors = np.linalg.norm(ekf_xy_aligned - gt_xy, axis=1)
    return {
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mean': float(np.mean(errors)),
        'median': float(np.median(errors)),
        'max': float(np.max(errors)),
        'std': float(np.std(errors)),
        'p95': float(np.percentile(errors, 95)),
        'p99': float(np.percentile(errors, 99)),
        'n': len(errors),
    }


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wrap angles to [-π, π]."""
    return (angles + math.pi) % (2 * math.pi) - math.pi


def compute_heading_error(ekf_yaw: np.ndarray, gt_yaw: np.ndarray) -> dict:
    """Compute heading error statistics in degrees."""
    err_rad = wrap_to_pi(ekf_yaw - gt_yaw)
    err_deg = np.degrees(err_rad)
    abs_err = np.abs(err_deg)
    return {
        'mean_deg': float(np.mean(err_deg)),
        'std_deg': float(np.std(err_deg)),
        'rmse_deg': float(np.sqrt(np.mean(err_deg ** 2))),
        'max_abs_deg': float(np.max(abs_err)),
        'p95_abs_deg': float(np.percentile(abs_err, 95)),
        'p99_abs_deg': float(np.percentile(abs_err, 99)),
    }


def print_results(ate: dict, ate_inliers: dict, ate_trans_only: dict,
                  theta_deg: float, theta_full_deg: float,
                  n_inliers: int, n_total: int,
                  heading: dict, heading_raw: dict,
                  vy_stats: dict | None,
                  n_rows: int, duration_sec: float) -> None:
    width = 56
    inlier_pct = 100.0 * n_inliers / n_total if n_total else 0.0
    print()
    print('=' * width)
    print('  EKF Localization Evaluation Results')
    print('=' * width)
    print(f'  Samples        : {n_rows:>10,d}')
    print(f'  Duration       : {duration_sec:>10.1f} s  ({duration_sec / 60:.1f} min)')
    print()
    print(f'  Frame alignment (robust SE(2) inlier refit)')
    print(f'    Rotation     : {theta_deg:>10.2f} °  (odom frame vs ENU)')
    print(f'    Inliers      : {n_inliers:>10,d}  ({inlier_pct:.1f}% of samples)')
    print(f'    Full-fit rot : {theta_full_deg:>10.2f} °  (all samples, '
          f'non-robust — drifts if diverged)')
    print()
    print('  Absolute Trajectory Error (ATE) — XY, robust SE(2)-aligned')
    print('  (transform fit on inliers, error measured over ALL samples)')
    print(f'    RMSE         : {ate["rmse"]:>10.3f} m')
    print(f'    Mean         : {ate["mean"]:>10.3f} m')
    print(f'    Median       : {ate["median"]:>10.3f} m')
    print(f'    Std          : {ate["std"]:>10.3f} m')
    print(f'    P95          : {ate["p95"]:>10.3f} m')
    print(f'    P99          : {ate["p99"]:>10.3f} m')
    print(f'    Max          : {ate["max"]:>10.3f} m')
    print()
    print('  ATE over inliers only (excludes diverged segments)')
    print(f'    RMSE         : {ate_inliers["rmse"]:>10.3f} m')
    print(f'    Median       : {ate_inliers["median"]:>10.3f} m')
    print(f'    Max          : {ate_inliers["max"]:>10.3f} m')
    print()
    print('  For reference — translation-only alignment (legacy):')
    print(f'    RMSE         : {ate_trans_only["rmse"]:>10.3f} m')
    print(f'    Median       : {ate_trans_only["median"]:>10.3f} m')
    print(f'    Max          : {ate_trans_only["max"]:>10.3f} m')
    print()
    print('  Heading Error (rotation-corrected / raw)')
    print(f'    RMSE         : {heading["rmse_deg"]:>10.2f} ° / {heading_raw["rmse_deg"]:.2f} °')
    print(f'    Mean         : {heading["mean_deg"]:>10.2f} ° / {heading_raw["mean_deg"]:.2f} °')
    print(f'    Std          : {heading["std_deg"]:>10.2f} °')
    print(f'    P95 |error|  : {heading["p95_abs_deg"]:>10.2f} °')
    print(f'    P99 |error|  : {heading["p99_abs_deg"]:>10.2f} °')
    print(f'    Max |error|  : {heading["max_abs_deg"]:>10.2f} °')
    if vy_stats is not None:
        print()
        print('  EKF lateral velocity vy (nonholonomic platform — expect ~0)')
        print(f'    Mean |vy|    : {vy_stats["mean_abs"]:>10.3f} m/s')
        print(f'    P99  |vy|    : {vy_stats["p99_abs"]:>10.3f} m/s')
        print(f'    Max  |vy|    : {vy_stats["max_abs"]:>10.3f} m/s')
        if vy_stats['max_abs'] > 2.0:
            print('    WARNING: |vy| exceeds platform physics — lateral velocity')
            print('             state is running away (unobserved vy).')
    print('=' * width)
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--csv',
        default='docs/figures/evaluation.csv',
        help='Path to evaluation CSV (default: docs/figures/evaluation.csv)',
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.", file=sys.stderr)
        print("Run the full pipeline first to generate evaluation.csv.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {csv_path} ...")
    data = load_csv(csv_path)

    timestamps = data['timestamp']
    ekf_xy = np.column_stack([data['ekf_x'], data['ekf_y']])
    gt_xy = np.column_stack([data['gt_x'], data['gt_y']])
    ekf_yaw = data['ekf_yaw']
    gt_yaw = data['gt_yaw']

    n_rows = len(timestamps)
    duration = float(timestamps[-1] - timestamps[0])

    print(f"  {n_rows:,d} rows, {duration:.1f} s ({duration / 60:.1f} min)")

    # Robust SE(2) alignment (inlier refit): the transform is fit on inliers
    # so a localized divergence event cannot drag it, then applied to ALL
    # samples so the error metrics still see real divergence.
    ekf_xy_aligned, theta, t, inliers = align_se2_robust(ekf_xy, gt_xy)
    theta_deg = math.degrees(theta)
    n_inliers = int(np.count_nonzero(inliers))
    print(f"  Robust SE(2) alignment: rotation={theta_deg:.2f}°, "
          f"translation=({t[0]:.2f}, {t[1]:.2f}) m, "
          f"inliers={n_inliers:,d}/{n_rows:,d}")

    # Full (non-robust) fit rotation, reported for comparison — diverges from
    # the robust value when the run contains a large excursion.
    theta_full, _, _ = se2_umeyama(ekf_xy, gt_xy)
    theta_full_deg = math.degrees(theta_full)

    # Legacy translation-only alignment, for comparison
    ekf_xy_trans_only = ekf_xy + (gt_xy[0] - ekf_xy[0])

    ate = compute_ate(ekf_xy_aligned, gt_xy)
    ate_inliers = compute_ate(ekf_xy_aligned[inliers], gt_xy[inliers])
    ate_trans_only = compute_ate(ekf_xy_trans_only, gt_xy)

    # Heading: the recovered frame rotation applies to yaw as well
    heading = compute_heading_error(ekf_yaw + theta, gt_yaw)
    heading_raw = compute_heading_error(ekf_yaw, gt_yaw)

    # EKF lateral velocity sanity check (column added in the diagnostic fixes)
    vy_stats = None
    if 'ekf_vy' in (data.dtype.names or ()):
        vy = np.abs(data['ekf_vy'])
        vy = vy[~np.isnan(vy)]
        if len(vy):
            vy_stats = {
                'mean_abs': float(np.mean(vy)),
                'p99_abs': float(np.percentile(vy, 99)),
                'max_abs': float(np.max(vy)),
            }

    print_results(ate, ate_inliers, ate_trans_only, theta_deg, theta_full_deg,
                  n_inliers, n_rows, heading, heading_raw,
                  vy_stats, n_rows, duration)


if __name__ == '__main__':
    main()
