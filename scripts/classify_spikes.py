"""
classify_spikes.py — Attribute EKF position-error spikes to their cause.

Data-only (evaluation.csv). For each distinct error spike it asks the decisive
question: did the GPS the EKF received *also* point at the bad location?

  - GPS-DRIVEN  : the logged /odometry/gps position is itself near the EKF's
                  diverged position (and far from ground truth) → a bad fix was
                  accepted. Remedy: an EKF Mahalanobis backstop / tighter
                  converter screening.
  - DEAD-RECKON : GPS is fine (near ground truth) but the EKF left it → the
                  filter diverged on its own (yaw/vy). Remedy: filter model.

Both EKF and GPS positions are in the odom frame, so the SAME robust SE(2)
transform maps both into the ground-truth frame for a fair comparison.

Usage:
    python scripts/classify_spikes.py [--csv docs/figures/evaluation.csv]
                                      [--top-n 5] [--sep-sec 60]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'nclt_tools'))
from nclt_tools.alignment import se2_umeyama_robust, apply_se2  # noqa: E402


def distinct_spikes(pos_err, t, n, sep_sec):
    order = np.argsort(pos_err)[::-1]
    chosen = []
    for i in order:
        ti = float(t[i])
        if all(abs(ti - t[j]) > sep_sec for j in chosen):
            chosen.append(int(i))
            if len(chosen) >= n:
                break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='docs/figures/evaluation.csv')
    ap.add_argument('--top-n', type=int, default=5)
    ap.add_argument('--sep-sec', type=float, default=60.0)
    args = ap.parse_args()

    data = np.genfromtxt(Path(args.csv), delimiter=',', names=True)
    t = data['timestamp'].astype(float)
    t0 = t[0]
    ekf_xy = np.column_stack([data['ekf_x'], data['ekf_y']]).astype(float)
    gt_xy = np.column_stack([data['gt_x'], data['gt_y']]).astype(float)

    has_gps = 'gps_x' in data.dtype.names
    gps_xy = (np.column_stack([data['gps_x'], data['gps_y']]).astype(float)
              if has_gps else None)
    vy = data['ekf_vy'].astype(float) if 'ekf_vy' in data.dtype.names else None
    cov_x = data['cov_x'].astype(float) if 'cov_x' in data.dtype.names else None
    dt_gps = data['dt_gps_sec'].astype(float) if 'dt_gps_sec' in data.dtype.names else None

    theta, R, tr, inliers = se2_umeyama_robust(ekf_xy, gt_xy)
    ekf_al = apply_se2(ekf_xy, R, tr)
    ekf_err = np.linalg.norm(ekf_al - gt_xy, axis=1)
    if gps_xy is not None:
        gps_al = apply_se2(gps_xy, R, tr)        # same transform (both odom)
        gps_err = np.linalg.norm(gps_al - gt_xy, axis=1)

    spikes = distinct_spikes(ekf_err, t, args.top_n, args.sep_sec)

    print(f"\nTop-{len(spikes)} distinct EKF position-error spikes "
          f"(robust SE(2)-aligned):\n")
    print(f"  {'t(min)':>7}  {'ekf_err':>8}  {'gps_err':>8}  {'|ekf-gps|':>9}  "
          f"{'dt_gps':>7}  {'sigma_x':>7}  {'vy':>7}   verdict")
    for i in spikes:
        tm = (t[i] - t0) / 60.0
        ge = gps_err[i] if gps_xy is not None else float('nan')
        eg = (np.hypot(*(ekf_xy[i] - gps_xy[i])) if gps_xy is not None
              else float('nan'))
        dg = dt_gps[i] if dt_gps is not None else float('nan')
        sx = np.sqrt(cov_x[i]) if cov_x is not None else float('nan')
        vyi = vy[i] if vy is not None else float('nan')
        if gps_xy is not None:
            verdict = ('GPS-DRIVEN (bad fix accepted)'
                       if ge > 0.5 * ekf_err[i]
                       else 'DEAD-RECKON (EKF left good GPS)')
        else:
            verdict = '(no gps columns)'
        print(f"  {tm:7.1f}  {ekf_err[i]:8.1f}  {ge:8.1f}  {eg:9.1f}  "
              f"{dg:7.2f}  {sx:7.2f}  {vyi:7.2f}   {verdict}")
    print()


if __name__ == '__main__':
    main()
