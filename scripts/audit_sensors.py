"""
audit_sensors.py — Data-only experiments that validate the EKF fix set.

Runs entirely on the raw NCLT CSVs: no Docker, no ROS, no bag. Four audits:

1. Magnetometer heading audit
   (π/2 − ms25_euler heading) − GT yaw over time. Prediction: mean ≈ −7°
   (uncorrected magnetic declination) with localized excursions to ~±120°
   (campus magnetic disturbances). Confirms why absolute IMU yaw must not
   be fused as truth.

2. GPS quality scan
   - Fix-to-fix implied speed over gps_rtk.csv; flags physically impossible
     fixes (> 5 m/s for a ~1.6 m/s platform). Validates the converter's
     velocity gate and characterizes RTK re-convergence outliers.
   - Durations of mode<3 stretches, and the GPS mode timeline for the final
     25 minutes. Validates re-admitting mode-2 fixes.

3. Dead-reckoning baselines
   Wheels + gyro-only yaw vs wheels + magnetometer yaw, both against ground
   truth. Bounds what the EKF can achieve with each heading source.

4. Wheel odometry sanity check
   Integrated wheel distance vs ground-truth path length (catches wrong
   units/columns in one number).

Usage (host, needs numpy + matplotlib):
    python scripts/audit_sensors.py [--session data/2012-01-08] \\
        [--outdir docs/figures]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Allow running from the repo root without installing nclt_tools
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'nclt_tools'))
from nclt_tools.gps_filtering import implied_speeds, velocity_gate_mask  # noqa: E402
from nclt_tools.readers import (  # noqa: E402
    read_ground_truth,
    read_imu,
    read_imu_euler,
    read_wheels,
)
from nclt_tools.transforms import frd_to_flu_gyro, ned_to_enu_position  # noqa: E402

MAX_SPEED_GATE = 15.0  # m/s, must match bag_converter._GPS_MAX_SPEED_MPS


def wrap_to_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ── 1. Magnetometer heading audit ───────────────────────────────────────────

def heading_audit(sensor_dir: Path, gt_path: Path):
    ts_e, _, _, heading_mag = read_imu_euler(sensor_dir / 'ms25_euler.csv')
    ts_gt, _, _, _, _, _, heading_gt = read_ground_truth(gt_path)

    yaw_mag = math.pi / 2.0 - heading_mag         # NED heading → ENU yaw
    yaw_gt = math.pi / 2.0 - heading_gt

    t_e = ts_e.astype(np.float64) / 1e6
    t_gt = ts_gt.astype(np.float64) / 1e6

    # Restrict to GT coverage, interpolate unwrapped GT yaw to IMU timestamps
    in_range = (t_e >= t_gt[0]) & (t_e <= t_gt[-1])
    t_e, yaw_mag = t_e[in_range], yaw_mag[in_range]
    yaw_gt_i = np.interp(t_e, t_gt, np.unwrap(yaw_gt))

    err = wrap_to_pi(yaw_mag - yaw_gt_i)
    err_deg = np.degrees(err)

    print('\n── 1. Magnetometer heading audit '
          '(IMU euler yaw − GT yaw, ENU) ' + '─' * 14)
    print(f'   Samples            : {len(err_deg):,d}')
    print(f'   Mean error         : {np.mean(err_deg):8.2f} °   '
          f'(magnetic declination if ≈ -7°)')
    print(f'   Std                : {np.std(err_deg):8.2f} °')
    print(f'   Max |error|        : {np.max(np.abs(err_deg)):8.2f} °')
    print(f'   P99 |error|        : {np.percentile(np.abs(err_deg), 99):8.2f} °')
    return t_e, err_deg


# ── 2. GPS quality scan ──────────────────────────────────────────────────────

def gps_scan(sensor_dir: Path, t0_s: float):
    raw = np.genfromtxt(sensor_dir / 'gps_rtk.csv', delimiter=',')
    t_all = raw[:, 0] / 1e6
    mode_all = raw[:, 1].astype(int)

    valid = mode_all >= 2
    ts_us = raw[valid, 0].astype(np.uint64)
    mode = mode_all[valid]
    lat = raw[valid, 3]
    lon = raw[valid, 4]
    t_v = t_all[valid]

    speeds = implied_speeds(ts_us, lat, lon)
    keep = velocity_gate_mask(ts_us, lat, lon, max_speed_mps=MAX_SPEED_GATE)

    print('\n── 2. GPS quality scan ' + '─' * 47)
    print(f'   Rows total / mode≥2 : {len(t_all):,d} / {len(t_v):,d} '
          f'(mode 2: {int(np.sum(mode == 2)):,d}, mode 3: {int(np.sum(mode >= 3)):,d})')

    flagged = np.where(speeds > MAX_SPEED_GATE)[0]
    print(f'\n   Implied-speed outliers (> {MAX_SPEED_GATE} m/s): {len(flagged)}')
    for i in flagged[:20]:
        print(f'     t = {(t_v[i] - t0_s) / 60.0:6.2f} min   mode={mode[i]}   '
              f'implied speed = {speeds[i]:8.1f} m/s')
    if len(flagged) > 20:
        print(f'     … and {len(flagged) - 20} more')
    print(f'   Velocity gate would drop {int(np.sum(~keep))} fixes total')

    # Window around the historical t=69.4 min spike
    w = (t_v - t0_s >= 67 * 60) & (t_v - t0_s <= 72 * 60)
    if np.any(w):
        ws = speeds[w]
        print(f'\n   Window t = 67–72 min: {int(np.sum(w))} fixes, '
              f'max implied speed = {np.max(ws):.1f} m/s, '
              f'{int(np.sum(ws > MAX_SPEED_GATE))} above gate')
    else:
        print('\n   Window t = 67–72 min: no mode≥2 fixes')

    # Durations of stretches without a mode-3 fix
    t3 = t_v[mode >= 3]
    if len(t3) > 1:
        gaps = np.diff(t3)
        print(f'\n   Gaps between consecutive mode-3 fixes:')
        print(f'     > 1 s: {int(np.sum(gaps > 1)):,d}    > 5 s: {int(np.sum(gaps > 5)):,d}    '
              f'> 60 s: {int(np.sum(gaps > 60)):,d}    max: {np.max(gaps):.1f} s')
        end_no3 = t_all[-1] - t3[-1]
        print(f'     Session ends {end_no3 / 60.0:.1f} min after the last mode-3 fix')

    # Final 25 minutes, per-minute mode counts
    t_end = t_all[-1]
    print('\n   GPS mode timeline, final 25 minutes (counts per minute):')
    print('     min_from_end   mode0  mode1  mode2  mode3')
    for m in range(25, 0, -1):
        lo, hi = t_end - m * 60, t_end - (m - 1) * 60
        sel = (t_all >= lo) & (t_all < hi)
        c = [int(np.sum(mode_all[sel] == k)) for k in range(4)]
        print(f'     {m:12d}   {c[0]:5d}  {c[1]:5d}  {c[2]:5d}  {c[3]:5d}')

    return t_v, speeds, t_all, mode_all


# ── 3. Dead-reckoning baselines ──────────────────────────────────────────────

def dead_reckoning(sensor_dir: Path, gt_path: Path):
    ts_w, v_l, v_r = read_wheels(sensor_dir / 'wheels.csv')
    v = (v_l + v_r) * 0.5
    t_w = ts_w.astype(np.float64) / 1e6

    ts_i, _, gyro_frd = read_imu(sensor_dir / 'ms25.csv')
    t_i = ts_i.astype(np.float64) / 1e6
    _, _, gz_flu = frd_to_flu_gyro(gyro_frd[:, 0], gyro_frd[:, 1], gyro_frd[:, 2])

    ts_e, _, _, heading_mag = read_imu_euler(sensor_dir / 'ms25_euler.csv')
    t_e = ts_e.astype(np.float64) / 1e6
    yaw_mag = np.unwrap(math.pi / 2.0 - heading_mag)

    ts_gt, x_n, y_n, z_n, _, _, heading_gt = read_ground_truth(gt_path)
    t_gt = ts_gt.astype(np.float64) / 1e6
    gx, gy, _ = ned_to_enu_position(x_n, y_n, z_n)
    yaw_gt = np.unwrap(math.pi / 2.0 - heading_gt)

    # Clip wheels to the overlap of all sources
    lo = max(t_w[0], t_i[0], t_e[0], t_gt[0])
    hi = min(t_w[-1], t_i[-1], t_e[-1], t_gt[-1])
    sel = (t_w >= lo) & (t_w <= hi)
    t_w, v = t_w[sel], v[sel]

    # Gyro-only yaw: integrate yaw rate, anchored at GT yaw at t_w[0]
    yaw_gyro_i = np.concatenate([[0.0], np.cumsum(0.5 * (gz_flu[1:] + gz_flu[:-1]) * np.diff(t_i))])
    yaw_gyro = np.interp(t_w, t_i, yaw_gyro_i)
    yaw0 = np.interp(t_w[0], t_gt, yaw_gt)
    yaw_gyro = yaw_gyro - yaw_gyro[0] + yaw0

    # Magnetometer yaw, interpolated to wheel timestamps (its own absolute ref)
    yaw_m = np.interp(t_w, t_e, yaw_mag)

    # Integrate both, starting at the GT position at t_w[0]
    x0 = np.interp(t_w[0], t_gt, gx)
    y0 = np.interp(t_w[0], t_gt, gy)
    dt = np.diff(t_w)

    def integrate(yaw):
        xs = x0 + np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(yaw[:-1]) * dt)])
        ys = y0 + np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(yaw[:-1]) * dt)])
        return xs, ys

    xg, yg = integrate(yaw_gyro)
    xm, ym = integrate(yaw_m)
    gx_i = np.interp(t_w, t_gt, gx)
    gy_i = np.interp(t_w, t_gt, gy)

    err_g = np.hypot(xg - gx_i, yg - gy_i)
    err_m = np.hypot(xm - gx_i, ym - gy_i)

    print('\n── 3. Dead-reckoning baselines (wheels + heading source) ' + '─' * 12)
    print('                          gyro-only      magnetometer')
    print(f'   RMSE position      : {np.sqrt(np.mean(err_g**2)):9.1f} m   {np.sqrt(np.mean(err_m**2)):9.1f} m')
    print(f'   Median             : {np.median(err_g):9.1f} m   {np.median(err_m):9.1f} m')
    print(f'   Final error        : {err_g[-1]:9.1f} m   {err_m[-1]:9.1f} m')

    # 4. Wheel distance sanity check (M7)
    dist_wheel = float(np.sum(np.abs(v[:-1]) * dt))
    dist_gt = float(np.sum(np.hypot(np.diff(gx), np.diff(gy))))
    ratio = dist_wheel / dist_gt if dist_gt > 0 else float('nan')
    print('\n── 4. Wheel odometry sanity check ' + '─' * 36)
    print(f'   Integrated wheel distance : {dist_wheel:10.1f} m')
    print(f'   GT path length            : {dist_gt:10.1f} m')
    print(f'   Ratio (expect ≈ 1.0)      : {ratio:10.3f}')

    return t_w, (xg, yg), (xm, ym), (gx_i, gy_i)


# ── Figure ───────────────────────────────────────────────────────────────────

def make_figure(outpath: Path, t0_s: float,
                t_hdg, hdg_err_deg,
                gps_t, gps_speeds, all_t, all_mode,
                t_dr, dr_gyro, dr_mag, dr_gt):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.plot((t_hdg - t0_s) / 60.0, hdg_err_deg, lw=0.4, color='#762a83')
    ax1.axhline(np.mean(hdg_err_deg), color='k', ls=':', lw=0.8,
                label=f'mean = {np.mean(hdg_err_deg):.1f}°')
    ax1.set_xlabel('Time (min)'); ax1.set_ylabel('Heading error (°)')
    ax1.set_title('Magnetometer yaw − GT yaw')
    ax1.legend(fontsize=8); ax1.grid(ls='--', lw=0.35, alpha=0.55)

    ax2.semilogy((gps_t - t0_s) / 60.0, np.clip(gps_speeds, 1e-3, None),
                 '.', ms=2, color='#2166ac')
    ax2.axhline(MAX_SPEED_GATE, color='r', ls='--', lw=0.8,
                label=f'gate = {MAX_SPEED_GATE} m/s')
    ax2.axhline(1.6, color='gray', ls=':', lw=0.8, label='platform max 1.6 m/s')
    ax2.set_xlabel('Time (min)'); ax2.set_ylabel('Implied speed (m/s)')
    ax2.set_title('GPS fix-to-fix implied speed')
    ax2.legend(fontsize=8); ax2.grid(ls='--', lw=0.35, alpha=0.55)

    ax3.plot(dr_gt[0], dr_gt[1], color='#1a9850', lw=0.8, label='Ground truth')
    ax3.plot(dr_gyro[0], dr_gyro[1], color='#2166ac', lw=0.7, label='Wheels + gyro yaw')
    ax3.plot(dr_mag[0], dr_mag[1], color='#d73027', lw=0.7, alpha=0.8,
             label='Wheels + magnetometer yaw')
    ax3.set_xlabel('East (m)'); ax3.set_ylabel('North (m)')
    ax3.set_title('Dead-reckoning baselines'); ax3.axis('equal')
    ax3.legend(fontsize=8); ax3.grid(ls='--', lw=0.35, alpha=0.55)

    t_end = all_t[-1]
    last25 = all_t >= t_end - 25 * 60
    ax4.scatter((all_t[last25] - t0_s) / 60.0, all_mode[last25],
                s=3, c=np.where(all_mode[last25] >= 2, '#4dac26', '#d01c8b'),
                linewidths=0)
    ax4.set_yticks([0, 1, 2, 3])
    ax4.set_xlabel('Time (min)'); ax4.set_ylabel('GPS mode')
    ax4.set_title('GPS mode — final 25 minutes')
    ax4.grid(ls='--', lw=0.35, alpha=0.55)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved figure: {outpath}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', default='data/2012-01-08',
                        help='NCLT session directory (default: data/2012-01-08)')
    parser.add_argument('--outdir', default='docs/figures',
                        help='Output directory for the audit figure')
    args = parser.parse_args()

    session = Path(args.session)
    sensor_dir = session / 'sensor_data'
    gt_files = sorted(session.glob('groundtruth_*.csv'))
    if not gt_files:
        # Some layouts keep ground truth alongside sensor_data
        gt_files = sorted(sensor_dir.glob('groundtruth_*.csv'))
    if not sensor_dir.exists() or not gt_files:
        print(f'ERROR: session data not found under {session} '
              f'(need sensor_data/ and groundtruth_*.csv)', file=sys.stderr)
        sys.exit(1)
    gt_path = gt_files[0]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Session start reference for minutes-from-start printouts
    ts_gt, *_ = read_ground_truth(gt_path)
    t0_s = float(ts_gt[0]) / 1e6

    t_hdg, hdg_err = heading_audit(sensor_dir, gt_path)
    gps_t, gps_speeds, all_t, all_mode = gps_scan(sensor_dir, t0_s)
    t_dr, dr_gyro, dr_mag, dr_gt = dead_reckoning(sensor_dir, gt_path)

    make_figure(outdir / 'fig5_sensor_audit.png', t0_s,
                t_hdg, hdg_err, gps_t, gps_speeds, all_t, all_mode,
                t_dr, dr_gyro, dr_mag, dr_gt)
    print('\nDone.')


if __name__ == '__main__':
    main()
