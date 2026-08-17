"""
trajectory_sources.py — one trajectory-vs-ground-truth figure per sensor source.

Data-only (no Docker, no ROS, no bag): runs on the raw NCLT CSVs like
audit_sensors.py. Where audit_sensors.py packs everything into a single 2x2
panel, this script emits ONE image per source so each can be inspected on its
own against ground truth. It exists to make the heading-observability story
visible: position is dead-reckoned as the integral of wheel speed along a
heading, so the QUALITY OF THE HEADING SOURCE is what bends each track away
from truth.

Four trajectories (each its own PNG):

  1. Wheels + gyro yaw            traj_wheels_gyro.png
       Heading = integrated gyro yaw rate, anchored to the true initial
       heading. A rate sensor with a bias (~-145 deg/hr here): the track
       slowly spirals off as the unmodelled bias integrates.

  2. Wheels + magnetometer yaw    traj_wheels_mag.png
       Heading = declination-corrected magnetometer (the EKF's anchor). An
       absolute reference, but disturbance-prone near structures (excursions
       to ~90 deg): the track kinks wherever the field is disturbed.

  3. GPS position only            traj_gps_position.png
       The raw RTK fixes (lat/lon -> ENU), no integration. Absolute position,
       excellent most of the time, with gross glitches in degraded stretches.

  4. GPS-over-motion              traj_gps_over_motion.png
       Heading = direction of GPS travel (per-fix displacement), used to
       dead-reckon wheel speed. The "GPS makes heading observable" idea
       standalone: clean while moving steadily, garbage at low speed (the
       displacement direction is noise-dominated) — which is why coupling it
       into the EKF was unstable and we kept GPS position-only.

Plus a SENSOR-ISOLATION set: hold one input at GROUND TRUTH so the residual
error is attributable entirely to the single real sensor named. Each combines
a real sensor with a perfect (GT) stand-in for the other input:

  5. Gyro yaw isolated            traj_iso_gyro_heading.png   (GT speed + gyro)
  6. Magnetometer yaw isolated    traj_iso_mag_heading.png    (GT speed + mag)
  7. GPS-over-motion isolated     traj_iso_gpsmotion_heading.png (GT speed + GPS)
  8. Wheel encoders isolated      traj_iso_wheel_speed.png   (GT heading + wheels)

So #5-7 show pure heading error (perfect speed, real heading source) and #8
shows pure wheel scale/slip error (perfect heading, real wheel speed) — the
same shape as truth but stretched by the ~5% over-distance.

Usage (host, needs numpy + matplotlib):
    python scripts/trajectory_sources.py [--session data/2012-01-08] \\
        [--outdir docs/figures] [--raw-mag]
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
from nclt_tools.readers import (  # noqa: E402
    read_ground_truth,
    read_imu,
    read_imu_euler,
    read_wheels,
)
from nclt_tools.transforms import frd_to_flu_gyro, ned_to_enu_position  # noqa: E402

# Mean Earth radius — equirectangular projection is accurate to well under
# 0.1% at campus scale (matches nclt_tools.gps_filtering).
_EARTH_RADIUS_M = 6_371_000.0
# Magnetic declination correction (+7.43 deg), as applied by the bag converter.
_DECLINATION_RAD = 0.1297

C_GT = '#1a9850'


def integrate(t, v, yaw, x0, y0):
    """Dead-reckon: x,y = start + cumulative integral of v along heading yaw."""
    dt = np.diff(t)
    xs = x0 + np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(yaw[:-1]) * dt)])
    ys = y0 + np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(yaw[:-1]) * dt)])
    return xs, ys


def rmse_vs_gt(t, xs, ys, t_gt, gx, gy):
    """RMSE of a trajectory against GT interpolated onto the trajectory's time."""
    gx_i = np.interp(t, t_gt, gx)
    gy_i = np.interp(t, t_gt, gy)
    return float(np.sqrt(np.mean((xs - gx_i) ** 2 + (ys - gy_i) ** 2)))


def gps_motion_heading(t_gps, e, n, t_w, min_step=0.5):
    """
    Heading from the direction of GPS travel, sampled only where the platform
    has moved at least ``min_step`` metres since the last sample (so the
    displacement direction is meaningful, not low-speed noise), then unwrapped
    and interpolated to the wheel timebase.
    """
    out_t, out_h = [], []
    last_e, last_n = e[0], n[0]
    for i in range(1, len(t_gps)):
        de, dn = e[i] - last_e, n[i] - last_n
        if math.hypot(de, dn) >= min_step:
            out_t.append(t_gps[i])
            out_h.append(math.atan2(dn, de))
            last_e, last_n = e[i], n[i]
    if len(out_t) < 2:
        return np.full_like(t_w, np.nan)
    out_t = np.asarray(out_t)
    out_h = np.unwrap(np.asarray(out_h))
    return np.interp(t_w, out_t, out_h)


def load_sources(sensor_dir, gt_path, raw_mag=False):
    """Load and align all sensor streams; return everything on a common window."""
    ts_w, v_l, v_r = read_wheels(sensor_dir / 'wheels.csv')
    v = (v_l + v_r) * 0.5
    t_w = ts_w.astype(np.float64) / 1e6

    ts_i, _, gyro_frd = read_imu(sensor_dir / 'ms25.csv')
    t_i = ts_i.astype(np.float64) / 1e6
    _, _, gz_flu = frd_to_flu_gyro(gyro_frd[:, 0], gyro_frd[:, 1], gyro_frd[:, 2])

    ts_e, _, _, heading_mag = read_imu_euler(sensor_dir / 'ms25_euler.csv')
    t_e = ts_e.astype(np.float64) / 1e6
    yaw_mag = np.unwrap(math.pi / 2.0 - heading_mag)
    if not raw_mag:
        yaw_mag = yaw_mag + _DECLINATION_RAD

    ts_gt, x_n, y_n, z_n, _, _, heading_gt = read_ground_truth(gt_path)
    t_gt = ts_gt.astype(np.float64) / 1e6
    gx, gy, _ = ned_to_enu_position(x_n, y_n, z_n)
    yaw_gt = np.unwrap(math.pi / 2.0 - heading_gt)

    # GPS fixes (mode >= 2), lat/lon (radians) -> ENU, anchored to GT at the
    # first fix so the track sits in the ground-truth frame.
    raw = np.genfromtxt(sensor_dir / 'gps_rtk.csv', delimiter=',')
    valid = raw[:, 1].astype(int) >= 2
    t_gps = raw[valid, 0] / 1e6
    lat, lon = raw[valid, 3], raw[valid, 4]
    e = _EARTH_RADIUS_M * (lon - lon[0]) * math.cos(lat[0])
    n = _EARTH_RADIUS_M * (lat - lat[0])
    e += np.interp(t_gps[0], t_gt, gx) - e[0]
    n += np.interp(t_gps[0], t_gt, gy) - n[0]

    # Clip the dead-reckoning sources to the overlap of all streams.
    lo = max(t_w[0], t_i[0], t_e[0], t_gt[0])
    hi = min(t_w[-1], t_i[-1], t_e[-1], t_gt[-1])
    sel = (t_w >= lo) & (t_w <= hi)
    t_w, v = t_w[sel], v[sel]

    # Gyro yaw: integrate the rate, anchor to GT yaw at the start.
    yaw_gyro_i = np.concatenate(
        [[0.0], np.cumsum(0.5 * (gz_flu[1:] + gz_flu[:-1]) * np.diff(t_i))]
    )
    yaw_gyro = np.interp(t_w, t_i, yaw_gyro_i)
    yaw_gyro = yaw_gyro - yaw_gyro[0] + np.interp(t_w[0], t_gt, yaw_gt)

    yaw_m = np.interp(t_w, t_e, yaw_mag)
    yaw_gpsmot = gps_motion_heading(t_gps, e, n, t_w)

    # Ground-truth forward speed and heading on the wheel timebase, for the
    # isolation experiments (substitute GT for the OTHER input so the residual
    # error is attributable to the one real sensor). Forward speed for a
    # nonholonomic platform is the ground speed |d(position)/dt|.
    v_gt = np.interp(
        t_w,
        0.5 * (t_gt[1:] + t_gt[:-1]),
        np.hypot(np.diff(gx), np.diff(gy)) / np.diff(t_gt),
    )
    yaw_gt_w = np.interp(t_w, t_gt, yaw_gt)

    x0, y0 = np.interp(t_w[0], t_gt, gx), np.interp(t_w[0], t_gt, gy)

    return {
        't_w': t_w, 'v': v, 'x0': x0, 'y0': y0,
        'yaw_gyro': yaw_gyro, 'yaw_m': yaw_m, 'yaw_gpsmot': yaw_gpsmot,
        'v_gt': v_gt, 'yaw_gt_w': yaw_gt_w,
        't_gt': t_gt, 'gx': gx, 'gy': gy,
        't_gps': t_gps, 'gps_e': e, 'gps_n': n,
    }


def plot_one(outpath, title, traj_x, traj_y, gt_x, gt_y, color, rmse):
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.plot(gt_x, gt_y, color=C_GT, lw=1.1, label='Ground truth', zorder=2)
    ax.plot(traj_x, traj_y, color=color, lw=0.8, alpha=0.85,
            label=f'{title}  (RMSE {rmse:,.0f} m)', zorder=3)
    ax.plot(gt_x[0], gt_y[0], 'o', color=C_GT, ms=8, zorder=4, label='Start')
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.set_title(f'Ground truth  vs  {title}')
    ax.axis('equal')
    ax.legend(fontsize=9, loc='best')
    ax.grid(ls='--', lw=0.35, alpha=0.55)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {outpath}   (RMSE {rmse:,.1f} m)')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', default='data/2012-01-08',
                        help='NCLT session directory (default: data/2012-01-08)')
    parser.add_argument('--outdir', default='docs/figures',
                        help='Output directory for the figures')
    parser.add_argument('--raw-mag', action='store_true',
                        help='Use the raw (un-declination-corrected) magnetometer '
                             'yaw, matching fig5_sensor_audit.png')
    args = parser.parse_args()

    session = Path(args.session)
    sensor_dir = session / 'sensor_data'
    gt_files = sorted(session.glob('groundtruth_*.csv')) \
        or sorted(sensor_dir.glob('groundtruth_*.csv'))
    if not sensor_dir.exists() or not gt_files:
        print(f'ERROR: session data not found under {session} '
              f'(need sensor_data/ and groundtruth_*.csv)', file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print('Loading sources ...')
    d = load_sources(sensor_dir, gt_files[0], raw_mag=args.raw_mag)
    t_w, v, x0, y0 = d['t_w'], d['v'], d['x0'], d['y0']
    t_gt, gx, gy = d['t_gt'], d['gx'], d['gy']

    # GT clipped to the dead-reckoning window, for a clean reference line.
    gt_sel = (t_gt >= t_w[0]) & (t_gt <= t_w[-1])
    gt_x, gt_y = gx[gt_sel], gy[gt_sel]

    print('Generating figures ...')

    # 1. Wheels + gyro yaw
    xg, yg = integrate(t_w, v, d['yaw_gyro'], x0, y0)
    plot_one(outdir / 'traj_wheels_gyro.png', 'Wheels + gyro yaw',
             xg, yg, gt_x, gt_y, '#2166ac',
             rmse_vs_gt(t_w, xg, yg, t_gt, gx, gy))

    # 2. Wheels + magnetometer yaw
    xm, ym = integrate(t_w, v, d['yaw_m'], x0, y0)
    mag_label = 'Wheels + magnetometer yaw' + ('' if args.raw_mag
                                               else ' (declination-corrected)')
    plot_one(outdir / 'traj_wheels_mag.png', mag_label,
             xm, ym, gt_x, gt_y, '#d73027',
             rmse_vs_gt(t_w, xm, ym, t_gt, gx, gy))

    # 3. GPS position only
    t_gps, ge, gn = d['t_gps'], d['gps_e'], d['gps_n']
    gps_sel = (t_gps >= t_w[0]) & (t_gps <= t_w[-1])
    plot_one(outdir / 'traj_gps_position.png', 'GPS position only',
             ge[gps_sel], gn[gps_sel], gt_x, gt_y, '#542788',
             rmse_vs_gt(t_gps[gps_sel], ge[gps_sel], gn[gps_sel], t_gt, gx, gy))

    # 4. GPS-over-motion
    yaw_gm = d['yaw_gpsmot']
    if np.all(np.isnan(yaw_gm)):
        print('  Skipping GPS-over-motion: insufficient GPS motion samples.')
    else:
        xgm, ygm = integrate(t_w, v, yaw_gm, x0, y0)
        plot_one(outdir / 'traj_gps_over_motion.png', 'GPS-over-motion (heading)',
                 xgm, ygm, gt_x, gt_y, '#e08214',
                 rmse_vs_gt(t_w, xgm, ygm, t_gt, gx, gy))

    # ── Sensor-isolation set: substitute ground truth for the OTHER input so
    #    the residual error isolates the single real sensor named. ───────────
    print('Generating sensor-isolation figures (GT for the other input) ...')
    v_gt, yaw_gt_w = d['v_gt'], d['yaw_gt_w']

    # Gyro heading isolated: perfect (GT) speed, real gyro yaw.
    xi, yi = integrate(t_w, v_gt, d['yaw_gyro'], x0, y0)
    plot_one(outdir / 'traj_iso_gyro_heading.png',
             'Gyro yaw isolated (GT speed)', xi, yi, gt_x, gt_y, '#2166ac',
             rmse_vs_gt(t_w, xi, yi, t_gt, gx, gy))

    # Magnetometer heading isolated.
    xi, yi = integrate(t_w, v_gt, d['yaw_m'], x0, y0)
    plot_one(outdir / 'traj_iso_mag_heading.png',
             'Magnetometer yaw isolated (GT speed)', xi, yi, gt_x, gt_y, '#d73027',
             rmse_vs_gt(t_w, xi, yi, t_gt, gx, gy))

    # GPS-over-motion heading isolated.
    if not np.all(np.isnan(yaw_gm)):
        xi, yi = integrate(t_w, v_gt, yaw_gm, x0, y0)
        plot_one(outdir / 'traj_iso_gpsmotion_heading.png',
                 'GPS-over-motion yaw isolated (GT speed)', xi, yi, gt_x, gt_y,
                 '#e08214', rmse_vs_gt(t_w, xi, yi, t_gt, gx, gy))

    # Wheel encoders isolated: perfect (GT) heading, real wheel speed.
    xi, yi = integrate(t_w, v, yaw_gt_w, x0, y0)
    plot_one(outdir / 'traj_iso_wheel_speed.png',
             'Wheel speed isolated (GT heading)', xi, yi, gt_x, gt_y, '#762a83',
             rmse_vs_gt(t_w, xi, yi, t_gt, gx, gy))

    print('\nDone.')


if __name__ == '__main__':
    main()
