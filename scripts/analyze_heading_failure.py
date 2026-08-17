"""
analyze_heading_failure.py — Offline hypothesis test for a large EKF heading
tracking error in the gyro-only configuration (no absolute yaw anchor).

Data-only: runs entirely on an archived evaluation CSV plus the raw NCLT
CSVs. No Docker, no ROS, no bag, no re-run of the pipeline. Reuses
nclt_tools readers/transforms/alignment.

Background (see docs/notes/heading-estimation-and-imu-bias.md): an earlier
gyro-only configuration (no absolute yaw anchor) fixed the km-scale
vy/GPS-starvation runaway (max error 766 m, max |vy| 0.36 m/s) but EKF
heading stopped tracking the robot's turns (heading RMSE 89°, P95 174°) and
one divergence event peaked at 766 m at t≈12.7 min with EKF σ_x reaching
468 m. Three hypotheses are on the table:

  H1  unmodeled gyro bias + weak yaw observability — yaw drifts at the bias
      rate; GPS-via-cross-covariance can't repair it fast enough.
  H2  EKF 5σ Mahalanobis gate lockout — once dead-reckoning diverges,
      innovations exceed 5σ while σ is small → GPS rejected → drift → σ ramps
      to hundreds of metres → snap-back. Gate converts a yaw transient into a
      position excursion.
  H3  early-session RTK convergence noise — bad early fixes (carrying 1 m²
      covariance) seed a yaw error via cross-covariance that H1/H2 amplify.

The five checks below map onto these. They print numbers and a tentative
read; the final call is the user's.

Usage (host, needs numpy + matplotlib):
    python scripts/analyze_heading_failure.py \\
        [--csv docs/figures/evaluation_gyro_only_baseline.csv] \\
        [--session data/2012-01-08] \\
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
from nclt_tools.alignment import align_se2_robust, se2_umeyama  # noqa: E402
from nclt_tools.gps_filtering import implied_speeds  # noqa: E402
from nclt_tools.readers import read_imu  # noqa: E402
from nclt_tools.transforms import frd_to_flu_gyro  # noqa: E402


# ── Colours ──────────────────────────────────────────────────────────────────
C_EKF = '#2166ac'
C_GT = '#1a9850'
C_ERR = '#d73027'
C_COV = '#762a83'
C_GYRO = '#e66101'


def wrap_to_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ── Loading ──────────────────────────────────────────────────────────────────

def load_eval(path: Path) -> dict:
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size == 0:
        print(f"ERROR: {path} is empty.", file=sys.stderr)
        sys.exit(1)
    cols = data.dtype.names
    out = {
        't': data['timestamp'].astype(float),
        'ekf_xy': np.column_stack([data['ekf_x'], data['ekf_y']]).astype(float),
        'gt_xy': np.column_stack([data['gt_x'], data['gt_y']]).astype(float),
        'ekf_yaw': data['ekf_yaw'].astype(float),
        'gt_yaw': data['gt_yaw'].astype(float),
    }
    for opt in ('cov_x', 'cov_y', 'cov_yaw', 'ekf_vx', 'ekf_vy',
                'gps_x', 'gps_y', 'dt_gps_sec'):
        out[opt] = data[opt].astype(float) if opt in cols else None
    return out


# ── Check 4 — θ0 / frame offset (interpretation anchor) ──────────────────────

def check4_theta0(ev: dict, theta_align: float) -> float:
    """GT initial ENU yaw vs the t=0 residual vs the recovered SE(2) rotation.

    All three should agree: the odom frame is rotated from ENU by the robot's
    true initial heading, recovered by alignment. If they disagree the run is
    mis-initialized rather than drifting.
    """
    theta0 = float(ev['gt_yaw'][0])                       # GT ENU yaw at t=0
    resid0 = float(wrap_to_pi(ev['ekf_yaw'][0] - ev['gt_yaw'][0]))
    print('\n── Check 4: frame offset θ0 (interpretation anchor) ' + '─' * 9)
    print(f"   GT initial ENU yaw  θ0      : {math.degrees(theta0):8.2f} °")
    print(f"   EKF yaw at t=0              : {math.degrees(ev['ekf_yaw'][0]):8.2f} °")
    print(f"   Residual (ekf−gt) at t=0   : {math.degrees(resid0):8.2f} °   "
          f"(expected ≈ −θ0 = {math.degrees(-theta0):.2f}°)")
    print(f"   Robust SE(2) rotation      : {math.degrees(theta_align):8.2f} °   "
          f"(expected ≈ θ0)")
    agree = (abs(wrap_to_pi(theta_align - theta0)) < math.radians(10)
             and abs(wrap_to_pi(resid0 + theta0)) < math.radians(10))
    print(f"   → {'consistent (frame offset as expected)' if agree else 'MISMATCH — suspect initialization'}")
    return theta0


# ── Check 1 — yaw drift timeline (decides H1) ────────────────────────────────

def check1_yaw_drift(ev: dict, sensor_dir: Path) -> dict:
    t = ev['t']
    t_min = (t - t[0]) / 60.0
    dur_min = float(t_min[-1])

    # Residual beyond the constant frame offset = EKF yaw *tracking* error.
    resid = wrap_to_pi(ev['ekf_yaw'] - ev['gt_yaw'])
    detr = wrap_to_pi(resid - resid[0])
    detr_deg = np.degrees(detr)

    # Robust secular trend on the detrended residual (deg/min): use a Theil-like
    # estimate via median of pairwise slopes is overkill — a plain LS slope over
    # the whole session plus the pre-spike window is enough to see drift.
    slope_all = float(np.polyfit(t_min, detr_deg, 1)[0])

    # Independent gyro-bias estimate: integrate ms25 gyro-z (FLU) over the eval
    # window and compare its net yaw change to GT's.
    ts_i, _, gyro_frd = read_imu(sensor_dir / 'ms25.csv')
    t_i = ts_i.astype(np.float64) / 1e6
    _, _, gz = frd_to_flu_gyro(gyro_frd[:, 0], gyro_frd[:, 1], gyro_frd[:, 2])
    sel = (t_i >= t[0]) & (t_i <= t[-1])
    t_i, gz = t_i[sel], gz[sel]
    gyro_yaw = np.concatenate([[0.0],
                               np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t_i))])
    gyro_change = float(gyro_yaw[-1])
    gt_change = float(np.unwrap(ev['gt_yaw'])[-1] - np.unwrap(ev['gt_yaw'])[0])
    net_err = gyro_change - gt_change
    bias_rate_deg_min = math.degrees(net_err) / dur_min
    bias_rate_deg_hr = bias_rate_deg_min * 60.0

    print('\n── Check 1: yaw drift timeline (decides H1) ' + '─' * 17)
    print(f"   Detrended yaw error |·|  mean/P95/max : "
          f"{np.mean(np.abs(detr_deg)):.1f} / "
          f"{np.percentile(np.abs(detr_deg), 95):.1f} / "
          f"{np.max(np.abs(detr_deg)):.1f} °")
    print(f"   LS secular trend (full session)       : {slope_all:+.3f} °/min")
    print(f"   Gyro-integrated yaw change            : {math.degrees(gyro_change):8.1f} °")
    print(f"   GT yaw change (same window)           : {math.degrees(gt_change):8.1f} °")
    print(f"   Gyro − GT net yaw error              : {math.degrees(net_err):8.1f} °")
    print(f"   ⇒ implied gyro bias rate             : {bias_rate_deg_min:+.3f} °/min "
          f"({bias_rate_deg_hr:+.1f} °/hr)")
    # Tentative read
    big_drift = np.percentile(np.abs(detr_deg), 95) > 30.0
    bias_significant = abs(bias_rate_deg_hr) > 20.0
    if big_drift and bias_significant:
        print("   → H1 SUPPORTED: large yaw tracking error + significant gyro bias rate.")
    elif big_drift and not bias_significant:
        print("   → yaw tracking error is large but NOT explained by mean gyro bias —")
        print("     look for a step (init / bad-GPS seed) rather than steady drift.")
    else:
        print("   → yaw tracking error modest; H1 not the dominant failure.")
    return {
        't_min': t_min, 'detr_deg': detr_deg, 'slope_all': slope_all,
        'gyro_yaw': gyro_yaw, 't_i_min': (t_i - t[0]) / 60.0,
        'gt_yaw_unwrap': np.unwrap(ev['gt_yaw']),
        'bias_rate_deg_hr': bias_rate_deg_hr,
    }


# ── Check 2 — gate-lockout timeline (decides H2) ─────────────────────────────

def check2_gate_lockout(ev: dict, spike_t: float) -> dict:
    t = ev['t']
    t_min = (t - t[0]) / 60.0
    out = {'t_min': t_min}

    if ev['cov_x'] is not None:
        sigma_x = np.sqrt(np.clip(ev['cov_x'], 0, None))
        out['sigma_x'] = sigma_x
        i_peak = int(np.argmax(sigma_x))
        print('\n── Check 2: gate-lockout timeline (decides H2) ' + '─' * 14)
        print(f"   Peak σ_x                 : {sigma_x[i_peak]:8.1f} m  "
              f"at t={t_min[i_peak]:.1f} min")
    else:
        print('\n── Check 2: gate-lockout timeline (decides H2) ' + '─' * 14)
        print("   cov_x not in CSV — cannot assess σ ramp.")
        return out

    if ev['gps_x'] is not None:
        disagree = np.hypot(ev['ekf_xy'][:, 0] - ev['gps_x'],
                            ev['ekf_xy'][:, 1] - ev['gps_y'])
        out['disagree'] = disagree
        valid = ~np.isnan(disagree)
        if valid.any():
            i_d = int(np.nanargmax(np.where(valid, disagree, np.nan)))
            print(f"   Peak EKF−GPS disagreement: {disagree[i_d]:8.1f} m  "
                  f"at t={t_min[i_d]:.1f} min  (both odom frame)")
    else:
        print("   gps_x not in CSV — cannot compare EKF vs GPS directly.")

    # Behaviour leading into the spike: does σ ramp from small while
    # disagreement grows, then both collapse? Report σ at onset vs peak.
    spike_min = (spike_t - t[0]) / 60.0
    pre = (t >= spike_t - 180) & (t <= spike_t)
    if pre.any():
        seg = sigma_x[pre]
        print(f"   In the 3 min before the {spike_min:.1f}-min spike: "
              f"σ_x rose {seg[0]:.1f} → {seg.max():.1f} m")
        post = (t >= spike_t) & (t <= spike_t + 180)
        if post.any():
            print(f"   In the 3 min after: σ_x fell to {sigma_x[post][-1]:.1f} m "
                  f"(snap-back if it collapses)")
    ramp = sigma_x[i_peak] > 50.0
    print(f"   → {'H2 SUPPORTED: σ ramped to >50 m (gate lockout signature).' if ramp else 'σ stayed bounded; gate lockout not indicated.'}")
    return out


# ── Check 3 — early-session RTK quality (decides H3) ─────────────────────────

def check3_early_gps(sensor_dir: Path, t0_s: float) -> dict:
    raw = np.genfromtxt(sensor_dir / 'gps_rtk.csv', delimiter=',')
    t_all = raw[:, 0] / 1e6
    mode = raw[:, 1].astype(int)
    valid = mode >= 2
    ts_us = raw[valid, 0].astype(np.uint64)
    lat = raw[valid, 3]
    lon = raw[valid, 4]
    t_v = t_all[valid]
    rel_min = (t_v - t0_s) / 60.0

    speeds = implied_speeds(ts_us, lat, lon)

    early = (rel_min >= 0) & (rel_min <= 3.0)
    conv = (rel_min >= 0) & (rel_min <= 1.5)
    print('\n── Check 3: early-session RTK quality (decides H3) ' + '─' * 10)
    print(f"   mode≥2 fixes in first 3.0 min : {int(np.sum(early))}")
    if np.any(conv):
        sc = speeds[conv]
        print(f"   Implied speed, first 1.5 min  : "
              f"median {np.median(sc):.1f}, max {np.max(sc):.1f} m/s  "
              f"({int(np.sum(sc > 1.6))} fixes > platform 1.6 m/s)")
    # Local ENU relative to first early fix, for shape inspection
    R = 6_378_137.0
    lat0, lon0 = lat[early][0], lon[early][0]
    e = R * (lon[early] - lon0) * math.cos(lat0)
    n = R * (lat[early] - lat0)
    high = speeds[early] > 1.6
    print(f"   → {'noisy/jumpy early track (inspect panel 3 for a yaw-seeding offset)' if high.sum() > 5 else 'early track clean; H3 unlikely to be the seed.'}")
    return {'rel_min': rel_min[early], 'e': e, 'n': n,
            'speed': speeds[early], 'high': high}


# ── Check 5 — error shape into the spike (H1+H2 ramp vs H3 step) ──────────────

def check5_error_shape(ev: dict, pos_err: np.ndarray, spike_t: float) -> dict:
    t = ev['t']
    t_min = (t - t[0]) / 60.0
    win = (t >= t[0]) & (t <= spike_t)
    e = pos_err[win]
    tm = t_min[win]
    print('\n── Check 5: error shape 0→spike (ramp vs step) ' + '─' * 14)
    if len(e) < 3:
        print("   spike too early to characterize shape.")
        return {'t_min': tm, 'err': e}
    total_rise = float(e[-1] - e[0])
    jumps = np.diff(e)
    max_jump = float(np.max(jumps)) if len(jumps) else 0.0
    frac_increasing = float(np.mean(jumps > 0)) if len(jumps) else 0.0
    jump_ratio = (max_jump / total_rise) if total_rise > 1e-6 else float('nan')
    print(f"   Window 0→{(spike_t - t[0]) / 60.0:.1f} min, {len(e)} samples")
    print(f"   Total error rise          : {total_rise:8.1f} m")
    print(f"   Largest single-sample jump: {max_jump:8.1f} m  "
          f"({100 * jump_ratio:.1f}% of the rise)" if not math.isnan(jump_ratio)
          else f"   Largest single-sample jump: {max_jump:8.1f} m")
    print(f"   Fraction of samples increasing: {100 * frac_increasing:.0f}%")
    if not math.isnan(jump_ratio) and jump_ratio > 0.5:
        print("   → STEP: one sample dominates the rise → bad-data ingestion (H3).")
    elif frac_increasing > 0.6:
        print("   → RAMP: gradual monotone growth → dead-reckoning lockout (H1+H2).")
    else:
        print("   → mixed shape; inspect panel 5 directly.")
    return {'t_min': tm, 'err': e}


# ── Figure ───────────────────────────────────────────────────────────────────

def make_figure(outpath: Path, ev: dict, c1: dict, c2: dict, c3: dict,
                c5: dict, pos_err: np.ndarray, spike_t: float) -> None:
    t = ev['t']
    t_min = (t - t[0]) / 60.0
    spike_min = (spike_t - t[0]) / 60.0
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), dpi=150)
    ax1, ax2, ax3, ax4, ax5, ax6 = axes.flat

    def _spike(ax):
        ax.axvline(spike_min, color=C_ERR, ls='--', lw=0.9, alpha=0.8,
                   label=f'spike @ {spike_min:.1f} min')

    # 1 — detrended yaw error
    ax1.plot(c1['t_min'], c1['detr_deg'], color=C_COV, lw=0.5)
    ax1.plot(c1['t_min'], c1['slope_all'] * c1['t_min'], color='k', ls=':',
             lw=1.0, label=f"trend {c1['slope_all']:+.2f} °/min")
    _spike(ax1)
    ax1.set_title('1 — Detrended yaw error (EKF tracking error, frame offset removed)')
    ax1.set_xlabel('Time (min)'); ax1.set_ylabel('Yaw error (°)')
    ax1.legend(fontsize=8); ax1.grid(ls='--', lw=0.35, alpha=0.55)

    # 2 — gyro-integrated yaw vs GT yaw change
    ax2.plot(c1['t_i_min'], np.degrees(c1['gyro_yaw']), color=C_GYRO, lw=0.7,
             label='gyro-integrated Δyaw')
    gt_unw = c1['gt_yaw_unwrap']
    ax2.plot(t_min, np.degrees(gt_unw - gt_unw[0]), color=C_GT, lw=0.7,
             label='GT Δyaw')
    ax2.set_title(f"2 — Gyro vs GT cumulative yaw  "
                  f"(implied bias {c1['bias_rate_deg_hr']:+.0f} °/hr)")
    ax2.set_xlabel('Time (min)'); ax2.set_ylabel('Cumulative Δyaw (°)')
    ax2.legend(fontsize=8); ax2.grid(ls='--', lw=0.35, alpha=0.55)

    # 3 — early GPS track shape
    sc = ax3.scatter(c3['e'], c3['n'], c=c3['rel_min'], cmap='viridis', s=10)
    ax3.scatter(c3['e'][c3['high']], c3['n'][c3['high']], facecolors='none',
                edgecolors=C_ERR, s=40, linewidths=1.0,
                label='>1.6 m/s fix')
    ax3.plot(c3['e'][0], c3['n'][0], 'k*', ms=12, label='first fix')
    fig.colorbar(sc, ax=ax3, label='min from start')
    ax3.set_title('3 — Early GPS track, first 3 min (mode≥2, local ENU)')
    ax3.set_xlabel('East (m)'); ax3.set_ylabel('North (m)')
    ax3.axis('equal'); ax3.legend(fontsize=8); ax3.grid(ls='--', lw=0.35, alpha=0.55)

    # 4 — σ_x and EKF−GPS disagreement, full session
    if 'sigma_x' in c2:
        ax4.semilogy(t_min, np.clip(c2['sigma_x'], 1e-2, None), color=C_COV,
                     lw=0.6, label='σ_x (m)')
    if 'disagree' in c2:
        ax4.semilogy(t_min, np.clip(c2['disagree'], 1e-2, None), color=C_EKF,
                     lw=0.5, alpha=0.8, label='|EKF − GPS| (m)')
    _spike(ax4)
    ax4.set_title('4 — Filter uncertainty σ_x and EKF−GPS disagreement (H2)')
    ax4.set_xlabel('Time (min)'); ax4.set_ylabel('metres (log)')
    ax4.legend(fontsize=8); ax4.grid(ls='--', lw=0.35, alpha=0.55)

    # 5 — position error zoom into the spike
    ax5.plot(c5['t_min'], c5['err'], color=C_ERR, lw=0.8)
    _spike(ax5)
    ax5.set_title('5 — Position error 0→spike (ramp = H1+H2, step = H3)')
    ax5.set_xlabel('Time (min)'); ax5.set_ylabel('Position error (m)')
    ax5.grid(ls='--', lw=0.35, alpha=0.55)

    # 6 — position error full session (robust-aligned)
    ax6.plot(t_min, pos_err, color=C_ERR, lw=0.5)
    _spike(ax6)
    ax6.set_title('6 — Position error, full session (robust SE(2)-aligned)')
    ax6.set_xlabel('Time (min)'); ax6.set_ylabel('Position error (m)')
    ax6.legend(fontsize=8); ax6.grid(ls='--', lw=0.35, alpha=0.55)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved figure: {outpath}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', default='docs/figures/evaluation_gyro_only_baseline.csv',
                        help='Path to an archived evaluation CSV from the '
                             'gyro-only configuration (no absolute yaw anchor)')
    parser.add_argument('--session', default='data/2012-01-08',
                        help='NCLT session dir (needs sensor_data/ms25.csv, gps_rtk.csv)')
    parser.add_argument('--outdir', default='docs/figures',
                        help='Output directory for the analysis figure')
    args = parser.parse_args()

    csv_path = Path(args.csv)
    sensor_dir = Path(args.session) / 'sensor_data'
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.", file=sys.stderr)
        sys.exit(1)
    if not (sensor_dir / 'ms25.csv').exists():
        print(f"ERROR: {sensor_dir / 'ms25.csv'} not found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {csv_path} ...")
    ev = load_eval(csv_path)
    n = len(ev['t'])
    dur = float(ev['t'][-1] - ev['t'][0])
    print(f"  {n:,d} rows, {dur:.1f} s ({dur/60:.1f} min)")

    # Robust alignment (transform on inliers, applied to all) → trustworthy
    # rotation and a position-error trace not contaminated by the divergence.
    aligned, theta, _, inliers = align_se2_robust(ev['ekf_xy'], ev['gt_xy'])
    theta_full, _, _ = se2_umeyama(ev['ekf_xy'], ev['gt_xy'])
    pos_err = np.linalg.norm(aligned - ev['gt_xy'], axis=1)
    print(f"  Robust SE(2): rotation={math.degrees(theta):.2f}°, "
          f"inliers={int(inliers.sum()):,d}/{n:,d}; "
          f"full-fit rotation={math.degrees(theta_full):.2f}°")

    # The dominant spike anchors checks 2 and 5.
    i_spike = int(np.argmax(pos_err))
    spike_t = float(ev['t'][i_spike])
    print(f"  Dominant spike: {pos_err[i_spike]:.1f} m at "
          f"t={(spike_t - ev['t'][0]) / 60.0:.1f} min")

    t0_s = float(ev['t'][0])
    theta0 = check4_theta0(ev, theta)
    c1 = check1_yaw_drift(ev, sensor_dir)
    c2 = check2_gate_lockout(ev, spike_t)
    c3 = check3_early_gps(sensor_dir, t0_s)
    c5 = check5_error_shape(ev, pos_err, spike_t)

    make_figure(outdir / 'fig6_heading_failure_analysis.png', ev, c1, c2, c3, c5,
                pos_err, spike_t)

    print('\n' + '=' * 60)
    print('  Summary — report these to decide H1 / H2 / H3:')
    print('=' * 60)
    print(f"  • implied gyro bias rate  : {c1['bias_rate_deg_hr']:+.1f} °/hr   (H1)")
    if 'sigma_x' in c2:
        print(f"  • peak σ_x                : {np.max(c2['sigma_x']):.1f} m       (H2)")
    print(f"  • early-GPS >1.6 m/s fixes: {int(c3['high'].sum())}            (H3)")
    print(f"  • spike error shape       : see check 5 verdict above")
    print('=' * 60)
    print('\nDone.')


if __name__ == '__main__':
    main()
