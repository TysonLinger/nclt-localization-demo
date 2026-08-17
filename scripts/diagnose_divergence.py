"""
diagnose_divergence.py — Pinpoint EKF divergence events and correlate with GPS data.

Usage (host, needs numpy + matplotlib):
    python scripts/diagnose_divergence.py \\
        [--csv docs/figures/evaluation.csv] \\
        [--gps-csv data/2012-01-08/sensor_data/gps_rtk.csv] \\
        [--outdir docs/figures] \\
        [--top-n 3]

Usage (Docker):
    docker exec -it <container> bash -c "
      cd /workspace &&
      python scripts/diagnose_divergence.py \\
        --csv /figures/evaluation.csv \\
        --gps-csv /data/2012-01-08/sensor_data/gps_rtk.csv \\
        --outdir /figures
    "

Output:
    - Console summary: spike timestamps, GPS mode at those times, dropout/reacquisition events
    - docs/figures/fig4_divergence_diagnosis.png — 5-panel time-series diagnostic

Panels:
    1. EKF x (aligned) vs GT x — shows divergence in East component
    2. EKF y (aligned) vs GT y — shows divergence in North component
    3. Position error vs time — spike magnitude and timing
    4. GPS fix mode vs time — 0=no update, 1=no fix, 2=lat/lon valid, 3=alt valid
    5. EKF yaw vs GT yaw — heading drift during dead-reckoning stretches
    6. EKF body velocity (if logged) — vy growth = unobserved lateral state
    7. EKF covariance (if available) — filter uncertainty; spikes here = GPS gaps

Alignment is a least-squares SE(2) fit (rotation + translation): the odom
frame's orientation is arbitrary relative to the map frame, so the recovered
rotation is reported rather than silently folded into position error.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import matplotlib.patches as mpatches

# Allow running from the repo root without installing nclt_tools
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'nclt_tools'))
from nclt_tools.alignment import align_se2_robust, se2_umeyama  # noqa: E402

# ── Colour palette ─────────────────────────────────────────────────────────────
C_EKF    = '#2166ac'   # blue
C_GT     = '#1a9850'   # green
C_ERR    = '#d73027'   # red
C_GPS_OK = '#4dac26'   # green ticks (mode >= 2)
C_GPS_NO = '#d01c8b'   # magenta ticks (mode < 2)
C_HDG_EKF = '#762a83'  # purple
C_HDG_GT  = '#e66101'  # orange
C_SPIKE  = '#d73027'   # red vertical line
C_COV_X  = '#e41a1c'   # red (position x variance)
C_COV_Y  = '#377eb8'   # blue (position y variance)
C_COV_YAW = '#4daf4a'  # green (yaw variance)


# ── Data loading ────────────────────────────────────────────────────────────────

def load_evaluation_csv(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size == 0:
        print(f"ERROR: {path} is empty.", file=sys.stderr)
        sys.exit(1)
    # If only one row, wrap in array so indexing works
    if data.ndim == 0:
        data = data.reshape(1)
    return data


def load_gps_csv_all_rows(path: Path) -> tuple:
    """
    Load ALL rows from gps_rtk.csv (including mode 0 and 1).
    Columns: utime, mode, sats, lat_rad, lon_rad, alt, track, speed
    Returns (t_sec, mode, lat_deg, lon_deg).
    """
    raw = np.genfromtxt(path, delimiter=',')
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]
    t_sec   = raw[:, 0] / 1e6
    mode    = raw[:, 1].astype(int)
    lat_deg = np.degrees(raw[:, 3])
    lon_deg = np.degrees(raw[:, 4])
    return t_sec, mode, lat_deg, lon_deg


# ── Alignment ──────────────────────────────────────────────────────────────────

def align_ekf_to_gt(ekf_xy: np.ndarray, gt_xy: np.ndarray) -> tuple:
    """
    Robust SE(2) alignment (rotation + translation, no scale; inlier refit).
    The odom frame's orientation is arbitrary relative to the map frame, so a
    translation-only alignment manufactures position error proportional to
    distance from the origin. A non-robust fit is also dragged by a single
    large divergence event, so the transform is fit on inliers and applied to
    all samples. Returns (aligned_xy, theta_rad, translation, inlier_mask).
    """
    return align_se2_robust(ekf_xy, gt_xy)


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    return (angles + math.pi) % (2 * math.pi) - math.pi


# ── Spike analysis ─────────────────────────────────────────────────────────────

def find_top_spikes(pos_err: np.ndarray, timestamps: np.ndarray, n: int = 3,
                    min_separation_sec: float = 60.0) -> list:
    """
    Return list of (timestamp, error_m, index) for the top-n DISTINCT error
    spikes — peaks at least ``min_separation_sec`` apart.

    A naive top-n by magnitude reports the same divergence event several times
    (adjacent samples of one peak). Here peaks are selected greedily from
    largest error downward, skipping any candidate within min_separation_sec
    of an already-selected peak, so each returned spike is a separate event.
    """
    order = np.argsort(pos_err)[::-1]
    chosen: list = []
    for i in order:
        ts = float(timestamps[i])
        if all(abs(ts - c_ts) > min_separation_sec for c_ts, _, _ in chosen):
            chosen.append((ts, float(pos_err[i]), int(i)))
            if len(chosen) >= n:
                break
    return chosen


def gps_events_near_time(t_sec: float, gps_t: np.ndarray, gps_mode: np.ndarray,
                          window_sec: float = 60.0) -> list:
    """
    Return GPS events within ±window_sec of t_sec, focusing on mode transitions.
    Returns list of (gps_t, mode, note) dicts sorted by time.
    """
    mask = np.abs(gps_t - t_sec) <= window_sec
    if not np.any(mask):
        return []

    indices = np.where(mask)[0]
    events = []
    for i in indices:
        prev_mode = gps_mode[i - 1] if i > 0 else gps_mode[i]
        curr_mode = gps_mode[i]
        if prev_mode != curr_mode:
            if curr_mode < 2 and prev_mode >= 2:
                note = "DROPOUT (mode drop)"
            elif curr_mode >= 2 and prev_mode < 2:
                note = "REACQUIRE (mode restore)"
            else:
                note = f"mode change {prev_mode}→{curr_mode}"
        else:
            note = f"mode={curr_mode}"
        events.append({
            't': float(gps_t[i]),
            'mode': int(curr_mode),
            'note': note,
            'rel_sec': float(gps_t[i] - t_sec),
        })
    return sorted(events, key=lambda e: e['t'])


def find_all_dropout_events(gps_t: np.ndarray, gps_mode: np.ndarray) -> list:
    """Find all GPS dropout start/end pairs (mode >= 2 → mode < 2 and back)."""
    events = []
    in_dropout = False
    dropout_start = None

    for i in range(1, len(gps_mode)):
        was_valid = gps_mode[i - 1] >= 2
        is_valid  = gps_mode[i] >= 2

        if was_valid and not is_valid:
            in_dropout = True
            dropout_start = gps_t[i]
        elif not was_valid and is_valid and in_dropout and dropout_start is not None:
            in_dropout = False
            duration = gps_t[i] - dropout_start
            events.append({
                't_start': float(dropout_start),
                't_end':   float(gps_t[i]),
                'duration_sec': float(duration),
            })
            dropout_start = None

    return events


# ── Console report ─────────────────────────────────────────────────────────────

def print_report(spikes: list, all_dropouts: list, gps_t: np.ndarray,
                 gps_mode: np.ndarray, t0_sec: float) -> None:
    sep = '=' * 60
    print()
    print(sep)
    print('  EKF Divergence Diagnosis Report')
    print(sep)

    print(f"\n  Session start (UNIX): {t0_sec:.3f} s")

    print(f"\n  Top-{len(spikes)} position error spikes:")
    for rank, (ts, err, idx) in enumerate(spikes, 1):
        rel_min = (ts - t0_sec) / 60.0
        print(f"    #{rank}  t = {ts:.3f} s  ({rel_min:.1f} min from start)   "
              f"error = {err:.1f} m   sample_idx = {idx}")

    print(f"\n  GPS dropout/reacquisition events ({len(all_dropouts)} total):")
    if all_dropouts:
        for ev in all_dropouts:
            rel_min = (ev['t_start'] - t0_sec) / 60.0
            print(f"    t_start = {ev['t_start']:.3f} s  ({rel_min:.1f} min)  "
                  f"duration = {ev['duration_sec']:.1f} s  "
                  f"t_end = {ev['t_end']:.3f} s")
    else:
        print("    (none detected)")

    print()
    for rank, (ts, err, idx) in enumerate(spikes, 1):
        rel_min = (ts - t0_sec) / 60.0
        print(f"  GPS events within ±60 s of spike #{rank} "
              f"(t={rel_min:.1f} min, err={err:.0f} m):")
        if gps_t is None or gps_mode is None:
            print("    (no GPS CSV loaded — re-run with --gps-csv to see dropout correlation)")
            continue
        nearby = gps_events_near_time(ts, gps_t, gps_mode, window_sec=60.0)
        if nearby:
            shown = set()
            for ev in nearby:
                if ev['note'] not in shown or 'mode=' not in ev['note']:
                    shown.add(ev['note'])
                    print(f"    {ev['rel_sec']:+7.1f} s  {ev['note']}")
        else:
            print("    (no GPS data in window)")
    print(sep)
    print()


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_diagnosis(timestamps: np.ndarray, ekf_xy_aligned: np.ndarray,
                   gt_xy: np.ndarray, pos_err: np.ndarray,
                   ekf_yaw: np.ndarray, gt_yaw: np.ndarray,
                   gps_t: np.ndarray | None, gps_mode: np.ndarray | None,
                   spikes: list, outpath: Path,
                   cov_x: np.ndarray | None = None,
                   cov_y: np.ndarray | None = None,
                   cov_yaw: np.ndarray | None = None,
                   ekf_vx: np.ndarray | None = None,
                   ekf_vy: np.ndarray | None = None) -> None:
    """
    Multi-panel diagnostic figure:
      1. EKF x vs GT x (East component)
      2. EKF y vs GT y (North component)
      3. Position error
      4. GPS mode (all rows — shows dropouts as dips to 0/1)
      5. EKF yaw vs GT yaw (yaw already rotated into the map frame)
      6. EKF body velocity (if available — vy growth = unobserved lateral state)
      7. EKF covariance (if available — shows filter uncertainty over time)
    """
    t0 = float(timestamps[0])
    t_min = (timestamps - t0) / 60.0

    has_gps = gps_t is not None
    has_cov = cov_x is not None and cov_y is not None
    has_vel = ekf_vx is not None and ekf_vy is not None
    n_panels = 4 + int(has_gps) + int(has_cov) + int(has_vel)
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 3.0 * n_panels),
                              sharex=True, dpi=150)

    # Assign panels dynamically
    panel_idx = 0
    ax_x = axes[panel_idx]; panel_idx += 1
    ax_y = axes[panel_idx]; panel_idx += 1
    ax_err = axes[panel_idx]; panel_idx += 1
    ax_gps = None
    if has_gps:
        ax_gps = axes[panel_idx]; panel_idx += 1
    ax_yaw = axes[panel_idx]; panel_idx += 1
    ax_vel = None
    if has_vel:
        ax_vel = axes[panel_idx]; panel_idx += 1
    ax_cov = None
    if has_cov:
        ax_cov = axes[panel_idx]; panel_idx += 1

    # ── Spike vertical lines ──────────────────────────────────────────────────
    spike_times_min = [(ts - t0) / 60.0 for ts, _, _ in spikes]

    def _draw_spikes(ax):
        for i, st in enumerate(spike_times_min):
            ax.axvline(st, color=C_SPIKE, linewidth=0.9,
                       linestyle='--', alpha=0.8,
                       label=f'spike #{i+1} ({spikes[i][1]:.0f} m)' if i == 0 else None)

    # ── Panel 1: EKF x vs GT x ───────────────────────────────────────────────
    ax_x.plot(t_min, gt_xy[:, 0], color=C_GT, linewidth=0.8, label='GT x (East)', zorder=2)
    ax_x.plot(t_min, ekf_xy_aligned[:, 0], color=C_EKF, linewidth=0.7,
              alpha=0.85, label='EKF x (aligned)', zorder=3)
    _draw_spikes(ax_x)
    ax_x.set_ylabel('East (m)')
    ax_x.legend(loc='upper right', fontsize=8)
    ax_x.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)
    ax_x.set_title('EKF Divergence Diagnosis — NCLT 2012-01-08', fontsize=11)

    # ── Panel 2: EKF y vs GT y ───────────────────────────────────────────────
    ax_y.plot(t_min, gt_xy[:, 1], color=C_GT, linewidth=0.8, label='GT y (North)', zorder=2)
    ax_y.plot(t_min, ekf_xy_aligned[:, 1], color=C_EKF, linewidth=0.7,
              alpha=0.85, label='EKF y (aligned)', zorder=3)
    _draw_spikes(ax_y)
    ax_y.set_ylabel('North (m)')
    ax_y.legend(loc='upper right', fontsize=8)
    ax_y.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Panel 3: Position error ───────────────────────────────────────────────
    ax_err.plot(t_min, pos_err, color=C_ERR, linewidth=0.7, label='Position error (m)')
    rmse = float(np.sqrt(np.mean(pos_err ** 2)))
    ax_err.axhline(rmse, color='black', linewidth=0.8, linestyle=':',
                   label=f'RMSE = {rmse:.1f} m')
    _draw_spikes(ax_err)
    ax_err.set_ylabel('Position error (m)')
    ax_err.legend(loc='upper right', fontsize=8)
    ax_err.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Panel 4: GPS mode (all rows) ─────────────────────────────────────────
    if ax_gps is not None and gps_t is not None and gps_mode is not None:
        gps_t_min = (gps_t - t0) / 60.0
        # Clip to evaluation window for visual clarity
        mask = (gps_t_min >= t_min[0]) & (gps_t_min <= t_min[-1])
        gps_t_plot = gps_t_min[mask]
        gps_mode_plot = gps_mode[mask]

        # Color by mode: green = valid (>=2), magenta = invalid (<2)
        valid_mask   = gps_mode_plot >= 2
        invalid_mask = ~valid_mask

        ax_gps.scatter(gps_t_plot[valid_mask], gps_mode_plot[valid_mask],
                       s=4, color=C_GPS_OK, alpha=0.7, linewidths=0,
                       label='mode ≥ 2 (valid fix)', zorder=3)
        ax_gps.scatter(gps_t_plot[invalid_mask], gps_mode_plot[invalid_mask],
                       s=8, color=C_GPS_NO, alpha=0.9, marker='x', linewidths=0.8,
                       label='mode < 2 (no fix)', zorder=4)

        # Add horizontal reference lines
        ax_gps.axhline(2, color='gray', linewidth=0.5, linestyle=':', alpha=0.6)
        ax_gps.set_ylim(-0.3, 3.8)
        ax_gps.set_yticks([0, 1, 2, 3])
        ax_gps.set_yticklabels(['0\n(no update)', '1\n(no fix)', '2\n(2D fix)', '3\n(3D fix)'],
                                fontsize=7)
        _draw_spikes(ax_gps)
        ax_gps.set_ylabel('GPS mode', fontsize=9)
        ax_gps.legend(loc='upper right', fontsize=8)
        ax_gps.grid(True, axis='x', linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Panel 5: Yaw (EKF vs GT) ──────────────────────────────────────────────
    ekf_yaw_deg = np.degrees(wrap_to_pi(ekf_yaw))
    gt_yaw_deg  = np.degrees(wrap_to_pi(gt_yaw))
    ax_yaw.plot(t_min, gt_yaw_deg,  color=C_HDG_GT,  linewidth=0.8, label='GT yaw',  zorder=2)
    ax_yaw.plot(t_min, ekf_yaw_deg, color=C_HDG_EKF, linewidth=0.7,
                alpha=0.85, label='EKF yaw', zorder=3)
    _draw_spikes(ax_yaw)
    ax_yaw.set_ylabel('Yaw (°)')
    ax_yaw.set_xlabel('Time (minutes)')
    ax_yaw.legend(loc='upper right', fontsize=8)
    ax_yaw.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Panel: EKF body velocity (if available) ──────────────────────────────
    if ax_vel is not None and ekf_vx is not None and ekf_vy is not None:
        ax_vel.plot(t_min, ekf_vx, color=C_EKF, linewidth=0.7,
                    label='EKF vx (forward)', alpha=0.9)
        ax_vel.plot(t_min, ekf_vy, color=C_ERR, linewidth=0.7,
                    label='EKF vy (lateral — should be ~0)', alpha=0.9)
        ax_vel.axhline(1.6, color='gray', linewidth=0.6, linestyle=':',
                       label='platform max speed (±1.6 m/s)')
        ax_vel.axhline(-1.6, color='gray', linewidth=0.6, linestyle=':')
        _draw_spikes(ax_vel)
        ax_vel.set_ylabel('Velocity (m/s)')
        ax_vel.legend(loc='upper right', fontsize=8)
        ax_vel.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Panel: EKF covariance (if available) ─────────────────────────────────
    if ax_cov is not None and cov_x is not None and cov_y is not None:
        # Plot position std dev (sqrt of variance) on log scale
        std_x = np.sqrt(np.clip(cov_x, 1e-12, None))
        std_y = np.sqrt(np.clip(cov_y, 1e-12, None))
        ax_cov.semilogy(t_min, std_x, color=C_COV_X, linewidth=0.7,
                        label='σ_x (East)', alpha=0.9)
        ax_cov.semilogy(t_min, std_y, color=C_COV_Y, linewidth=0.7,
                        label='σ_y (North)', alpha=0.9)
        if cov_yaw is not None:
            std_yaw_deg = np.degrees(np.sqrt(np.clip(cov_yaw, 1e-12, None)))
            ax_cov_yaw = ax_cov.twinx()
            ax_cov_yaw.semilogy(t_min, std_yaw_deg, color=C_COV_YAW,
                                linewidth=0.7, label='σ_yaw', alpha=0.9)
            ax_cov_yaw.set_ylabel('Yaw std (°)', fontsize=8, color=C_COV_YAW)
            ax_cov_yaw.tick_params(axis='y', labelcolor=C_COV_YAW, labelsize=7)
            # Combine legends
            lines1, labels1 = ax_cov.get_legend_handles_labels()
            lines2, labels2 = ax_cov_yaw.get_legend_handles_labels()
            ax_cov.legend(lines1 + lines2, labels1 + labels2,
                          loc='upper right', fontsize=8)
        else:
            ax_cov.legend(loc='upper right', fontsize=8)
        _draw_spikes(ax_cov)
        ax_cov.set_ylabel('Position std (m)', fontsize=9)
        ax_cov.set_xlabel('Time (minutes)')
        ax_cov.grid(True, linestyle='--', linewidth=0.35, alpha=0.55)

    # ── Minor ticks and layout ────────────────────────────────────────────────
    for ax in axes:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        # AutoMinorLocator doesn't work on log scales; skip for those axes
        if ax.get_yscale() != 'log':
            ax.yaxis.set_minor_locator(AutoMinorLocator())

    fig.tight_layout(h_pad=0.5)
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--csv', default='docs/figures/evaluation.csv',
                        help='Path to evaluation.csv')
    parser.add_argument('--gps-csv', default=None,
                        help='Path to gps_rtk.csv (all rows, including mode 0/1)')
    parser.add_argument('--outdir', default='docs/figures',
                        help='Output directory for figures')
    parser.add_argument('--top-n', type=int, default=3,
                        help='Number of top spikes to annotate (default: 3)')
    args = parser.parse_args()

    csv_path = Path(args.csv)
    outdir   = Path(args.outdir)

    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.", file=sys.stderr)
        sys.exit(1)

    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {csv_path} ...")
    data = load_evaluation_csv(csv_path)

    timestamps = data['timestamp'].astype(float)
    ekf_xy     = np.column_stack([data['ekf_x'], data['ekf_y']]).astype(float)
    gt_xy      = np.column_stack([data['gt_x'],  data['gt_y']]).astype(float)
    ekf_yaw    = data['ekf_yaw'].astype(float)
    gt_yaw     = data['gt_yaw'].astype(float)

    t0 = float(timestamps[0])
    duration_sec = float(timestamps[-1] - t0)
    print(f"  {len(timestamps):,d} rows, {duration_sec:.1f} s ({duration_sec/60:.1f} min)")

    # Load covariance columns if present (added in Phase 3c)
    cov_x, cov_y, cov_yaw = None, None, None
    if 'cov_x' in data.dtype.names and 'cov_y' in data.dtype.names:
        cov_x = data['cov_x'].astype(float)
        cov_y = data['cov_y'].astype(float)
        print(f"  Covariance data: available (max σ_x={np.sqrt(np.max(cov_x)):.1f} m, "
              f"max σ_y={np.sqrt(np.max(cov_y)):.1f} m)")
        if 'cov_yaw' in data.dtype.names:
            cov_yaw = data['cov_yaw'].astype(float)
    else:
        print("  Covariance data: not available (re-run pipeline to capture)")

    ekf_xy_aligned, theta, offset, inliers = align_ekf_to_gt(ekf_xy, gt_xy)
    n_inliers = int(np.count_nonzero(inliers))
    theta_full, _, _ = se2_umeyama(ekf_xy, gt_xy)
    print(f"  Robust SE(2) alignment: rotation={math.degrees(theta):.2f}°, "
          f"translation=({offset[0]:.2f}, {offset[1]:.2f}) m, "
          f"inliers={n_inliers:,d}/{len(timestamps):,d}")
    print(f"  (non-robust full-fit rotation for comparison: "
          f"{math.degrees(theta_full):.2f}°)")
    # The recovered frame rotation applies to yaw too
    ekf_yaw = ekf_yaw + theta

    # EKF twist columns (added in the diagnostic fixes) — vy growth is the
    # signature of an unobserved lateral velocity state
    ekf_vx, ekf_vy = None, None
    if 'ekf_vx' in data.dtype.names and 'ekf_vy' in data.dtype.names:
        ekf_vx = data['ekf_vx'].astype(float)
        ekf_vy = data['ekf_vy'].astype(float)
        finite_vy = ekf_vy[~np.isnan(ekf_vy)]
        if len(finite_vy):
            print(f"  EKF twist data: available (max |vy| = {np.max(np.abs(finite_vy)):.2f} m/s)")

    pos_err = np.linalg.norm(ekf_xy_aligned - gt_xy, axis=1)
    spikes = find_top_spikes(pos_err, timestamps, n=args.top_n)

    # Load GPS
    gps_t, gps_mode, gps_lat, gps_lon = None, None, None, None
    all_dropouts = []
    if args.gps_csv:
        gps_csv_path = Path(args.gps_csv)
        if gps_csv_path.exists():
            print(f"Loading GPS data from {gps_csv_path} ...")
            gps_t, gps_mode, gps_lat, gps_lon = load_gps_csv_all_rows(gps_csv_path)
            all_dropouts = find_all_dropout_events(gps_t, gps_mode)
            n_invalid = int(np.sum(gps_mode < 2))
            print(f"  {len(gps_t):,d} GPS rows total, {n_invalid:,d} with mode < 2 "
                  f"(published as bad fixes in bag!)")
        else:
            print(f"  WARNING: GPS CSV not found at {gps_csv_path}")

    print_report(spikes, all_dropouts, gps_t, gps_mode, t0)

    print("Generating figure ...")
    plot_diagnosis(
        timestamps, ekf_xy_aligned, gt_xy, pos_err,
        ekf_yaw, gt_yaw,
        gps_t, gps_mode,
        spikes,
        outdir / 'fig4_divergence_diagnosis.png',
        cov_x=cov_x, cov_y=cov_y, cov_yaw=cov_yaw,
        ekf_vx=ekf_vx, ekf_vy=ekf_vy,
    )

    print("Done.")


if __name__ == '__main__':
    main()
