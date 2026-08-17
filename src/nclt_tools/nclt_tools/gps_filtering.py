"""
GPS fix screening for the NCLT bag converter.

Pure NumPy functions (no ROS dependency) so the screening logic is
unit-testable offline. Three independent mechanisms:

1. Fix-to-fix velocity gate — drops fixes that are physically impossible
   given the platform's maximum speed. Model-free: it compares raw GPS
   positions against each other, never against the EKF's own prediction,
   so it cannot enter the rejection feedback loop that an EKF-side
   Mahalanobis gate can.

2. Mode-scaled covariance — mode-3 (full 3D RTK) fixes get tight nominal
   covariance; mode-2 (lat/lon valid, degraded) fixes are kept but carry a
   large covariance. Degraded accuracy is a covariance problem, not a
   validity problem — dropping mode-2 rows turns "noisier GPS" into
   "no GPS", which starves the filter.

3. Post-gap covariance inflation — after an outage an RTK receiver
   re-converges through a float solution, so the first fixes after a gap
   can be biased while still reporting a valid mode. Inflation decays
   over subsequent fixes.
"""

from __future__ import annotations

import numpy as np

# Mean Earth radius (m) — equirectangular projection is accurate to well
# under 0.1% at campus scale, far below GPS noise.
_EARTH_RADIUS_M = 6_371_000.0


def implied_speeds(
    ts_us: np.ndarray, lat_rad: np.ndarray, lon_rad: np.ndarray
) -> np.ndarray:
    """
    Speed (m/s) implied by consecutive fixes: dist(i-1, i) / dt.

    Element 0 is 0.0 (no predecessor). Non-positive dt yields inf so such
    rows are always flagged by any threshold.
    """
    n = len(ts_us)
    speeds = np.zeros(n)
    if n < 2:
        return speeds
    dt_s = np.diff(ts_us.astype(np.float64)) / 1e6
    lat_mid = 0.5 * (lat_rad[1:] + lat_rad[:-1])
    dx = _EARTH_RADIUS_M * np.diff(lon_rad) * np.cos(lat_mid)
    dy = _EARTH_RADIUS_M * np.diff(lat_rad)
    dist = np.hypot(dx, dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        speeds[1:] = np.where(dt_s > 0, dist / dt_s, np.inf)
    return speeds


def velocity_gate_mask(
    ts_us: np.ndarray,
    lat_rad: np.ndarray,
    lon_rad: np.ndarray,
    max_speed_mps: float = 5.0,
) -> np.ndarray:
    """
    Boolean keep-mask for fixes whose implied speed is physically possible.

    Each fix is compared against the last *accepted* fix, so a single
    outlier does not cascade: the outlier is dropped, and the next good fix
    is compared against the pre-outlier position (over a longer dt, which
    only lowers its implied speed). The first fix is always kept.

    Choosing the threshold: set it well above the receiver's routine
    fix-to-fix jitter band (which should be absorbed by measurement
    covariance, not dropped) and below the gross re-acquisition outlier
    class. For the NCLT RTK receiver, routine jitter implies up to ~13 m/s
    while re-acquisition outliers reach ~95 m/s, so the converter passes
    15 m/s. A threshold inside the jitter band silently discards a large
    fraction of usable fixes — re-creating GPS starvation.
    """
    n = len(ts_us)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep
    last = 0
    for i in range(1, n):
        dt_s = (float(ts_us[i]) - float(ts_us[last])) / 1e6
        if dt_s <= 0:
            keep[i] = False
            continue
        lat_mid = 0.5 * (float(lat_rad[i]) + float(lat_rad[last]))
        dx = _EARTH_RADIUS_M * (float(lon_rad[i]) - float(lon_rad[last])) * np.cos(lat_mid)
        dy = _EARTH_RADIUS_M * (float(lat_rad[i]) - float(lat_rad[last]))
        if np.hypot(dx, dy) / dt_s > max_speed_mps:
            keep[i] = False
        else:
            last = i
    return keep


def mode_covariance(
    mode: np.ndarray,
    cov_mode3: float = 0.04,
    cov_mode2: float = 25.0,
) -> np.ndarray:
    """
    Horizontal position variance (m²) per fix based on RTK mode.

    mode >= 3: full 3D RTK fix       → cov_mode3 (~0.2 m std)
    mode == 2: lat/lon valid, degraded → cov_mode2 (~5 m std)
    """
    return np.where(np.asarray(mode) >= 3, cov_mode3, cov_mode2).astype(np.float64)


def gap_inflated_covariance(
    ts_us: np.ndarray,
    base_cov_h: np.ndarray,
    gap_threshold_s: float = 5.0,
    inflated_h: float = 100.0,
    decay: float = 0.5,
) -> np.ndarray:
    """
    Inflate horizontal covariance for fixes following a gap, decaying back
    toward the per-fix base covariance. The result is elementwise
    max(base, inflation) so a mode-2 base larger than the decayed
    inflation is never reduced.
    """
    cov = np.array(base_cov_h, dtype=np.float64).copy()
    inflation = 0.0
    for i in range(len(cov)):
        if i > 0:
            dt_s = (float(ts_us[i]) - float(ts_us[i - 1])) / 1e6
            if dt_s > gap_threshold_s:
                inflation = inflated_h
        cov[i] = max(cov[i], inflation)
        inflation *= decay
    return cov
