"""
SE(2) trajectory alignment (Umeyama / Horn, rotation + translation, no scale).

Standard ATE evaluation (Sturm et al., 2012) aligns the estimated trajectory
to ground truth with a least-squares rigid transform before computing errors.
A translation-only alignment is wrong whenever the two frames can be mutually
rotated — here the EKF odom frame's orientation is set by the EKF yaw at
navsat_transform initialization, which is arbitrary relative to the ground
truth map frame. A frame rotation delta shows up under translation-only
alignment as a fake position error growing with distance from the origin.

The recovered rotation angle is itself diagnostic: it measures the odom
frame's orientation offset from true ENU.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def se2_umeyama(
    src_xy: np.ndarray, dst_xy: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Least-squares rigid SE(2) transform mapping src onto dst.

    Minimizes sum ||R @ src_i + t - dst_i||² over rotation R and
    translation t (no scale).

    Args:
        src_xy: (N, 2) source points (e.g. EKF positions, odom frame)
        dst_xy: (N, 2) destination points (e.g. ground truth, map frame)

    Returns:
        (theta, R, t) — rotation angle (rad, CCW), 2x2 rotation matrix,
        and 2-element translation, such that aligned = src @ R.T + t.
    """
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {src.shape} and {dst.shape}")
    if len(src) < 2:
        raise ValueError("Need at least 2 points to estimate rotation")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    # Closed-form 2D rotation: theta = atan2(sum cross, sum dot)
    s_cross = float(np.sum(src_c[:, 0] * dst_c[:, 1] - src_c[:, 1] * dst_c[:, 0]))
    s_dot = float(np.sum(src_c[:, 0] * dst_c[:, 0] + src_c[:, 1] * dst_c[:, 1]))
    theta = math.atan2(s_cross, s_dot)

    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s], [s, c]])
    t = dst_mean - R @ src_mean
    return theta, R, t


def apply_se2(xy: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply an SE(2) transform: returns xy @ R.T + t."""
    return np.asarray(xy, dtype=np.float64) @ np.asarray(R).T + np.asarray(t)


def align_se2(
    src_xy: np.ndarray, dst_xy: np.ndarray
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Convenience: estimate SE(2) and apply it.

    Returns:
        (aligned_src_xy, theta_rad, translation)
    """
    theta, R, t = se2_umeyama(src_xy, dst_xy)
    return apply_se2(src_xy, R, t), theta, t


def se2_umeyama_robust(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    k: float = 3.0,
    max_iter: int = 10,
    min_inlier_frac: float = 0.5,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Outlier-robust SE(2) fit by iterative inlier refit (IRLS-style hard
    reweighting).

    The plain least-squares fit (`se2_umeyama`) minimizes the sum of squared
    residuals, so a single large excursion — e.g. a multi-hundred-metre EKF
    divergence event — drags the whole fit and inflates the reported error on
    the *good* part of the trajectory. This routine fits, flags samples whose
    residual exceeds ``median + k · (1.4826 · MAD)`` as outliers, and refits on
    the survivors, iterating until the inlier set stabilizes.

    The 1.4826 factor scales the median absolute deviation to a Gaussian-
    equivalent standard deviation, so ``k`` is interpretable in sigmas
    (k=3 ≈ a 3σ inlier band).

    Args:
        src_xy: (N, 2) source points (e.g. EKF positions, odom frame)
        dst_xy: (N, 2) destination points (e.g. ground truth, map frame)
        k: inlier band half-width in robust sigmas (default 3.0)
        max_iter: maximum refit iterations (default 10)
        min_inlier_frac: never shrink the inlier set below this fraction of N;
            if a refit would, the previous fit is kept (default 0.5)

    Returns:
        (theta, R, t, inlier_mask) — the transform estimated on the final
        inlier set, plus the boolean (N,) inlier mask. Apply the transform to
        ALL points (inliers and outliers) with ``apply_se2``; error metrics
        then reflect real divergence on the outlier segment instead of hiding
        it in a contaminated fit.
    """
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    n = len(src)
    min_inliers = max(2, int(math.ceil(min_inlier_frac * n)))

    theta, R, t = se2_umeyama(src, dst)
    inliers = np.ones(n, dtype=bool)

    for _ in range(max_iter):
        resid = np.linalg.norm(apply_se2(src, R, t) - dst, axis=1)
        med = float(np.median(resid[inliers]))
        mad = float(np.median(np.abs(resid[inliers] - med)))
        sigma = 1.4826 * mad
        if sigma <= 0.0:
            # Inliers fit essentially perfectly (or are collinear in residual);
            # nothing more to trim.
            break
        new_inliers = resid <= med + k * sigma
        if int(np.count_nonzero(new_inliers)) < min_inliers:
            # Refusing to over-trim; keep the current fit.
            break
        if np.array_equal(new_inliers, inliers):
            break
        inliers = new_inliers
        theta, R, t = se2_umeyama(src[inliers], dst[inliers])

    return theta, R, t, inliers


def align_se2_robust(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    k: float = 3.0,
    max_iter: int = 10,
    min_inlier_frac: float = 0.5,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Convenience: estimate a robust SE(2) (inlier refit) and apply it to ALL
    points.

    Returns:
        (aligned_src_xy, theta_rad, translation, inlier_mask)
    """
    theta, R, t, inliers = se2_umeyama_robust(
        src_xy, dst_xy, k=k, max_iter=max_iter, min_inlier_frac=min_inlier_frac
    )
    return apply_se2(src_xy, R, t), theta, t, inliers
