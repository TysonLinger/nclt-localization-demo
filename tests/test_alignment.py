"""
Unit tests for nclt_tools.alignment — SE(2) Umeyama trajectory alignment.

The evaluation previously used translation-only alignment, which conflates
a frame rotation with filter error (fake error grows with distance from the
origin). These tests verify the rigid-fit recovers known transforms exactly
and behaves on edge cases.
"""

import math

import numpy as np
import pytest

from nclt_tools.alignment import (
    align_se2,
    align_se2_robust,
    apply_se2,
    se2_umeyama,
    se2_umeyama_robust,
)


def _loop_trajectory(n=200):
    """A non-degenerate closed loop (not a line, not a circle centered at 0)."""
    t = np.linspace(0, 2 * math.pi, n)
    x = 100 * np.cos(t) + 20 * np.sin(3 * t) + 50
    y = 60 * np.sin(t) + 10 * np.cos(2 * t) - 30
    return np.column_stack([x, y])


def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


class TestSe2Umeyama:
    @pytest.mark.parametrize('theta_true', [0.0, 0.13, -math.radians(7.2),
                                            math.radians(120), -3.0])
    def test_recovers_known_transform(self, theta_true):
        gt = _loop_trajectory()
        t_true = np.array([12.3, -45.6])
        # src is gt moved into a rotated/translated frame: gt = R src + t
        src = (gt - t_true) @ _rot(theta_true)  # inverse: R^T (gt - t)
        theta, R, t = se2_umeyama(src, gt)
        assert theta == pytest.approx(theta_true, abs=1e-9)
        assert np.allclose(R @ src.T + t[:, None], gt.T, atol=1e-6)

    def test_identity(self):
        gt = _loop_trajectory()
        theta, _, t = se2_umeyama(gt, gt)
        assert theta == pytest.approx(0.0, abs=1e-12)
        assert t == pytest.approx([0.0, 0.0], abs=1e-9)

    def test_alignment_beats_translation_only_under_rotation(self):
        # A 7° frame rotation (the magnetic declination scenario): SE(2)
        # alignment must reduce the residual to ~0 where translation-only
        # leaves tens of meters at the far end of a campus-scale loop.
        gt = _loop_trajectory()
        theta_true = math.radians(7.0)
        # Row-vector form: gt @ _rot(θ) applies R(θ)ᵀ, i.e. src = R(−θ)·gt,
        # so the fit must recover +θ to map src back onto gt.
        src = gt @ _rot(theta_true)

        aligned, theta, _ = align_se2(src, gt)
        rmse_se2 = float(np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1))))

        trans_only = src + (gt[0] - src[0])
        rmse_trans = float(np.sqrt(np.mean(np.sum((trans_only - gt) ** 2, axis=1))))

        assert rmse_se2 < 1e-6
        assert rmse_trans > 5.0  # translation-only manufactures large error
        assert theta == pytest.approx(theta_true, abs=1e-9)

    def test_robust_to_noise(self):
        rng = np.random.default_rng(42)
        gt = _loop_trajectory(500)
        theta_true = 0.4
        src = (gt - np.array([5.0, 8.0])) @ _rot(theta_true)
        src_noisy = src + rng.normal(0, 0.5, src.shape)
        theta, _, _ = se2_umeyama(src_noisy, gt)
        assert theta == pytest.approx(theta_true, abs=0.01)

    def test_rejects_too_few_points(self):
        with pytest.raises(ValueError):
            se2_umeyama(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError):
            se2_umeyama(np.zeros((3, 2)), np.zeros((4, 2)))


class TestSe2UmeyamaRobust:
    def test_recovers_transform_despite_divergence(self):
        # A clean rotated/translated loop, then a contiguous block of samples
        # is corrupted by a large divergence (the EKF excursion scenario).
        # The robust fit should ignore the corrupted block and recover the
        # true transform, where the plain fit is dragged off.
        gt = _loop_trajectory(400)
        theta_true = math.radians(35.0)
        t_true = np.array([10.0, -20.0])
        src = (gt - t_true) @ _rot(theta_true)

        src_corrupt = src.copy()
        src_corrupt[50:90] += np.array([500.0, -400.0])  # 10% gross outliers

        theta_r, R_r, t_r, inliers = se2_umeyama_robust(src_corrupt, gt)
        theta_full, _, _ = se2_umeyama(src_corrupt, gt)

        # Robust recovers the truth; plain fit is contaminated.
        assert theta_r == pytest.approx(theta_true, abs=1e-3)
        assert abs(theta_full - theta_true) > math.radians(2.0)
        # The whole corrupted block is flagged as outliers; the clean parts are
        # overwhelmingly kept (hard MAD trimming may shed a few boundary points
        # once the refit residuals collapse, which is fine).
        assert not inliers[50:90].any()
        assert inliers[:50].mean() > 0.9
        assert inliers[90:].mean() > 0.9

    def test_aligned_error_exposes_divergence(self):
        # align_se2_robust applies the inlier transform to ALL points, so the
        # outlier block still shows large residual (divergence is not hidden).
        gt = _loop_trajectory(300)
        src = gt.copy()
        src[100:140] += np.array([250.0, 250.0])

        aligned, theta, t, inliers = align_se2_robust(src, gt)
        resid = np.linalg.norm(aligned - gt, axis=1)
        assert resid[100:140].min() > 100.0   # divergence still visible
        assert resid[inliers].max() < 1e-6     # clean part aligns exactly

    def test_clean_data_matches_plain_fit(self):
        # With no outliers, robust and plain fits agree.
        gt = _loop_trajectory(200)
        theta_true = math.radians(12.0)
        src = (gt - np.array([3.0, 4.0])) @ _rot(theta_true)
        theta_r, _, _, inliers = se2_umeyama_robust(src, gt)
        assert theta_r == pytest.approx(theta_true, abs=1e-6)
        assert inliers.all()

    def test_refuses_to_over_trim(self):
        # min_inlier_frac guards against shrinking below half the data even if
        # residuals are spread; the fit should still be returned.
        rng = np.random.default_rng(0)
        gt = _loop_trajectory(200)
        src = gt + rng.normal(0, 2.0, gt.shape)
        _, _, _, inliers = se2_umeyama_robust(src, gt, min_inlier_frac=0.5)
        assert inliers.sum() >= 100


class TestApplySe2:
    def test_round_trip(self):
        xy = _loop_trajectory(50)
        theta = 1.1
        R = _rot(theta)
        t = np.array([3.0, -7.0])
        moved = apply_se2(xy, R, t)
        back = apply_se2(moved, R.T, -(R.T @ t))
        assert np.allclose(back, xy, atol=1e-9)
