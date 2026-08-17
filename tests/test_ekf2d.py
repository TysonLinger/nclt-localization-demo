"""
Unit tests for nclt_tools.ekf2d — the custom 2D EKF.

All data-free (synthetic trajectories and measurements), like the alignment
and gps_filtering tests, so they run in seconds and validate the filter math
BEFORE any 96-minute replay. The five things that must hold:

* predict integrates the unicycle model correctly (a constant turn traces a
  circle of the right radius),
* the gyro bias is observable through absolute-yaw measurements and converges,
* GPS updates pull toward a fix, gross outliers are gated out, and a sustained
  lockout self-reopens via re-anchor,
* the motion is nonholonomic by construction (no free lateral velocity),
* the covariance stays symmetric positive-definite over a long mixed run.
"""

import math

import numpy as np
import pytest

from nclt_tools.ekf2d import (
    EKF2D,
    IDX_B,
    IDX_PSI,
    IDX_V,
    IDX_X,
    IDX_Y,
    STATE_DIM,
    wrap_angle,
)


def _fresh(**kwargs):
    """An initialized filter at the origin, facing +x, stopped."""
    ekf = EKF2D(**kwargs)
    ekf.initialize(0.0, 0.0, 0.0)
    return ekf


class TestWrapAngle:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (0.0, 0.0),
            (math.pi, math.pi),
            (-math.pi, math.pi),  # the +/-pi seam — either sign is acceptable
            (3 * math.pi, math.pi),
            (math.radians(370), math.radians(10)),
        ],
    )
    def test_wraps_into_range(self, raw, expected):
        w = wrap_angle(raw)
        # Result is in [-pi, pi] and is the same physical angle as expected.
        # (atan2 lands on either side of the +/-pi seam depending on the sign
        # of a tiny float sin(); both represent the same heading.)
        assert -math.pi - 1e-9 <= w <= math.pi + 1e-9
        assert abs(wrap_angle(w - expected)) < 1e-9


class TestPredictCircle:
    def test_constant_turn_traces_circle(self):
        # Constant forward speed v and constant turn rate w (zero bias) traces a
        # circle of radius r = v/w. Starting at the origin facing +x, the centre
        # is at (0, r). Integrate a full revolution and check the path stays on
        # that circle and closes back to the start.
        v, w, dt = 1.0, 0.5, 0.001
        radius = v / w
        center = np.array([0.0, radius])

        ekf = EKF2D()
        ekf.initialize(0.0, 0.0, 0.0, v0=v)

        n_steps = int(round(2 * math.pi / (w * dt)))
        max_radius_err = 0.0
        for _ in range(n_steps):
            ekf.predict(w, dt)
            r = np.linalg.norm(ekf.x[[IDX_X, IDX_Y]] - center)
            max_radius_err = max(max_radius_err, abs(r - radius))

        # Stays on the circle throughout, and closes the loop.
        assert max_radius_err < 0.05
        assert ekf.x[IDX_X] == pytest.approx(0.0, abs=0.05)
        assert ekf.x[IDX_Y] == pytest.approx(0.0, abs=0.05)
        # Heading came all the way around (2*pi wraps to ~0).
        assert wrap_angle(ekf.x[IDX_PSI]) == pytest.approx(0.0, abs=0.05)
        # v is a random-walk state with no measurement: it is unchanged.
        assert ekf.x[IDX_V] == pytest.approx(v, abs=1e-9)

    def test_straight_line_quarter_then_turn(self):
        # Sanity: psi=0 forward motion advances x only; after a 90° heading it
        # advances y only. (Also a nonholonomic check — see TestNonholonomic.)
        ekf = EKF2D()
        ekf.initialize(0.0, 0.0, 0.0, v0=2.0)
        ekf.predict(0.0, 1.0)  # 1 s straight
        assert ekf.x[IDX_X] == pytest.approx(2.0, abs=1e-9)
        assert ekf.x[IDX_Y] == pytest.approx(0.0, abs=1e-12)

        ekf.x[IDX_PSI] = math.pi / 2  # face +y
        ekf.predict(0.0, 1.0)
        assert ekf.x[IDX_X] == pytest.approx(2.0, abs=1e-9)  # x frozen
        assert ekf.x[IDX_Y] == pytest.approx(2.0, abs=1e-9)  # y advances

    def test_nonpositive_dt_is_noop(self):
        ekf = _fresh()
        ekf.x[IDX_V] = 5.0
        before = ekf.x.copy()
        ekf.predict(0.3, 0.0)
        ekf.predict(0.3, -0.1)
        assert np.array_equal(ekf.x, before)


class TestBiasObservability:
    def test_bias_converges_and_heading_stops_drifting(self):
        # Robot points straight (true heading 0, true turn rate 0) but the gyro
        # reads a constant bias, so integrating it alone would drift heading
        # without bound. Periodic absolute-yaw measurements at the true heading
        # make the bias observable: b_gyro should converge to the true bias and
        # the heading should stay pinned near 0.
        b_true = -0.01  # rad/s (~-573 deg/hr; exaggerated for a fast test)
        dt = 0.05
        duration = 1500.0
        yaw_period = 1.0

        ekf = EKF2D(q_b=1.0e-12, sigma_gyro=1.0e-3)
        # Exaggerated bias for a fast test, so grant proportional initial
        # freedom (the production default var_b is deliberately tight to keep a
        # near-zero real bias from being whipped around by GPS noise).
        ekf.initialize(0.0, 0.0, 0.0, b0=0.0, var_b=1.0e-3)

        w_gyro = 0.0 + b_true  # measured rate = true rate (0) + bias
        next_yaw = yaw_period
        n_steps = int(duration / dt)
        for k in range(n_steps):
            ekf.predict(w_gyro, dt)
            t = (k + 1) * dt
            if t >= next_yaw:
                ekf.update_yaw(0.0, var=0.04)  # absolute heading is truly 0
                next_yaw += yaw_period

        assert ekf.x[IDX_B] == pytest.approx(b_true, abs=1.0e-3)
        assert abs(wrap_angle(ekf.x[IDX_PSI])) < math.radians(1.0)


class TestGpsUpdate:
    def test_pulls_toward_fix(self):
        # A fix offset in +x, with covariance comparable to the prior, should
        # move the estimate a good fraction of the way toward it.
        ekf = _fresh()  # var_xy = 25 by default
        res = ekf.update_gps(t=0.0, x_meas=10.0, y_meas=0.0, R_gps=1.0)
        assert res.accepted and not res.reanchored
        assert 5.0 < ekf.x[IDX_X] < 10.0
        assert ekf.x[IDX_Y] == pytest.approx(0.0, abs=1e-9)

    def test_scalar_and_matrix_R_equivalent(self):
        a = _fresh()
        b = _fresh()
        ra = a.update_gps(0.0, 3.0, -4.0, R_gps=2.0)
        rb = b.update_gps(0.0, 3.0, -4.0, R_gps=np.diag([2.0, 2.0]))
        assert ra.mahalanobis == pytest.approx(rb.mahalanobis)
        assert np.allclose(a.x, b.x)

    def test_gross_outlier_rejected(self):
        # Confident prior + an absurd fix => gated out, state untouched.
        ekf = EKF2D()
        ekf.initialize(0.0, 0.0, 0.0, var_xy=1.0)
        before = ekf.x.copy()
        res = ekf.update_gps(t=0.0, x_meas=1000.0, y_meas=0.0, R_gps=1.0)
        assert not res.accepted and not res.reanchored
        assert np.array_equal(ekf.x, before)

    def test_good_fixes_never_trip_reanchor(self):
        # A stream of consistent fixes keeps the rejection streak cleared, so
        # the re-anchor escape never fires spuriously.
        ekf = _fresh()
        for k in range(20):
            res = ekf.update_gps(t=float(k), x_meas=0.0, y_meas=0.0, R_gps=1.0)
            assert res.accepted and not res.reanchored

    def test_reanchor_breaks_sustained_lockout(self):
        # The lockout scenario: an over-confident prediction sits at the origin
        # while good GPS reports 100 m away. Every fix looks like a huge outlier
        # and is rejected — until the rejection streak exceeds reanchor_timeout,
        # at which point the position covariance is reopened and the next fix
        # re-localizes the filter. This is exactly what a scalar gate cannot do.
        ekf = EKF2D(reanchor_timeout=5.0)
        ekf.initialize(0.0, 0.0, 0.0, var_xy=0.01)  # badly over-confident

        # t = 0..4 s: still inside the timeout window -> rejected, no snap.
        for t in range(5):
            res = ekf.update_gps(t=float(t), x_meas=100.0, y_meas=0.0, R_gps=1.0)
            assert not res.accepted and not res.reanchored
            assert ekf.x[IDX_X] < 1.0

        # t = 5 s: streak has reached the timeout -> re-anchor and snap over.
        res = ekf.update_gps(t=5.0, x_meas=100.0, y_meas=0.0, R_gps=1.0)
        assert res.accepted and res.reanchored
        assert ekf.x[IDX_X] > 50.0

        # After re-anchor the streak is cleared and the next consistent fix is
        # accepted through the normal gate (not via another re-anchor).
        res = ekf.update_gps(t=6.0, x_meas=100.0, y_meas=0.0, R_gps=1.0)
        assert res.accepted and not res.reanchored

    def test_gps_is_position_only(self):
        # GPS must move only x, y — never heading, speed, or bias. Routing GPS
        # into heading spins psi on this data (position offset mis-attributed
        # to a heading error), so the gain rows for psi/v/b are masked off.
        ekf = _fresh()
        ekf.x[IDX_V] = 2.0
        ekf.x[IDX_PSI] = 0.5
        # Build up position<->heading cross-covariance via motion, so a naive
        # update WOULD move psi.
        for _ in range(50):
            ekf.predict(0.1, 0.05)
        psi_before = ekf.x[IDX_PSI]
        v_before = ekf.x[IDX_V]
        b_before = ekf.x[IDX_B]
        # A fix far off the predicted track (large cross-track innovation).
        ekf.update_gps(t=5.0, x_meas=ekf.x[IDX_X] + 5.0, y_meas=ekf.x[IDX_Y] - 5.0,
                       R_gps=1.0)
        assert ekf.x[IDX_PSI] == pytest.approx(psi_before, abs=1e-12)
        assert ekf.x[IDX_V] == pytest.approx(v_before, abs=1e-12)
        assert ekf.x[IDX_B] == pytest.approx(b_before, abs=1e-12)
        # ...but position did move toward the fix.
        assert ekf.x[IDX_X] > 0.0

    def test_reanchor_can_be_disabled(self):
        ekf = EKF2D(reanchor_timeout=5.0)
        ekf.initialize(0.0, 0.0, 0.0, var_xy=0.01)
        for t in range(10):
            res = ekf.update_gps(
                t=float(t), x_meas=100.0, y_meas=0.0, R_gps=1.0, allow_reanchor=False
            )
            assert not res.accepted
        assert ekf.x[IDX_X] < 1.0


class TestScalarUpdates:
    def test_speed_update_pulls_v(self):
        ekf = _fresh()
        res = ekf.update_speed(v_meas=3.0, var=0.1)
        assert res.accepted
        assert 0.0 < ekf.x[IDX_V] <= 3.0
        assert ekf.x[IDX_V] > 2.0  # tight R -> most of the way there

    def test_speed_outlier_gated(self):
        ekf = EKF2D()
        ekf.initialize(0.0, 0.0, 0.0, v0=0.0, var_v=0.01)
        before = ekf.x.copy()
        res = ekf.update_speed(v_meas=50.0, var=0.1)
        assert not res.accepted
        assert np.array_equal(ekf.x, before)

    def test_yaw_innovation_wraps(self):
        # State near +pi, measurement near -pi: the true angular gap is small
        # (~0.28 rad across the +/-pi seam), so the correction must be small,
        # not a ~2*pi swing back toward 0.
        ekf = EKF2D()
        ekf.initialize(0.0, 0.0, 3.0, var_psi=0.5)
        ekf.update_yaw(psi_meas=-3.0, var=0.04)
        # Heading stayed up near +pi (moved slightly past it, then wrapped to a
        # value near -pi); it did NOT collapse toward 0.
        assert abs(wrap_angle(ekf.x[IDX_PSI])) > math.radians(150)


class TestNonholonomic:
    def test_no_lateral_velocity_state(self):
        # Five states only: [x, y, psi, v, b]. There is no vy to run away.
        assert STATE_DIM == 5
        ekf = _fresh()
        assert ekf.x.shape == (5,)

    def test_lateral_motion_requires_heading_change(self):
        # With heading fixed at 0, no amount of forward motion produces lateral
        # (y) displacement. A GPS fix offset purely in y can only move y by
        # turning the heading — it cannot inject a free sideways velocity.
        ekf = _fresh()
        ekf.x[IDX_V] = 5.0
        for _ in range(100):
            ekf.predict(0.0, 0.05)  # straight, 5 s total
        assert ekf.x[IDX_Y] == pytest.approx(0.0, abs=1e-9)
        assert ekf.x[IDX_X] > 20.0  # but it did travel forward


class TestNumericalStability:
    def test_covariance_stays_spd_over_long_mixed_run(self):
        # Interleave predicts and all three update types with pseudo-random
        # inputs; P must remain symmetric and positive-definite throughout.
        rng = np.random.default_rng(1234)
        ekf = _fresh()
        ekf.x[IDX_V] = 1.0

        for k in range(4000):
            ekf.predict(rng.normal(0.0, 0.2), 0.05)
            if k % 5 == 0:
                x = ekf.x[IDX_X] + rng.normal(0.0, 1.0)
                y = ekf.x[IDX_Y] + rng.normal(0.0, 1.0)
                ekf.update_gps(t=k * 0.05, x_meas=x, y_meas=y, R_gps=1.0)
            if k % 3 == 0:
                ekf.update_speed(1.0 + rng.normal(0.0, 0.1), var=0.05)
            if k % 50 == 0:
                ekf.update_yaw(ekf.x[IDX_PSI] + rng.normal(0.0, 0.1), var=0.04)

            assert np.allclose(ekf.P, ekf.P.T, atol=1e-12)
            assert np.min(np.linalg.eigvalsh(ekf.P)) > 0.0

    def test_tight_gps_and_reanchors_keep_P_psd(self):
        # Reproduce the production conditioning that broke run 2: very tight GPS
        # R (0.04 m^2) fused against a state that also carries the tiny-variance
        # gyro bias, plus repeated re-anchors. This drives P ill-conditioned;
        # without the PSD projection it went indefinite, the chi-square gate
        # returned NEGATIVE distances, and position jumped kilometres. The
        # invariant: the innovation covariance stays PSD (mahalanobis >= 0) and
        # the position estimate stays bounded.
        rng = np.random.default_rng(7)
        ekf = _fresh()
        ekf.x[IDX_V] = 1.5
        t = 0.0
        for k in range(3000):
            ekf.predict(rng.normal(0.0, 0.3), 0.05)
            t += 0.05
            if k % 20 == 0:
                # Every 7th fix is wildly off, to provoke rejection streaks and
                # the re-anchor path.
                off = 500.0 if (k // 20) % 7 == 0 else 0.0
                res = ekf.update_gps(
                    t,
                    ekf.x[IDX_X] + off + rng.normal(0, 0.2),
                    ekf.x[IDX_Y] + rng.normal(0, 0.2),
                    R_gps=0.04,
                )
                assert res.mahalanobis >= 0.0  # S stayed positive-definite
            if k % 7 == 0:
                ekf.update_yaw(ekf.x[IDX_PSI] + rng.normal(0, 0.1), var=0.04)
            assert np.min(np.linalg.eigvalsh(ekf.P)) >= 0.0
        # Bounded — no kilometre-scale blow-up.
        assert abs(ekf.x[IDX_X]) < 1.0e4
        assert abs(ekf.x[IDX_Y]) < 1.0e4
