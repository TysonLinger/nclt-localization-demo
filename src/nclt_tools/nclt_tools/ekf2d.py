"""
Custom 2D Extended Kalman Filter for NCLT ground-robot localization.

Pure NumPy (no ROS dependency) so the filter math is unit-testable offline,
exactly like ``alignment.py`` and ``gps_filtering.py``. The ROS layer
(``custom_ekf_node.py``) is a thin wrapper that pulls measurements off topics
and calls into this class; all estimation logic lives here.

Why a purpose-built filter instead of more ``robot_localization`` tuning
(see docs/notes/heading-estimation-and-imu-bias.md for the full argument):

1.  **Gyro-bias state.** The NCLT gyro drifts at ~-145 deg/hr. A generic
    15-state filter has no slot for that bias, so the baseline *masks* it with
    a noisy magnetometer in a tug-of-war. Here ``b_gyro`` is an explicit state,
    so the bias is *estimated and subtracted* in the prediction rather than
    fought. It is made observable by the magnetometer yaw anchor through the
    psi<->b_gyro cross-covariance (this converges even while stationary). The
    original plan also routed GPS-over-motion into heading/bias, but on this
    data that coupling is unstable — see the GPS-position-only note below — so
    GPS is kept to position and the bias is learned from the anchor.

2.  **Nonholonomic by construction.** There is no lateral-velocity state. The
    motion model drives position along the heading ``psi`` only, so there is
    nothing for a ``vy`` term to run away with during GPS outages — the entire
    class of lateral-velocity blow-ups is removed structurally, not patched
    with a ``vy = 0`` pseudo-measurement.

3.  **Transparent, self-reopening gate.** Each measurement passes an explicit
    chi-square test we can inspect. A scalar Mahalanobis gate cannot tell a
    bad fix from a good fix that *looks* bad because the prediction drifted:
    tighten it and a drifted prediction locks out good GPS forever; loosen it
    and gross RTK glitches get in. The anti-lockout here (re-anchor after a
    sustained rejection streak) gives the gate a way to reopen itself.

State vector (5)::

    [ x, y, psi, v, b_gyro ]
      x, y    position in the odom/ENU frame (m)
      psi     heading (rad), wrapped to (-pi, pi]
      v       forward speed along psi (m/s)
      b_gyro  gyro z-axis bias (rad/s); gyro reads low here, so it converges
              negative (~-0.0007 rad/s = -145 deg/hr)

Prediction is a unicycle / constant-turn-rate-and-velocity model driven by the
measured gyro yaw rate ``w`` over step ``dt``::

    psi' = psi + (w - b_gyro) * dt
    x'   = x + v * cos(psi) * dt
    y'   = y + v * sin(psi) * dt
    v'   = v          (random walk; process noise lets wheel speed correct it)
    b'   = b_gyro     (random walk; small process noise — slowly varying)
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import numpy as np

# State indices — referenced everywhere, so name them once.
IDX_X = 0
IDX_Y = 1
IDX_PSI = 2
IDX_V = 3
IDX_B = 4
STATE_DIM = 5

# GPS corrects POSITION ONLY (x, y); its Kalman-gain rows for psi, v, and
# b_gyro are zeroed so a fix cannot move heading, speed, or bias. Rationale:
# the "GPS-over-motion makes heading observable" coupling is unstable on this
# data — when the estimate is offset from GPS, the position<->heading cross-
# covariance mis-attributes that offset to a heading error and spins psi (a
# positive-feedback runaway once the robot moves). Heading/bias instead come
# from the gyro + the stable magnetometer anchor (the psi<->b_gyro coupling,
# which converges the bias smoothly even while stationary, is kept). Zeroing
# gain rows keeps the Joseph-form update valid and positive-definite.
_GPS_GAIN_MASK = np.array([1.0, 1.0, 0.0, 0.0, 0.0])


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi]. Used on psi and on yaw innovations."""
    return math.atan2(math.sin(a), math.cos(a))


class GpsUpdateResult(NamedTuple):
    """Outcome of an ``update_gps`` call (for node logging and tests)."""

    accepted: bool
    reanchored: bool
    mahalanobis: float


class ScalarUpdateResult(NamedTuple):
    """Outcome of a scalar update (wheel speed / absolute yaw)."""

    accepted: bool
    mahalanobis: float


class EKF2D:
    """
    Five-state 2D EKF: ``[x, y, psi, v, b_gyro]``.

    Construct, call :meth:`initialize` once an anchor (first yaw + first GPS)
    is available, then interleave :meth:`predict` (per gyro sample) with
    :meth:`update_gps`, :meth:`update_speed`, and :meth:`update_yaw` as
    measurements arrive.

    All process/measurement noise and gate thresholds are constructor
    arguments with documented defaults; the ROS node maps them straight from
    ``config/custom_ekf.yaml`` so tuning never touches code.
    """

    def __init__(
        self,
        *,
        # --- process-noise power spectral densities (units^2 per second) ---
        # x/y are small: the unicycle model integrates position well between
        # fixes. v is the largest: speed genuinely changes (accel) and is only
        # weakly modelled. b_gyro is the smallest: the bias drifts very slowly.
        q_xy: float = 0.01,
        q_psi: float = 1.0e-5,
        q_v: float = 1.0,
        # b_gyro is near-constant and must stay STIFF: GPS-over-motion couples
        # position error into the bias, and a loose bias lets noisy low-speed
        # GPS heading drive a positive-feedback runaway. Tiny q_b lets it only
        # creep toward the true value.
        q_b: float = 1.0e-10,
        # Gyro rate-noise std (rad/s). Enters psi as (dt * sigma_gyro)^2, i.e.
        # the uncertainty injected by trusting a noisy rate over one step.
        sigma_gyro: float = 0.01,
        # --- chi-square gate thresholds (Mahalanobis^2) ---
        # Deliberately LOOSE: gates only catch GROSS outliers; the re-anchor —
        # not a tight gate — handles the "good fix that looks bad because the
        # prediction drifted" case. A tight gate re-creates a lockout failure
        # mode (reject good GPS -> dead-reckon -> position/heading run away).
        # gate_gps=225 matches the baseline's proven Mahalanobis-distance
        # threshold of 15, squared. gate_yaw is effectively off: a scalar yaw
        # gate cannot separate heading drift from a magnetometer excursion and
        # locks out the correction needed to recover, so the weak decimated
        # anchor is left ungated (as in the robot_localization baseline).
        gate_gps: float = 225.0,
        gate_speed: float = 25.0,
        gate_yaw: float = 1.0e9,
        # --- anti-lockout (re-anchor) ---
        # If GPS has been gate-rejected continuously for this long, reset the
        # position covariance so the gate reopens and the next fix re-localizes
        # us. Conservative timeout so brief glitch clusters don't trip it.
        # reanchor_position_var is a MODERATE (10 m std) reset, not a huge
        # additive inflation — the latter created an ill-conditioned P.
        reanchor_timeout: float = 5.0,
        reanchor_position_var: float = 100.0,
        # Eigenvalue floor for the PSD projection of P each step. The state
        # mixes position (~m^2) with gyro bias (~1e-6 (rad/s)^2), so P is
        # ill-conditioned; without this, finite-precision steps drift P
        # indefinite, S goes non-PSD, and the gate/gain blow up.
        psd_floor: float = 1.0e-9,
    ) -> None:
        self.q_xy = q_xy
        self.q_psi = q_psi
        self.q_v = q_v
        self.q_b = q_b
        self.sigma_gyro = sigma_gyro
        self.gate_gps = gate_gps
        self.gate_speed = gate_speed
        self.gate_yaw = gate_yaw
        self.reanchor_timeout = reanchor_timeout
        self.reanchor_position_var = reanchor_position_var
        self.psd_floor = psd_floor

        self.x = np.zeros(STATE_DIM)
        self.P = np.eye(STATE_DIM)
        self.initialized = False

        # Timestamp at which the current run of consecutive GPS rejections
        # began; None means the last GPS fix was accepted (no active streak).
        self._gps_reject_since: Optional[float] = None

    # ------------------------------------------------------------------ init
    def initialize(
        self,
        x0: float,
        y0: float,
        psi0: float,
        v0: float = 0.0,
        b0: float = 0.0,
        *,
        var_xy: float = 25.0,
        var_psi: float = 0.04,
        var_v: float = 1.0,
        var_b: float = 2.5e-6,
    ) -> None:
        """
        Seed the state and covariance.

        ``psi0`` should come from the first declination-corrected magnetometer
        yaw and ``x0,y0`` from the first GPS fix, so there is no init offset by
        construction (an earlier gyro-only configuration initialized psi to 0
        while the robot faced ~91 deg, leaving that offset uncorrected).
        ``var_psi`` ~ (11 deg)^2 trusts the mag init to
        its own uncertainty, and ``var_b`` ~ (0.0016 rad/s)^2 covers the true
        ~-0.0007 rad/s with margin while keeping the bias tight enough that
        noisy low-speed GPS heading cannot whip it into a runaway.
        """
        self.x = np.array([x0, y0, wrap_angle(psi0), v0, b0], dtype=np.float64)
        self.P = np.diag([var_xy, var_xy, var_psi, var_v, var_b]).astype(np.float64)
        self._gps_reject_since = None
        self.initialized = True

    # --------------------------------------------------------------- predict
    def predict(self, w_gyro: float, dt: float) -> None:
        """
        Propagate the state and covariance forward by ``dt`` using the measured
        gyro yaw rate ``w_gyro``.

        ``dt <= 0`` is a no-op (guards against out-of-order or duplicate
        timestamps in the bag).
        """
        if dt <= 0.0:
            return

        x, y, psi, v, b = self.x
        cos_psi, sin_psi = math.cos(psi), math.sin(psi)

        # --- nonlinear state propagation ---
        psi_new = wrap_angle(psi + (w_gyro - b) * dt)
        self.x = np.array(
            [
                x + v * cos_psi * dt,
                y + v * sin_psi * dt,
                psi_new,
                v,
                b,
            ],
            dtype=np.float64,
        )

        # --- Jacobian of the propagation w.r.t. the state ---
        F = np.eye(STATE_DIM)
        F[IDX_X, IDX_PSI] = -v * sin_psi * dt
        F[IDX_X, IDX_V] = cos_psi * dt
        F[IDX_Y, IDX_PSI] = v * cos_psi * dt
        F[IDX_Y, IDX_V] = sin_psi * dt
        F[IDX_PSI, IDX_B] = -dt

        Q = self._process_noise(dt)
        self.P = F @ self.P @ F.T + Q
        self._enforce_psd()

    def _process_noise(self, dt: float) -> np.ndarray:
        """
        Discrete process-noise covariance for one ``dt`` step.

        Random-walk terms scale linearly with ``dt`` (Wiener increments). The
        gyro rate noise maps into heading through the prediction as
        ``(dt * sigma_gyro)^2`` — the heading uncertainty added by integrating
        one noisy rate sample over the step.
        """
        Q = np.zeros((STATE_DIM, STATE_DIM))
        Q[IDX_X, IDX_X] = self.q_xy * dt
        Q[IDX_Y, IDX_Y] = self.q_xy * dt
        Q[IDX_PSI, IDX_PSI] = (dt * self.sigma_gyro) ** 2 + self.q_psi * dt
        Q[IDX_V, IDX_V] = self.q_v * dt
        Q[IDX_B, IDX_B] = self.q_b * dt
        return Q

    # ---------------------------------------------------------------- updates
    def update_gps(
        self,
        t: float,
        x_meas: float,
        y_meas: float,
        R_gps,
        allow_reanchor: bool = True,
    ) -> GpsUpdateResult:
        """
        Fuse an absolute position fix ``(x_meas, y_meas)`` (odom frame) with
        measurement covariance ``R_gps`` (2x2, or a scalar variance applied to
        both axes — typically the converter's mode-scaled value).

        The fix updates POSITION ONLY (see ``_GPS_GAIN_MASK``): it cannot move
        heading, speed, or gyro bias. Heading/bias come from the gyro and the
        magnetometer anchor, which are stable; routing GPS into heading spins
        psi on this data.

        Gating and anti-lockout:

        * If the fix passes the 2-DOF chi-square gate, fuse it normally and
          clear any rejection streak.
        * If it fails but we have been rejecting GPS for less than
          ``reanchor_timeout``, drop the fix (it is probably a glitch).
        * If it fails *and* the streak has exceeded ``reanchor_timeout``, treat
          the prediction — not the fix — as the suspect: inflate the position
          covariance (re-open the gate) and fuse this fix to re-localize. This
          is the self-reopening behaviour the baseline's scalar gate lacks.

        ``t`` is the fix timestamp (seconds); it drives the streak timeout.
        """
        H = np.zeros((2, STATE_DIM))
        H[0, IDX_X] = 1.0
        H[1, IDX_Y] = 1.0
        R = self._as_2x2(R_gps)
        innov = np.array([x_meas - self.x[IDX_X], y_meas - self.x[IDX_Y]])

        S = H @ self.P @ H.T + R
        d2 = float(innov @ np.linalg.solve(S, innov))

        # 0 <= d2 <= gate. The lower bound is defensive: a NEGATIVE distance
        # means S is non-positive-definite (a numerical anomaly), and applying
        # an update with that garbage gain corrupts the state. Treat it like an
        # outlier — reject and let the streak/re-anchor handle persistence.
        if 0.0 <= d2 <= self.gate_gps:
            self._apply_update(H, innov, R, gain_mask=_GPS_GAIN_MASK)
            self._gps_reject_since = None
            return GpsUpdateResult(accepted=True, reanchored=False, mahalanobis=d2)

        # Rejected by the gate. Track / age the rejection streak.
        if self._gps_reject_since is None:
            self._gps_reject_since = t
        elapsed = t - self._gps_reject_since

        if allow_reanchor and elapsed >= self.reanchor_timeout:
            # We have been locked out too long. The position estimate is lost,
            # so RESET its covariance: decorrelate x,y from the rest of the
            # state and set a moderate variance, then fuse this fix to snap onto
            # it. A clean reset (vs. the old huge additive inflation) keeps P
            # well-conditioned — the additive inflation drove P indefinite.
            for i in (IDX_X, IDX_Y):
                self.P[i, :] = 0.0
                self.P[:, i] = 0.0
            self.P[IDX_X, IDX_X] = self.reanchor_position_var
            self.P[IDX_Y, IDX_Y] = self.reanchor_position_var
            self._apply_update(H, innov, R, gain_mask=_GPS_GAIN_MASK)
            self._gps_reject_since = None
            return GpsUpdateResult(accepted=True, reanchored=True, mahalanobis=d2)

        return GpsUpdateResult(accepted=False, reanchored=False, mahalanobis=d2)

    def update_speed(self, v_meas: float, var: float) -> ScalarUpdateResult:
        """
        Fuse a forward-speed measurement (wheel odometry ``twist.linear.x``).

        ``H = [0, 0, 0, 1, 0]``. Because there is no lateral-velocity state,
        the nonholonomic constraint needs no separate ``vy = 0`` pseudo-
        measurement — it is already baked into the motion model.
        """
        H = np.zeros((1, STATE_DIM))
        H[0, IDX_V] = 1.0
        innov = np.array([v_meas - self.x[IDX_V]])
        return self._scalar_gated_update(H, innov, var, self.gate_speed)

    def update_yaw(self, psi_meas: float, var: float) -> ScalarUpdateResult:
        """
        Fuse an absolute heading measurement (decimated, declination-corrected
        magnetometer yaw, ``/imu/yaw``).

        ``H = [0, 0, 1, 0, 0]``. The innovation is wrapped to (-pi, pi] so a
        measurement near +pi and a state near -pi produce a small correction,
        not a ~2pi blow-up. This absolute anchor, together with GPS-over-motion,
        is what makes ``b_gyro`` observable (via the psi<->b_gyro cross-
        covariance the prediction Jacobian builds up).
        """
        H = np.zeros((1, STATE_DIM))
        H[0, IDX_PSI] = 1.0
        innov = np.array([wrap_angle(psi_meas - self.x[IDX_PSI])])
        return self._scalar_gated_update(H, innov, var, self.gate_yaw)

    # ------------------------------------------------------------- internals
    def _scalar_gated_update(
        self, H: np.ndarray, innov: np.ndarray, var: float, gate: float
    ) -> ScalarUpdateResult:
        """Chi-square-gated update for a 1-DOF measurement."""
        R = np.array([[var]], dtype=np.float64)
        S = H @ self.P @ H.T + R
        d2 = float(innov @ np.linalg.solve(S, innov))
        if d2 > gate:
            return ScalarUpdateResult(accepted=False, mahalanobis=d2)
        self._apply_update(H, innov, R)
        return ScalarUpdateResult(accepted=True, mahalanobis=d2)

    def _apply_update(
        self, H: np.ndarray, innov: np.ndarray, R: np.ndarray, gain_mask=None
    ) -> None:
        """
        Joseph-form Kalman update given a precomputed innovation.

        The Joseph form ``P = (I-KH) P (I-KH)^T + K R K^T`` is used instead of
        the shorter ``(I-KH) P`` because it stays symmetric and positive-
        definite under finite-precision arithmetic over a long run — important
        for the SPD invariant the tests assert.

        ``gain_mask`` (optional, length STATE_DIM) zeroes the Kalman gain for
        states this measurement must not move (e.g. GPS is position-only — it
        must not touch psi/v/b). The Joseph form stays PSD for ANY gain, so a
        masked gain is a valid, consistent (if suboptimal) update of only the
        unmasked states.
        """
        S = H @ self.P @ H.T + R
        # K = P H^T S^-1, computed via solve to avoid an explicit inverse.
        K = np.linalg.solve(S, H @ self.P).T
        if gain_mask is not None:
            K = K * np.asarray(gain_mask, dtype=np.float64)[:, None]

        self.x = self.x + K @ innov
        self.x[IDX_PSI] = wrap_angle(self.x[IDX_PSI])

        I_KH = np.eye(STATE_DIM) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self._enforce_psd()

    def _enforce_psd(self) -> None:
        """
        Symmetrize P and project it onto the nearest positive-semidefinite
        matrix (clamp eigenvalues to ``psd_floor``).

        The state mixes position (~1-100 m^2) with gyro bias (~1e-6 (rad/s)^2),
        a condition number ~1e8. Over many predict/update steps (and especially
        after a re-anchor covariance reset) finite-precision arithmetic lets P
        drift slightly indefinite. An indefinite P makes the innovation
        covariance S indefinite: the chi-square gate then returns a NEGATIVE
        distance and the Kalman gain becomes garbage — the source of the
        multi-kilometre position jumps. Clamping eigenvalues each step keeps P a
        valid covariance. A 5x5 eigendecomposition is microseconds, negligible
        over a 96-min replay.
        """
        P = 0.5 * (self.P + self.P.T)
        w, V = np.linalg.eigh(P)
        if w[0] < self.psd_floor:
            w = np.maximum(w, self.psd_floor)
            P = (V * w) @ V.T
            P = 0.5 * (P + P.T)
        self.P = P

    @staticmethod
    def _as_2x2(R) -> np.ndarray:
        """Coerce a scalar variance or 2x2 matrix into a 2x2 covariance."""
        R = np.asarray(R, dtype=np.float64)
        if R.ndim == 0:
            return np.eye(2) * float(R)
        if R.shape == (2, 2):
            return 0.5 * (R + R.T)  # symmetrize defensively
        raise ValueError(f"GPS R must be a scalar or 2x2 matrix, got shape {R.shape}")
