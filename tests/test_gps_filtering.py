"""
Unit tests for nclt_tools.gps_filtering — the converter-side GPS screening
added after the EKF divergence diagnostic:
  - fix-to-fix velocity gate (drops physically impossible fixes)
  - mode-scaled covariance (mode-2 fixes kept, de-weighted)
  - post-gap covariance inflation with decay
"""

import math

import numpy as np
import pytest

from nclt_tools.gps_filtering import (
    _EARTH_RADIUS_M,
    gap_inflated_covariance,
    implied_speeds,
    mode_covariance,
    velocity_gate_mask,
)

# Campus-ish reference point (Ann Arbor)
LAT0 = math.radians(42.29)
LON0 = math.radians(-83.72)


def _track(offsets_m, dt_s=1.0, t0_us=1_000_000_000_000):
    """
    Build (ts_us, lat_rad, lon_rad) for a track of northward offsets (meters)
    sampled every dt_s seconds. Offset i is the distance north of the start.
    """
    offsets = np.asarray(offsets_m, dtype=np.float64)
    ts = (t0_us + np.arange(len(offsets)) * dt_s * 1e6).astype(np.uint64)
    lat = LAT0 + offsets / _EARTH_RADIUS_M
    lon = np.full(len(offsets), LON0)
    return ts, lat, lon


# ---------------------------------------------------------------------------
# implied_speeds
# ---------------------------------------------------------------------------

class TestImpliedSpeeds:
    def test_constant_speed(self):
        # 1 m per 1 s step → 1 m/s everywhere after the first sample
        ts, lat, lon = _track([0, 1, 2, 3])
        speeds = implied_speeds(ts, lat, lon)
        assert speeds[0] == 0.0
        assert speeds[1:] == pytest.approx([1.0, 1.0, 1.0], rel=1e-6)

    def test_stationary(self):
        ts, lat, lon = _track([0, 0, 0])
        assert np.all(implied_speeds(ts, lat, lon) == pytest.approx(0.0))

    def test_jump_detected(self):
        # 50 m jump in one second
        ts, lat, lon = _track([0, 1, 51, 52])
        speeds = implied_speeds(ts, lat, lon)
        assert speeds[2] == pytest.approx(50.0, rel=1e-6)

    def test_zero_dt_is_inf(self):
        ts, lat, lon = _track([0, 1])
        ts = np.array([ts[0], ts[0]], dtype=np.uint64)  # duplicate timestamp
        assert np.isinf(implied_speeds(ts, lat, lon)[1])

    def test_longitude_distance_uses_cos_lat(self):
        # 1 m east at lat0: dlon = 1 / (R cos(lat0))
        dlon = 1.0 / (_EARTH_RADIUS_M * math.cos(LAT0))
        ts = np.array([0, 1_000_000], dtype=np.uint64)
        lat = np.array([LAT0, LAT0])
        lon = np.array([LON0, LON0 + dlon])
        assert implied_speeds(ts, lat, lon)[1] == pytest.approx(1.0, rel=1e-4)


# ---------------------------------------------------------------------------
# velocity_gate_mask
# ---------------------------------------------------------------------------

class TestVelocityGate:
    def test_clean_track_all_kept(self):
        ts, lat, lon = _track(np.arange(20) * 1.5)  # 1.5 m/s, plausible
        assert np.all(velocity_gate_mask(ts, lat, lon, max_speed_mps=5.0))

    def test_single_outlier_dropped_without_cascade(self):
        # Robot at ~1 m/s; sample 5 teleports 100 m away, then the track
        # resumes from where it really was. Only the outlier must be dropped:
        # the gate compares against the last ACCEPTED fix, so sample 6
        # (1 m from sample 4, 2 s apart) passes.
        offsets = [0, 1, 2, 3, 4, 104, 5, 6, 7]
        ts, lat, lon = _track(offsets)
        keep = velocity_gate_mask(ts, lat, lon, max_speed_mps=5.0)
        assert list(keep) == [True, True, True, True, True, False, True, True, True]

    def test_consecutive_outliers_all_dropped(self):
        offsets = [0, 1, 101, 102, 2, 3]
        ts, lat, lon = _track(offsets)
        keep = velocity_gate_mask(ts, lat, lon, max_speed_mps=5.0)
        assert list(keep) == [True, True, False, False, True, True]

    def test_gap_then_legitimate_motion_kept(self):
        # 60 s outage during which the robot drove 60 m (1 m/s): implied
        # speed across the gap is 1 m/s — must NOT be gated.
        ts, lat, lon = _track([0, 1, 2])
        ts2 = np.concatenate([ts, [ts[-1] + np.uint64(60_000_000)]])
        lat2 = np.concatenate([lat, [LAT0 + 62.0 / _EARTH_RADIUS_M]])
        lon2 = np.concatenate([lon, [LON0]])
        keep = velocity_gate_mask(ts2, lat2, lon2, max_speed_mps=5.0)
        assert bool(keep[-1]) is True

    def test_first_fix_always_kept(self):
        ts, lat, lon = _track([0])
        assert velocity_gate_mask(ts, lat, lon).tolist() == [True]

    def test_duplicate_timestamp_dropped(self):
        ts, lat, lon = _track([0, 1, 2])
        ts[1] = ts[0]
        keep = velocity_gate_mask(ts, lat, lon, max_speed_mps=5.0)
        assert bool(keep[1]) is False


# ---------------------------------------------------------------------------
# mode_covariance
# ---------------------------------------------------------------------------

class TestModeCovariance:
    def test_mode_mapping(self):
        cov = mode_covariance(np.array([2, 3, 2, 3]), cov_mode3=0.04, cov_mode2=25.0)
        assert cov.tolist() == [25.0, 0.04, 25.0, 0.04]

    def test_mode_above_3_treated_as_rtk(self):
        cov = mode_covariance(np.array([4]), cov_mode3=0.04, cov_mode2=25.0)
        assert cov[0] == 0.04


# ---------------------------------------------------------------------------
# gap_inflated_covariance
# ---------------------------------------------------------------------------

class TestGapInflation:
    def test_no_gaps_returns_base(self):
        ts, _, _ = _track([0, 1, 2, 3])
        base = np.array([0.04, 0.04, 25.0, 0.04])
        cov = gap_inflated_covariance(ts, base, gap_threshold_s=5.0)
        assert cov.tolist() == base.tolist()

    def test_post_gap_inflation_and_decay(self):
        # 1 Hz fixes with a 10 s gap before index 2
        ts = np.array([0, 1e6, 11e6, 12e6, 13e6, 14e6], dtype=np.uint64)
        base = np.full(6, 0.04)
        cov = gap_inflated_covariance(ts, base, gap_threshold_s=5.0,
                                      inflated_h=100.0, decay=0.5)
        assert cov[0] == pytest.approx(0.04)
        assert cov[1] == pytest.approx(0.04)
        assert cov[2] == pytest.approx(100.0)   # first fix after gap
        assert cov[3] == pytest.approx(50.0)    # decaying
        assert cov[4] == pytest.approx(25.0)
        assert cov[5] == pytest.approx(12.5)

    def test_inflation_never_reduces_mode2_base(self):
        # A mode-2 base of 25 m² must never be lowered by a small decayed
        # inflation — result is max(base, inflation).
        ts = np.array([0, 10e6, 11e6, 12e6, 13e6], dtype=np.uint64)
        base = np.array([0.04, 25.0, 25.0, 25.0, 25.0])
        cov = gap_inflated_covariance(ts, base, gap_threshold_s=5.0,
                                      inflated_h=100.0, decay=0.5)
        assert cov.tolist() == [0.04, 100.0, 50.0, 25.0, 25.0]

    def test_base_not_mutated(self):
        ts = np.array([0, 10e6], dtype=np.uint64)
        base = np.array([0.04, 0.04])
        gap_inflated_covariance(ts, base)
        assert base.tolist() == [0.04, 0.04]
