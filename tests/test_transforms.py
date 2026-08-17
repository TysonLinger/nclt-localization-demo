"""
Unit tests for nclt_tools.transforms.

These cover the most error-prone conversions: NED↔ENU position, FRD↔FLU
vectors, Euler NED→ENU, Euler→quaternion, and timestamp helpers.
"""

import math

import numpy as np
import pytest

from nclt_tools.transforms import (
    decimate_by_time,
    euler_to_quaternion,
    frd_to_flu_accel,
    frd_to_flu_gyro,
    gps_rad_to_deg,
    ned_to_enu_euler,
    ned_to_enu_position,
    utime_to_ns,
    utime_to_ros_stamp,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quat_norm(qx, qy, qz, qw):
    return math.sqrt(qx**2 + qy**2 + qz**2 + qw**2)


# ---------------------------------------------------------------------------
# decimate_by_time
# ---------------------------------------------------------------------------

class TestDecimateByTime:
    def test_thins_48hz_to_1hz(self):
        # 48 Hz over 5 s → ~5–6 kept samples at a 1 s period.
        ts = np.arange(0, 5_000_000, 1_000_000 // 48, dtype=np.int64)
        keep = decimate_by_time(ts, 1_000_000)
        # First sample always kept; consecutive kept samples ≥ 1 s apart.
        assert keep[0] == 0
        dt = np.diff(ts[keep])
        assert np.all(dt >= 1_000_000)
        assert 5 <= len(keep) <= 6

    def test_keeps_all_when_period_small(self):
        ts = np.array([0, 100, 200, 300], dtype=np.int64)
        keep = decimate_by_time(ts, 1)
        assert list(keep) == [0, 1, 2, 3]

    def test_irregular_gaps(self):
        # A long gap should not skip the first sample after it.
        ts = np.array([0, 500_000, 3_000_000, 3_400_000], dtype=np.int64)
        keep = decimate_by_time(ts, 1_000_000)
        # t=0 kept; 0.5 s too soon; 3.0 s kept; 3.4 s too soon.
        assert list(keep) == [0, 2]

    def test_empty(self):
        assert len(decimate_by_time(np.array([], dtype=np.int64), 1_000_000)) == 0


# ---------------------------------------------------------------------------
# ned_to_enu_position
# ---------------------------------------------------------------------------

class TestNedToEnuPosition:
    def test_basic_axes(self):
        # Pure North (x_ned=1, y_ned=0, z_ned=0) → pure North in ENU = y_enu
        x, y, z = ned_to_enu_position(np.array([1.0]), np.array([0.0]), np.array([0.0]))
        assert x[0] == pytest.approx(0.0)
        assert y[0] == pytest.approx(1.0)
        assert z[0] == pytest.approx(0.0)

    def test_pure_east(self):
        # Pure East (y_ned=1) → x_enu=1
        x, y, z = ned_to_enu_position(np.array([0.0]), np.array([1.0]), np.array([0.0]))
        assert x[0] == pytest.approx(1.0)
        assert y[0] == pytest.approx(0.0)
        assert z[0] == pytest.approx(0.0)

    def test_down_negated(self):
        # Down (z_ned=1) → Up (z_enu=-1)
        x, y, z = ned_to_enu_position(np.array([0.0]), np.array([0.0]), np.array([1.0]))
        assert z[0] == pytest.approx(-1.0)

    def test_up_is_positive(self):
        # z_ned=-1 (i.e. altitude 1 m above origin) → z_enu=+1
        x, y, z = ned_to_enu_position(np.array([0.0]), np.array([0.0]), np.array([-1.0]))
        assert z[0] == pytest.approx(1.0)

    def test_array_input(self):
        x_ned = np.array([1.0, 2.0, 3.0])
        y_ned = np.array([4.0, 5.0, 6.0])
        z_ned = np.array([7.0, 8.0, 9.0])
        xe, ye, ze = ned_to_enu_position(x_ned, y_ned, z_ned)
        np.testing.assert_array_almost_equal(xe, y_ned)
        np.testing.assert_array_almost_equal(ye, x_ned)
        np.testing.assert_array_almost_equal(ze, -z_ned)


# ---------------------------------------------------------------------------
# frd_to_flu (accel / gyro share the same transform)
# ---------------------------------------------------------------------------

class TestFrdToFlu:
    def test_forward_unchanged(self):
        ax, ay, az = frd_to_flu_accel(np.array([1.0]), np.array([0.0]), np.array([0.0]))
        assert ax[0] == pytest.approx(1.0)
        assert ay[0] == pytest.approx(0.0)
        assert az[0] == pytest.approx(0.0)

    def test_right_becomes_left(self):
        # y_frd=1 (Right) → y_flu=-1 (Left)
        ax, ay, az = frd_to_flu_accel(np.array([0.0]), np.array([1.0]), np.array([0.0]))
        assert ay[0] == pytest.approx(-1.0)

    def test_down_becomes_up(self):
        # z_frd=1 (Down) → z_flu=-1 (Up)
        gx, gy, gz = frd_to_flu_gyro(np.array([0.0]), np.array([0.0]), np.array([1.0]))
        assert gz[0] == pytest.approx(-1.0)

    def test_roundtrip_is_identity(self):
        # Applying the transform twice should recover the original
        x, y, z = np.array([1.5]), np.array([-2.3]), np.array([0.7])
        x2, y2, z2 = frd_to_flu_accel(*frd_to_flu_accel(x, y, z))
        np.testing.assert_array_almost_equal(x2, x)
        np.testing.assert_array_almost_equal(y2, y)
        np.testing.assert_array_almost_equal(z2, z)


# ---------------------------------------------------------------------------
# ned_to_enu_euler
# ---------------------------------------------------------------------------

class TestNedToEnuEuler:
    def test_zero_heading_north_becomes_east(self):
        # Heading = 0 (pointing North in NED) → yaw = π/2 (pointing East in ENU? No.)
        # yaw_enu = π/2 - 0 = π/2. In ENU, yaw=0 → East, yaw=π/2 → North. ✓
        roll, pitch, yaw = ned_to_enu_euler(
            np.array([0.0]), np.array([0.0]), np.array([0.0])
        )
        assert yaw[0] == pytest.approx(math.pi / 2)

    def test_east_heading(self):
        # Heading = π/2 (pointing East in NED) → yaw = 0 (pointing East in ENU) ✓
        roll, pitch, yaw = ned_to_enu_euler(
            np.array([0.0]), np.array([0.0]), np.array([math.pi / 2])
        )
        assert yaw[0] == pytest.approx(0.0)

    def test_pitch_negated(self):
        roll, pitch, yaw = ned_to_enu_euler(
            np.array([0.0]), np.array([0.3]), np.array([0.0])
        )
        assert pitch[0] == pytest.approx(-0.3)

    def test_roll_unchanged(self):
        roll, pitch, yaw = ned_to_enu_euler(
            np.array([0.4]), np.array([0.0]), np.array([0.0])
        )
        assert roll[0] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# euler_to_quaternion
# ---------------------------------------------------------------------------

class TestEulerToQuaternion:
    def test_identity(self):
        qx, qy, qz, qw = euler_to_quaternion(0.0, 0.0, 0.0)
        assert float(qw) == pytest.approx(1.0)
        assert float(qx) == pytest.approx(0.0)
        assert float(qy) == pytest.approx(0.0)
        assert float(qz) == pytest.approx(0.0)

    def test_unit_norm(self):
        for r, p, y in [(0.1, 0.2, 0.3), (1.2, -0.5, 2.1), (math.pi, 0, 0)]:
            qx, qy, qz, qw = euler_to_quaternion(r, p, y)
            n = _quat_norm(float(qx), float(qy), float(qz), float(qw))
            assert n == pytest.approx(1.0, abs=1e-9)

    def test_90deg_yaw(self):
        # Pure yaw of 90°: q = (0, 0, sin(45°), cos(45°))
        qx, qy, qz, qw = euler_to_quaternion(0.0, 0.0, math.pi / 2)
        assert float(qx) == pytest.approx(0.0, abs=1e-9)
        assert float(qy) == pytest.approx(0.0, abs=1e-9)
        assert float(qz) == pytest.approx(math.sin(math.pi / 4), abs=1e-9)
        assert float(qw) == pytest.approx(math.cos(math.pi / 4), abs=1e-9)

    def test_180deg_roll(self):
        # Pure roll of 180°: q = (1, 0, 0, 0)
        qx, qy, qz, qw = euler_to_quaternion(math.pi, 0.0, 0.0)
        assert float(qx) == pytest.approx(1.0, abs=1e-9)
        assert float(qy) == pytest.approx(0.0, abs=1e-9)
        assert float(qz) == pytest.approx(0.0, abs=1e-9)
        assert float(qw) == pytest.approx(0.0, abs=1e-9)

    def test_array_input_produces_array_output(self):
        angles = np.linspace(0, math.pi, 10)
        qx, qy, qz, qw = euler_to_quaternion(angles, np.zeros(10), np.zeros(10))
        assert qx.shape == (10,)
        norms = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
        np.testing.assert_allclose(norms, 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# gps_rad_to_deg
# ---------------------------------------------------------------------------

class TestGpsRadToDeg:
    def test_known_value(self):
        # NCLT GPS origin: lat₀ = 42.293227°, lon₀ = −83.709657°
        lat_rad = np.array([np.radians(42.293227)])
        lon_rad = np.array([np.radians(-83.709657)])
        lat_deg, lon_deg = gps_rad_to_deg(lat_rad, lon_rad)
        assert lat_deg[0] == pytest.approx(42.293227, abs=1e-6)
        assert lon_deg[0] == pytest.approx(-83.709657, abs=1e-6)


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

class TestTimestampHelpers:
    def test_utime_to_ros_stamp_whole_second(self):
        sec, nanosec = utime_to_ros_stamp(1_326_030_975_000_000)  # exact second
        assert sec == 1_326_030_975
        assert nanosec == 0

    def test_utime_to_ros_stamp_subsecond(self):
        # 1_326_030_975_743_450 μs → sec=1326030975, nanosec=743450000
        sec, nanosec = utime_to_ros_stamp(1_326_030_975_743_450)
        assert sec == 1_326_030_975
        assert nanosec == 743_450_000

    def test_utime_to_ns(self):
        us = 1_326_030_975_743_450
        assert utime_to_ns(us) == us * 1000
