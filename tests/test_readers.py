"""
Unit tests for nclt_tools.readers.

Tests verify correct column parsing, unit pass-through, and filtering logic
against hand-checked values from the actual NCLT 2012-01-08 session data.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from nclt_tools.readers import (
    read_ground_truth,
    read_gps_rtk,
    read_imu,
    read_imu_euler,
    read_wheels,
)

# Path to the actual session data (expected to be present in the repo mount)
SESSION = Path("data/2012-01-08")
SENSOR  = SESSION / "sensor_data"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _skip_if_missing(path: Path):
    """Skip a test when the data file is not available (e.g. CI without data)."""
    if not path.exists():
        pytest.skip(f"Data file not found: {path}")


# ---------------------------------------------------------------------------
# read_wheels
# ---------------------------------------------------------------------------

class TestReadWheels:
    def test_first_row_values(self):
        _skip_if_missing(SENSOR / "wheels.csv")
        ts, v_left, v_right = read_wheels(SENSOR / "wheels.csv")

        # First row: 1326030975743450,-0.006024,-0.015060
        assert ts[0] == 1_326_030_975_743_450
        assert v_left[0]  == pytest.approx(-0.006024, rel=1e-5)
        assert v_right[0] == pytest.approx(-0.015060, rel=1e-5)

    def test_shapes_match(self):
        _skip_if_missing(SENSOR / "wheels.csv")
        ts, v_left, v_right = read_wheels(SENSOR / "wheels.csv")
        assert ts.shape == v_left.shape == v_right.shape

    def test_timestamp_dtype(self):
        _skip_if_missing(SENSOR / "wheels.csv")
        ts, _, _ = read_wheels(SENSOR / "wheels.csv")
        assert ts.dtype == np.uint64

    def test_approx_count(self):
        # Session 2012-01-08 has ~235,405 wheel rows
        _skip_if_missing(SENSOR / "wheels.csv")
        ts, _, _ = read_wheels(SENSOR / "wheels.csv")
        assert 230_000 < len(ts) < 250_000

    def test_timestamps_monotonic(self):
        _skip_if_missing(SENSOR / "wheels.csv")
        ts, _, _ = read_wheels(SENSOR / "wheels.csv")
        assert np.all(np.diff(ts.astype(np.int64)) > 0), "Timestamps not strictly increasing"


# ---------------------------------------------------------------------------
# read_imu
# ---------------------------------------------------------------------------

class TestReadImu:
    def test_column_count(self):
        _skip_if_missing(SENSOR / "ms25.csv")
        ts, accel, gyro = read_imu(SENSOR / "ms25.csv")
        assert accel.shape[1] == 3
        assert gyro.shape[1] == 3

    def test_shapes_consistent(self):
        _skip_if_missing(SENSOR / "ms25.csv")
        ts, accel, gyro = read_imu(SENSOR / "ms25.csv")
        assert len(ts) == len(accel) == len(gyro)

    def test_approx_count(self):
        # ~269,979 rows for 2012-01-08
        _skip_if_missing(SENSOR / "ms25.csv")
        ts, accel, _ = read_imu(SENSOR / "ms25.csv")
        assert 260_000 < len(ts) < 280_000

    def test_accel_reasonable_magnitude(self):
        # On a flat surface the accelerometer should measure ~9.8 m/s² (gravity)
        _skip_if_missing(SENSOR / "ms25.csv")
        _, accel, _ = read_imu(SENSOR / "ms25.csv")
        magnitudes = np.linalg.norm(accel, axis=1)
        # Median should be close to gravitational acceleration
        assert 8.0 < float(np.median(magnitudes)) < 12.0


# ---------------------------------------------------------------------------
# read_imu_euler
# ---------------------------------------------------------------------------

class TestReadImuEuler:
    def test_first_row_timestamp(self):
        _skip_if_missing(SENSOR / "ms25_euler.csv")
        ts, roll, pitch, heading = read_imu_euler(SENSOR / "ms25_euler.csv")
        # First timestamp from actual data: 1326030975733214
        assert ts[0] == 1_326_030_975_733_214

    def test_shapes_match(self):
        _skip_if_missing(SENSOR / "ms25_euler.csv")
        ts, roll, pitch, heading = read_imu_euler(SENSOR / "ms25_euler.csv")
        assert ts.shape == roll.shape == pitch.shape == heading.shape

    def test_heading_in_radians(self):
        # Heading values should be in radians: absolute values < 2π
        _skip_if_missing(SENSOR / "ms25_euler.csv")
        _, _, _, heading = read_imu_euler(SENSOR / "ms25_euler.csv")
        assert np.all(np.abs(heading) <= 2 * math.pi + 0.1)

    def test_roll_pitch_small_on_flat_ground(self):
        # Segway on a mostly flat campus — median roll/pitch should be near 0
        _skip_if_missing(SENSOR / "ms25_euler.csv")
        _, roll, pitch, _ = read_imu_euler(SENSOR / "ms25_euler.csv")
        assert abs(float(np.median(roll)))  < 0.2   # within ~11°
        assert abs(float(np.median(pitch))) < 0.2


# ---------------------------------------------------------------------------
# read_gps_rtk
# ---------------------------------------------------------------------------

class TestReadGpsRtk:
    def test_first_valid_row(self):
        _skip_if_missing(SENSOR / "gps_rtk.csv")
        ts, mode, lat, lon, alt = read_gps_rtk(SENSOR / "gps_rtk.csv")
        # First row in file has mode=3 (valid) → should be first returned
        # 1326030975975479,3,7,0.738156056683777,-1.46100913842854,267.941,nan,nan
        assert ts[0] == 1_326_030_975_975_479
        assert lat[0] == pytest.approx(0.738156056683777, rel=1e-8)
        assert lon[0] == pytest.approx(-1.46100913842854, rel=1e-8)
        assert alt[0] == pytest.approx(267.941, rel=1e-4)

    def test_all_modes_valid(self):
        _skip_if_missing(SENSOR / "gps_rtk.csv")
        _, mode, _, _, _ = read_gps_rtk(SENSOR / "gps_rtk.csv")
        # Reader filters to mode >= 2
        assert np.all(mode >= 2)

    def test_lat_lon_in_radians(self):
        # NCLT lat is ~42.3° = ~0.738 rad; lon is ~-83.7° = ~-1.461 rad
        _skip_if_missing(SENSOR / "gps_rtk.csv")
        _, _, lat, lon, _ = read_gps_rtk(SENSOR / "gps_rtk.csv")
        # Values should be consistent with radians, not degrees
        assert np.all(np.abs(lat) < math.pi)
        assert np.all(np.abs(lon) < math.pi)
        # And not consistent with degrees (degrees > π/2 ≈ 1.57 for lat ~42°)
        assert np.median(lat) == pytest.approx(0.738, abs=0.01)

    def test_reasonable_altitude(self):
        # NCLT campus is at ~270 m above sea level
        # Some mode=2 rows have NaN altitude (lat/lon valid, altitude not yet fixed)
        _skip_if_missing(SENSOR / "gps_rtk.csv")
        _, _, _, _, alt = read_gps_rtk(SENSOR / "gps_rtk.csv")
        assert 200.0 < float(np.nanmedian(alt)) < 350.0


# ---------------------------------------------------------------------------
# read_ground_truth
# ---------------------------------------------------------------------------

class TestReadGroundTruth:
    def _gt_path(self):
        paths = list(SESSION.glob("groundtruth_*.csv"))
        if not paths:
            pytest.skip(f"No groundtruth_*.csv found in {SESSION}")
        return paths[0]

    def test_nan_rows_dropped(self):
        p = self._gt_path()
        ts, x, y, z, roll, pitch, heading = read_ground_truth(p)
        # No NaN values should remain
        assert not np.any(np.isnan(x))
        assert not np.any(np.isnan(ts))

    def test_first_row_values(self):
        # First non-NaN row:
        # 1326030975736588, 0.348864..., 0.224259..., 0.585903..., -0.065622..., -0.019856..., -0.024562...
        p = self._gt_path()
        ts, x, y, z, roll, pitch, heading = read_ground_truth(p)
        assert ts[0] == 1_326_030_975_736_588
        assert x[0] == pytest.approx(0.348864473789069, rel=1e-8)
        assert y[0] == pytest.approx(0.224259482191360, rel=1e-8)
        assert z[0] == pytest.approx(0.585903834704165, rel=1e-8)

    def test_position_reasonable(self):
        # All positions should be within a few km of the NCLT GPS origin
        p = self._gt_path()
        ts, x, y, z, _, _, _ = read_ground_truth(p)
        assert np.all(np.abs(x) < 5000)
        assert np.all(np.abs(y) < 5000)

    def test_heading_in_radians(self):
        p = self._gt_path()
        _, _, _, _, _, _, heading = read_ground_truth(p)
        assert np.all(np.abs(heading) <= 2 * math.pi + 0.1)

    def test_timestamps_monotonic(self):
        p = self._gt_path()
        ts, *_ = read_ground_truth(p)
        assert np.all(np.diff(ts.astype(np.int64)) > 0), "Ground truth timestamps not strictly increasing"
