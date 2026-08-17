# nclt-localization-demo

ROS2 multi-sensor EKF localization on the University of Michigan
[NCLT dataset](http://robots.engin.umich.edu/nclt/): IMU + wheel odometry +
RTK GPS fused with `robot_localization`, evaluated against SLAM ground truth
over a 93-minute, ~5.5 km campus traverse. Fully Dockerized.

## How it works

NCLT CSV/binary logs are converted to a ROS2 bag (with NED/FRD → ENU/FLU frame
conversion and GPS outlier screening), then replayed through an EKF:

- **Position** from RTK GPS (mode-scaled covariance; degraded mode-2 fixes kept
  but down-weighted), projected to a local frame by `navsat_transform_node`.
- **Forward velocity** from wheel encoders, plus a `vy = 0` pseudo-measurement
  (the nonholonomic constraint that keeps lateral velocity observable).
- **Heading** from gyro yaw rate (short-term) anchored by a decimated,
  declination-corrected magnetometer heading (`/imu/yaw`, ~1 Hz) for absolute
  reference — the combination needed because the gyro drifts (~−145°/hr bias)
  and the magnetometer alone is noisy and disturbance-prone near buildings.

Two interchangeable EKF implementations produce the same `/odometry/filtered`
topic: the `robot_localization` baseline, and a hand-derived custom EKF (see
[Custom EKF](#custom-ekf) below). Accuracy is reported as ATE after a robust
SE(2) trajectory alignment — the odom and ground-truth frames differ by a
rigid transform that must not be counted as error.

![System architecture](docs/figures/system_architecture.svg)

## Results

Full 2012-01-08 session (93.1 min), `robot_localization` baseline vs. the
custom EKF:

| Metric | `robot_localization` baseline | Custom EKF |
|---|---|---|
| Heading RMSE | 13.2° | **6.39°** |
| Gyro bias | not estimated | **estimated, mean −148°/hr** (true ≈ −145°/hr) |
| `vy` max (should be ≈0) | 2.2 m/s | **0.000 m/s** |
| Inlier median / RMSE | 1.88 m / – | **1.68 m / 1.84 m** |
| % inliers | 78% | **80.4%** |
| ATE RMSE (all samples) | **20.2 m** | 25.0 m |
| ATE P99 / max | **79 m / 95.9 m** | 144 m / 163 m |

The custom EKF wins on heading, gyro-bias estimation, nonholonomic behavior,
and bulk position accuracy; it trails on the worst-case tail during one
degraded-RTK stretch (mode flapping between 2 and 3 every ~1 s), where it
follows a slowly-drifting bad fix that no innovation gate catches. See
[Custom EKF](#custom-ekf) for why, and
[docs/notes/heading-estimation-and-imu-bias.md](docs/notes/heading-estimation-and-imu-bias.md)
for the full heading-observability story.

![Trajectory overlay](docs/figures/fig1_trajectory.png)
![Error over time](docs/figures/fig2_error_over_time.png)

## Data

This repo does not include NCLT data. From the
[NCLT dataset page](http://robots.engin.umich.edu/nclt/), download the
`2012-01-08` session:

| Download | Extract to |
|---|---|
| `2012-01-08_sen.tar.gz` (sensor CSVs — GPS, IMU, wheel odometry) | `data/2012-01-08/sensor_data/` |
| `groundtruth_2012-01-08.csv` (SLAM ground truth) | `data/2012-01-08/groundtruth_2012-01-08.csv` |

That's all this pipeline reads. The camera image archive (`lb3.tar.gz`),
Velodyne point clouds (`vel.tar.gz`), and planar-LiDAR (`hokuyo`) data are
**not** used — the bag converter only ever writes `/imu/data`, `/imu/yaw`,
`/odom/wheels`, `/gps/fix`, and `/ground_truth`, so none of them are needed.

## Quickstart

Prerequisites: Docker Desktop, the NCLT data above extracted under
`data/2012-01-08/`, and a Python venv with `pip install -r requirements.txt`
for the evaluation scripts.

```powershell
# 1. Convert NCLT CSVs/binaries to a ROS2 bag
./scripts/convert_bag.ps1 -Rebuild

# 2. Replay the bag through the EKF pipeline (~96 min at real time)
./scripts/run_localization.ps1 -Rebuild

# 3. Compute ATE metrics and generate figures
python scripts/evaluate.py
python scripts/generate_figures.py --gps-csv data/2012-01-08/sensor_data/gps_rtk.csv
```

Bash equivalents (`.sh`) exist for each script. See
[docs/running.md](docs/running.md) for the full walkthrough, including the
custom EKF variant, the data-only sensor audit (`scripts/audit_sensors.py`),
and how to interpret the evaluation output.

## Custom EKF

Alongside the `robot_localization` baseline, this repo also implements a
purpose-built 5-state EKF (`[x, y, psi, v, b_gyro]`) from scratch in pure
NumPy ([src/nclt_tools/nclt_tools/ekf2d.py](src/nclt_tools/nclt_tools/ekf2d.py)),
wired into ROS2 as a drop-in replacement node. It exists because
`robot_localization`'s state vector is fixed and has no gyro-bias state, so
the baseline can only *mask* gyro drift with the magnetometer anchor, not
remove it.

The custom filter instead:

- **Estimates gyro bias online** (`b_gyro`) and subtracts it during
  prediction, made observable through the yaw anchor's cross-covariance.
- **Builds the nonholonomic constraint into the motion model** rather than
  bolting it on as a `vy = 0` measurement — lateral velocity isn't a state
  that can run away.
- **Uses a transparent chi-square gate** with a re-anchor mechanism: after
  sustained GPS rejection, it resets (rather than additively inflates) the
  position covariance so the gate can't permanently lock out good fixes.

It's kept fully separate from the baseline (new node, new launch file — the
`robot_localization` config is untouched) and publishes the same
`/odometry/filtered` topic, so the same evaluation pipeline scores both. Run
it with `./scripts/run_localization_custom.ps1 -Rebuild`; see
[docs/running.md](docs/running.md#optional-the-custom-ekf-instead-of-robot_localization)
for details.

## Tests

```powershell
pytest tests/
```

Covers coordinate-frame conversions (NED↔ENU, FRD↔FLU), magnetometer-stream
decimation, NCLT CSV parsing, GPS outlier screening, robust SE(2) trajectory
alignment, and the custom EKF's predict/update/gating logic.
