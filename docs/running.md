# Running the Pipeline

Commands are shown for **PowerShell on Windows** (use `;` to chain, not `&&`).
Equivalent bash scripts exist alongside each `.ps1` for Linux/macOS.

## Prerequisites

- Docker Desktop running
- NCLT data extracted to `data/2012-01-08/sensor_data/` (see the main
  [README](../README.md#data) — only `sen.tar.gz` + ground truth are needed;
  Velodyne/camera/planar-LiDAR archives are not read by this pipeline)
- For host-side scripts (audit, evaluation): a venv with
  `pip install numpy matplotlib pytest` and `pip install -e src/nclt_tools`

## Pipeline at a glance

```
data/2012-01-08 ──(1 convert)──▶ bags/2012-01-08 ──(2 replay+EKF)──▶ docs/figures/evaluation.csv
                                                                          │
                                              (3 evaluate / figures) ◀────┘
```

Both Docker images **bake the source in at build time**:

| Image  | Contains (rebuild after changing)                              |
|--------|----------------------------------------------------------------|
| tools  | `src/nclt_tools` (bag converter, GPS screening)                |
| ros    | `src/nclt_localization` (EKF/navsat configs, launch files, evaluation node) + `src/nclt_tools` |

The convenience scripts take a `-Rebuild` switch that rebuilds the right
image before running.

## Step 0 (optional): Sensor audit — no Docker needed

Data-only diagnostics straight from the raw CSVs (magnetometer heading vs
ground truth, GPS implied-speed outlier scan, dead-reckoning baselines,
wheel distance check):

```powershell
python scripts/audit_sensors.py --session data/2012-01-08
```

Writes `docs/figures/fig5_sensor_audit.png`.

## Step 1: Convert NCLT data to a ROS2 bag

```powershell
./scripts/convert_bag.ps1 -Rebuild
```

The bag writer refuses to overwrite an existing bag — move the old one first:

```powershell
Rename-Item bags/2012-01-08 -NewName 2012-01-08_old
```

Healthy output looks like:

```
GPS velocity gate: dropped ~240 fixes (implied speed > 15.0 m/s)
GPS fixes: ~13,600 kept (~2,000 mode-2 with inflated covariance), ~20 post-gap inflated
```

The bag summary should also list a `/imu/yaw` topic at ~1 Hz (~5,600 msgs) —
the decimated, declination-corrected magnetometer heading the EKF fuses as a
weak absolute yaw anchor (see "How heading works" below).

A drop count in the thousands means the velocity gate is cutting into the
receiver's routine jitter band — see `_GPS_MAX_SPEED_MPS` in
`src/nclt_tools/nclt_tools/bag_converter.py`.

## Step 2: Run the EKF localization pipeline

```powershell
./scripts/run_localization.ps1 -Rebuild
```

Replays at real time (~96 min for the full session); `-Rate 2.0` doubles
playback speed (faster rates can stress message queues). Wait for
`process has finished cleanly` from the bag player, then **Ctrl+C**.
The evaluation CSV lands in `docs/figures/evaluation.csv`.

To pass launch arguments manually, note the argument name is `bag_path`
(not `bag`):

```powershell
docker compose run --rm ros ros2 launch nclt_localization replay.launch.py bag_path:=/bags/2012-01-08 rate:=1.0
```

### Optional: the custom EKF instead of `robot_localization`

A second, hand-derived 5-state EKF (`[x, y, psi, v, b_gyro]`) is also fully
implemented, in a separate node from the `robot_localization` baseline above.
It adds an explicit gyro-bias state (`robot_localization`'s state vector has
none) and drops the free lateral-velocity state in favor of building the
nonholonomic constraint directly into the motion model. See
[docs/notes/heading-estimation-and-imu-bias.md](notes/heading-estimation-and-imu-bias.md)
for the full reasoning and the "Custom EKF" section of the main
[README](../README.md) for a head-to-head results table.

```powershell
./scripts/run_localization_custom.ps1 -Rebuild
```

Same evaluation pipeline (step 3) applies — it writes to the same
`docs/figures/evaluation.csv` and additionally logs per-fix gyro-bias and
gate state to `docs/figures/custom_ekf_state.csv`. To compare against the
baseline, run one, copy `evaluation.csv` aside, then run the other.

## Step 3: Evaluate and generate figures

On the host (venv):

```powershell
python scripts/evaluate.py
python scripts/generate_figures.py --gps-csv data/2012-01-08/sensor_data/gps_rtk.csv
python scripts/diagnose_divergence.py --gps-csv data/2012-01-08/sensor_data/gps_rtk.csv
```

Or inside the container (paths are container-side):

```powershell
docker compose run --rm ros bash -c "cd /workspace && python3 scripts/evaluate.py --csv /figures/evaluation.csv && python3 scripts/generate_figures.py --csv /figures/evaluation.csv --outdir /figures --gps-csv /data/2012-01-08/sensor_data/gps_rtk.csv && python3 scripts/diagnose_divergence.py --csv /figures/evaluation.csv --gps-csv /data/2012-01-08/sensor_data/gps_rtk.csv --outdir /figures"
```

Figures are written to `docs/figures/`.

### Reading the evaluation output

- **Robust SE(2) alignment rotation** — the odom frame's orientation offset
  from ENU. With the `/imu/yaw` anchor the EKF tracks true heading, so this is
  now ≈ 0°. It is reported, not counted as error. The alignment is a *robust*
  (inlier-refit) fit, so a localized divergence event cannot drag it; the
  non-robust full-fit rotation is printed alongside for comparison.
- **ATE (robust SE(2)-aligned)** — the headline accuracy numbers, measured over
  all samples. A separate "inliers only" block excludes any diverged segments,
  and translation-only numbers are printed for reference.
- **Heading error** — reported rotation-corrected and raw (now ≈ equal).
- **vy sanity check** — lateral velocity of a differential-drive platform
  should be ~0; the script warns if max |vy| exceeds 2 m/s (the signature
  of an unobserved lateral state running away, or a bad GPS fix being
  snapped to).

### How heading works (and why /imu/yaw exists)

Heading is the hard part of this dataset. Two sources, fused together:

- **Gyro yaw rate** (`/imu/data`, ~48 Hz) carries heading accurately over
  short intervals but has a bias (~−145°/hr measured) and no absolute
  reference — alone it drifts, and it cannot know the true *initial* heading.
- **Magnetometer heading** (`/imu/yaw`, ~1 Hz) is an absolute reference but is
  declination-biased (corrected by +7.43° in the converter) and noisy
  (σ≈11.5°, disturbance excursions near buildings).

The EKF fuses the gyro rate for short-term motion and the decimated, honestly-
weighted (0.04 rad²) magnetometer as a slow absolute anchor. Decimation to
~1 Hz is essential: fusing the magnetometer at 48 Hz treats its correlated
noise as independent and pins heading to the raw magnetometer. Earlier
gyro-only attempts left heading 89° RMSE wrong (the yaw state decoupled from
the GPS-driven position frame); with the anchor it is ~16° RMSE.

### Diagnostic scripts (data-only, no Docker)

- `scripts/diagnose_divergence.py` — top error spikes, GPS dropout
  correlation, and a multi-panel time-series figure (`fig4`).
- `scripts/classify_spikes.py` — for each spike, applies the SE(2) transform
  to the logged GPS too and labels it **GPS-DRIVEN** (a bad fix was accepted)
  vs **DEAD-RECKON** (the EKF left good GPS). Decides whether a spike is a
  measurement problem or a filter problem.
- `scripts/analyze_heading_failure.py` — the five-check yaw/gate/early-GPS
  hypothesis tester used to diagnose the gyro-only heading failure described
  above (`fig6`).
- `scripts/analyze_rtk_accuracy.py` — raw RTK accuracy broken down by `mode`
  flag, joined against `gps_rtk_err.csv`. Note NCLT's `mode` is a 3D-fix-
  quality flag, not the NovAtel RTK solution type — don't read it as "RTK
  fixed vs. float."
- `scripts/trajectory_sources.py` — one trajectory-vs-ground-truth PNG per
  individual sensor source (gyro, magnetometer, wheels, GPS), the visual form
  of the heading-observability argument in
  [docs/notes/heading-estimation-and-imu-bias.md](notes/heading-estimation-and-imu-bias.md).

## Unit tests

```powershell
pytest tests/
```

`test_readers.py` needs the session data under `data/`; `test_transforms.py`,
`test_gps_filtering.py`, `test_alignment.py`, and `test_ekf2d.py` are
self-contained (pure math, no filesystem access).

## Notes

- The `ros` service uses `network_mode: host` so `rviz2` and other
  visualization tools can connect to the host display. This is Linux-native;
  on Docker Desktop for Windows/Mac it's a recent opt-in beta feature, so
  attaching `rviz2` from a Windows host may not work out of the box —
  the rest of the pipeline (bag conversion, EKF, evaluation) is unaffected.
- The `tools` service is a lightweight Python-only container for bag
  conversion (no ROS2). The `ros` service is full ROS2 Humble.
- Paths like `/data`, `/bags`, `/figures` are container paths (mapped via
  docker-compose volumes). Do NOT use `./data` or `./bags` inside container
  commands.
- `scripts/` is mounted read-only into the ros container at
  `/workspace/scripts`, so script edits do not require an image rebuild —
  config/launch/node edits do.
