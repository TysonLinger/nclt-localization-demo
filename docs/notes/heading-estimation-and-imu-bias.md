# Study Notes — Heading Estimation, IMU Bias, and Why Sensor Choice Matters

These are explanatory notes (not run instructions) about the hardest part of
this project: estimating **heading (yaw)**. They capture the reasoning behind
the design so it can be revisited later. Numbers come from the NCLT 2012-01-08
session (`scripts/audit_sensors.py`, `scripts/analyze_heading_failure.py`).

---

## 1. Why heading is the hard part

Position is easy here: RTK GPS gives absolute position directly. Heading has
**no single trustworthy absolute sensor**, and heading error is insidious —
the filter dead-reckons velocity as `(v·cosψ, v·sinψ)`, so a wrong yaw ψ sends
position the *wrong direction* between GPS fixes. In an early gyro-only
configuration, a heading that was ~91° wrong produced 766 m position
excursions even though the GPS itself was fine.

The key concept is **observability**: a state is observable only if some
measurement constrains it. Yaw is the problem child because most of our sensors
don't constrain it.

---

## 2. What each sensor tells you about heading

| Sensor | Gives | Constrains heading? | Catch |
|---|---|---|---|
| **Gyroscope** (z axis) | yaw *rate* (rad/s) | Only its *change*, not absolute | Has a **bias**: integrating a constant rate offset makes yaw drift. Measured here: ~**−145°/hr**. |
| **Accelerometer** | gravity direction | **No** — only roll & pitch (tilt) | Gravity is vertical; it says nothing about which way is North. |
| **Magnetometer** | magnetic North | **Yes**, absolute | Declination-biased (**−7.43°** measured) and disturbance-prone near buildings/vehicles (**excursions to ~93°**, σ≈11.5°). |
| **RTK GPS** | absolute position | **Indirectly** — heading = direction of motion over a trajectory | Only works while *moving*; says nothing when stationary. |
| **Wheel odometry** | forward speed | No (but enables the nonholonomic `vy=0` constraint) | Scale/slip errors (~5% here). |

Two takeaways:

1. **The gyro alone cannot do it.** It measures *rate*, so it never knows the
   true *initial* heading, and its bias makes it drift without bound. It's
   excellent over **short** intervals (seconds) and useless over **long** ones.
2. **The only absolute heading references are the magnetometer and GPS-motion** —
   and on this dataset the magnetometer is unreliable, while GPS-motion is
   reliable but only when moving.

The classic strategy: **let the gyro carry heading short-term, and anchor it
with an absolute reference long-term.** The whole design question is *which*
absolute reference, and *how much* to trust it.

---

## 3. Gyro bias, and what "removing" it really requires

A gyro's measured rate is `ω_meas = ω_true + b + noise`, where `b` is a slowly
varying **bias**. Integrating: `ψ(t) = ψ₀ + ∫ω_true + b·t + …`. The `b·t` term
is the drift — linear in time, so over 93 min a small bias becomes a huge
heading error (−145°/hr × 1.5 hr ≈ −225° here).

To *remove* bias you must **estimate `b`**, and you can only estimate it where
heading is observable — i.e. where you have an absolute reference to compare
against. **No absolute reference → bias on that axis is unobservable → it cannot
be removed.** This single fact explains everything below.

---

## 4. Why IMU-only "pre-filter" nodes don't solve *our* problem

A common ROS recommendation is to run raw IMU through an orientation pre-filter
like **`imu_filter_madgwick`** or **`imu_complementary_filter`** (the `imu_tools`
package) before the EKF. These fuse gyro + accelerometer (+ optionally
magnetometer) into a clean orientation quaternion and *do* estimate gyro bias.
So why not use one here?

Because they estimate bias **only on axes that have an absolute reference**, and
they have access to only two:

- **Accelerometer → gravity → constrains roll & pitch.** So they correct gyro
  bias on roll/pitch. *We don't need this* — the robot is on flat ground and
  `two_d_mode` already pins roll/pitch.
- **Magnetometer → North → constrains yaw.** This is the *only* way these
  filters can touch yaw bias.

Therefore:

- **Without a magnetometer**, a Madgwick/complementary filter **cannot observe
  or correct yaw bias at all** — yaw still drifts at the full gyro bias rate. It
  cleans up exactly the axes we don't care about.
- **With a magnetometer**, it corrects yaw by trusting the magnetometer at full
  rate — which is precisely the sensor we must *not* trust here (declination
  bias + ~93° disturbance excursions). It has no model for spatially varying
  magnetic disturbance, so it tracks the excursions. This recreates the same
  failure mode as the early gyro-only design (heading pinned to a noisy
  magnetometer).

And crucially: **an IMU-only filter never sees GPS.** It structurally cannot use
the robot's actual direction of motion — our *best* heading reference — because
it only has the IMU on its inputs.

So these nodes are good general advice for a robot with a **trustworthy
magnetometer** that wants clean orientation off raw IMU. They target a different
situation than ours (yaw-only problem, unreliable magnetometer, GPS available).
They're not *wrong* — just aimed elsewhere.

---

## 5. What we actually do (the robot_localization baseline)

A two-part heading strategy, both fused inside the EKF:

- **Gyro yaw rate** (`/imu/data`, ~48 Hz) carries heading short-term.
- **Decimated, declination-corrected magnetometer yaw** (`/imu/yaw`, ~1 Hz,
  variance 0.04 rad²) is a *weak* absolute anchor.

Two deliberate choices make the noisy magnetometer usable:

1. **Declination correction** (+7.43°) removes the constant bias.
2. **Decimation to ~1 Hz + honest variance.** Fusing the magnetometer at 48 Hz
   treats its *correlated* noise as 48 independent samples, making the filter
   ~48× too confident and pinning heading to the raw magnetometer. At 1 Hz with
   a realistic variance, it only *nudges* the gyro-carried heading.

Result: heading RMSE went from **89° (gyro-only) → ~13°**. GPS also helps
indirectly via cross-covariance (position over motion), but weakly.

This is, in effect, a hand-tuned, conservative version of "fuse gyro + mag for
heading" — we just control the magnetometer's influence tightly.

### Its ceiling
`robot_localization`'s state vector is **fixed** and has **no gyro-bias state**:
`[x, y, z, roll, pitch, yaw, vx, vy, vz, vroll, vpitch, vyaw, ax, ay, az]`. We
can't ask it to estimate and subtract the gyro bias — there's nowhere to store
that estimate. Parameters tune *how much to trust each input*; they cannot *add
a quantity to estimate*, change the gating logic, or alter the motion model.
So we *mask* the bias with the magnetometer rather than *removing* it — a
tug-of-war between a drifting gyro and a noisy magnetometer.

The other structural limits we hit:
- **Scalar Mahalanobis gate.** A single threshold can't tell "bad fix" from
  "good fix that looks bad because my prediction drifted." Too loose → bad GPS
  accepted (spikes); too tight → good GPS rejected after a drift (lockout). On
  the degraded 64–72 min RTK stretch there is no scalar value that wins.
- **Generic 3D model.** The nonholonomic constraint is bolted on via a `vy=0`
  pseudo-measurement instead of being built into the equations.

---

## 6. Why a custom EKF is the principled fix

A purpose-built filter with state `[x, y, ψ, v, b_gyro]`:

- **Estimates the gyro bias online** (`b_gyro`) and subtracts it in the
  prediction: `ψ += (ω_gyro − b_gyro)·dt`. The bias becomes **observable through
  GPS** — the robot's actual heading-of-motion reveals true heading independent
  of the magnetometer — with the weak magnetometer anchor as backup. This is the
  thing no IMU-only pre-filter can do, because it requires position.
- **Builds in the nonholonomic constraint** (lateral velocity modeled as 0, not
  a free state that can run away).
- **Uses a transparent chi-square gate** we can inspect per measurement, and can
  inflate covariance during sustained rejection so the gate self-reopens (no
  permanent lockout), and dead-reckon *well* through bad-GPS clusters because
  heading stays honest.

It stays **separate** from the working baseline (new node + launch file; the
robot_localization config is untouched), publishes the same `/odometry/filtered`
so the evaluation pipeline is unchanged, and the baseline remains the reference
comparison. Falling back is just "run the other launch file."

---

## 7. One-page summary

- Heading is hard because no single sensor gives trustworthy absolute yaw.
- Gyro = great short-term, drifts long-term (bias). Accelerometer = tilt only,
  not yaw. Magnetometer = absolute yaw but noisy/biased here. GPS = absolute
  position, and absolute heading *only while moving*.
- Removing gyro bias **requires an absolute heading reference**; without one the
  bias on that axis is unobservable.
- IMU-only pre-filters (Madgwick/complementary) correct yaw bias **only via the
  magnetometer**, can't use GPS, and so don't fit a yaw-only problem with a bad
  magnetometer.
- Our baseline: gyro rate + a *weak, decimated, declination-corrected*
  magnetometer anchor → heading 89°→13°. Good, but `robot_localization` has no
  bias state and a scalar gate that can't handle the worst RTK stretch.
- The custom EKF adds a **gyro-bias state observable through GPS** plus a
  transparent adaptive gate — removing the bias instead of masking it.
