"""
analyze_rtk_accuracy.py — How accurate was the raw RTK GPS, by mode?

Data-only: reads the NCLT CSVs directly, no Docker/ROS/bag. This is the clean
measure of RTK accuracy, independent of our EKF: gps_rtk_err.csv holds the
per-fix distance (m) between the RTK fix and the SLAM-fused ground truth, as
computed by the dataset authors. We join it to gps_rtk.csv on utime so we can
break the error down by the GPS mode flag.

IMPORTANT caveat (printed below too): the NCLT `mode` field is a 3D-fix-quality
flag (0=no update, 1=no fix, 2=lat/lon valid, 3=altitude/3D valid). It is NOT
the NovAtel RTK solution type. "mode 3" does NOT mean "RTK fixed-integer
(cm-level) solution" — a meters-level float/DGPS/standalone fix can still report
mode 3. So this is the best honest proxy the dataset gives us for "RTK at its
best," not a guarantee of integer-ambiguity-resolved epochs.

Usage:
    python scripts/analyze_rtk_accuracy.py [--session data/2012-01-08]
"""

import argparse
from pathlib import Path

import numpy as np


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summarize(label, err):
    if len(err) == 0:
        print(f"   {label:<22} (no fixes)")
        return
    print(
        f"   {label:<22} n={len(err):6d}  "
        f"median={np.median(err):7.3f}  mean={np.mean(err):7.3f}  "
        f"p90={pct(err,90):7.3f}  p99={pct(err,99):8.3f}  max={np.max(err):9.3f}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="data/2012-01-08")
    args = ap.parse_args()

    sd = Path(args.session) / "sensor_data"
    err_raw = np.genfromtxt(sd / "gps_rtk_err.csv", delimiter=",")
    rtk_raw = np.genfromtxt(sd / "gps_rtk.csv", delimiter=",")

    # Join error -> mode on utime
    mode_by_ut = {int(r[0]): int(r[1]) for r in rtk_raw}
    ut = err_raw[:, 0].astype(np.int64)
    err = err_raw[:, 1]
    mode = np.array([mode_by_ut.get(int(u), -1) for u in ut])

    finite = np.isfinite(err)
    err, mode = err[finite], mode[finite]

    print("\nRaw RTK GPS accuracy vs. SLAM ground truth (gps_rtk_err.csv)")
    print("All distances in meters.\n")
    print("   {:<22} {}".format("subset", "stats"))
    summarize("ALL fixes", err)
    summarize("mode 3 (best)", err[mode == 3])
    summarize("mode 2", err[mode == 2])
    summarize("mode <2 / unmatched", err[mode < 2])

    m3 = err[mode == 3]
    if len(m3):
        sub_cm = float(np.mean(m3 < 0.10) * 100)
        sub_m = float(np.mean(m3 < 1.0) * 100)
        print()
        print(f"   Of mode-3 fixes: {sub_cm:5.1f}% under 10 cm, "
              f"{sub_m:5.1f}% under 1 m")

    print(
        "\nNote: NCLT `mode` is a 3D-fix-quality flag, not the RTK solution type."
        "\nmode 3 != RTK fixed-integer (cm-level) solution. Treat the mode-3"
        "\nmedian as 'RTK at its best as the dataset labels it,' not a cm-level"
        "\nguarantee.\n"
    )


if __name__ == "__main__":
    main()
