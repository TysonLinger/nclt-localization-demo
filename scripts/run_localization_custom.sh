#!/usr/bin/env bash
# run_localization_custom.sh — Run the full pipeline with the CUSTOM 2D EKF
# (bag replay + custom_ekf localization + evaluation logging) in the ros
# container. Mirror of run_localization.sh; the robot_localization baseline is
# unaffected (run that with run_localization.sh).
#
# Usage:
#   ./scripts/run_localization_custom.sh [SESSION] [RATE] [--rebuild]
#
# SESSION defaults to 2012-01-08, RATE to 1.0. The evaluation CSV lands in
# docs/figures/evaluation.csv (mounted from /figures), and the custom filter's
# state log (b_gyro trajectory + GPS gate stats) in
# docs/figures/custom_ekf_state.csv. Pass --rebuild after any change under src/
# — the node, config, launch files, AND nclt_tools (ekf2d.py) are all baked
# into the ros image at build time.

set -euo pipefail

SESSION="${1:-2012-01-08}"
RATE="${2:-1.0}"

if [[ ! -d "bags/$SESSION" ]]; then
    echo "ERROR: bags/$SESSION not found — convert the bag first (scripts/convert_bag.sh)." >&2
    exit 1
fi

if [[ "${3:-}" == "--rebuild" ]]; then
    docker compose build ros
fi

docker compose run --rm ros ros2 launch nclt_localization replay_custom.launch.py \
    "bag_path:=/bags/$SESSION" \
    "rate:=$RATE"
