#!/usr/bin/env bash
# run_localization.sh — Run the full EKF pipeline (bag replay + localization
# + evaluation logging) in the ros container.
#
# Usage:
#   ./scripts/run_localization.sh [SESSION] [RATE] [--rebuild]
#
# SESSION defaults to 2012-01-08, RATE to 1.0. The evaluation CSV lands in
# docs/figures/evaluation.csv (mounted from /figures). Pass --rebuild after
# any change under src/ (configs, launch files, and nodes are baked into the
# image at build time).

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

docker compose run --rm ros ros2 launch nclt_localization replay.launch.py \
    "bag_path:=/bags/$SESSION" \
    "rate:=$RATE"
