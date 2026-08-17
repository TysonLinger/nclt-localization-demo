#!/usr/bin/env bash
# convert_bag.sh — Convert an NCLT session to a ROS2 bag via the tools container.
#
# Usage:
#   ./scripts/convert_bag.sh [SESSION] [--rebuild]
#
# SESSION defaults to 2012-01-08. The session directory must exist at
# data/<SESSION>. The bag is written to bags/<SESSION>. Pass --rebuild after
# any change to src/nclt_tools (the image bakes the package in at build time).

set -euo pipefail

SESSION="${1:-2012-01-08}"

if [[ ! -d "data/$SESSION" ]]; then
    echo "ERROR: data/$SESSION not found. Run from the repo root." >&2
    exit 1
fi

if [[ -e "bags/$SESSION" ]]; then
    echo "ERROR: bags/$SESSION already exists. The bag writer will not" >&2
    echo "overwrite it — move or delete it first, e.g.:" >&2
    echo "  mv bags/$SESSION bags/${SESSION}_old" >&2
    exit 1
fi

if [[ "${2:-}" == "--rebuild" ]]; then
    docker compose build tools
fi

docker compose run --rm tools nclt-convert \
    --session "/data/$SESSION" \
    --output  "/bags/$SESSION"
