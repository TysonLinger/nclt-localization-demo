# run_localization.ps1 — Run the full EKF pipeline (bag replay + localization
# + evaluation logging) in the ros container.
#
# Usage:
#   ./scripts/run_localization.ps1 [-Session 2012-01-08] [-Rate 1.0] [-Rebuild]
#
# The evaluation CSV lands in docs/figures/evaluation.csv (mounted from
# /figures). Pass -Rebuild after any change under src/ (configs, launch files,
# and nodes are baked into the image at build time).

param(
    [string]$Session = '2012-01-08',
    [string]$Rate = '1.0',
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path "bags/$Session")) {
    Write-Error "bags/$Session not found - convert the bag first (scripts/convert_bag.ps1)."
}

if ($Rebuild) {
    docker compose build ros
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

docker compose run --rm ros ros2 launch nclt_localization replay.launch.py `
    "bag_path:=/bags/$Session" `
    "rate:=$Rate"
exit $LASTEXITCODE
