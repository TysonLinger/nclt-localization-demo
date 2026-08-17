# run_localization_custom.ps1 — Run the full pipeline with the CUSTOM 2D EKF
# (bag replay + custom_ekf localization + evaluation logging) in the ros
# container. Mirror of run_localization.ps1; the robot_localization baseline is
# unaffected (run that with run_localization.ps1).
#
# Usage:
#   ./scripts/run_localization_custom.ps1 [-Session 2012-01-08] [-Rate 1.0] [-Rebuild]
#
# The evaluation CSV lands in docs/figures/evaluation.csv (mounted from
# /figures), and the custom filter's state log (b_gyro trajectory + GPS gate
# stats) in docs/figures/custom_ekf_state.csv. Pass -Rebuild after any change
# under src/ — the node, config, launch files, AND nclt_tools (ekf2d.py) are all
# baked into the ros image at build time.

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

docker compose run --rm ros ros2 launch nclt_localization replay_custom.launch.py `
    "bag_path:=/bags/$Session" `
    "rate:=$Rate"
exit $LASTEXITCODE
