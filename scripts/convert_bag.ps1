# convert_bag.ps1 — Convert an NCLT session to a ROS2 bag via the tools container.
#
# Usage:
#   ./scripts/convert_bag.ps1 [-Session 2012-01-08] [-Rebuild]
#
# The session directory must exist at data/<Session> (mounted to /data in the
# container). The bag is written to bags/<Session>. Pass -Rebuild after any
# change to src/nclt_tools (the image bakes the package in at build time).

param(
    [string]$Session = '2012-01-08',
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path "data/$Session")) {
    Write-Error "data/$Session not found. Run from the repo root."
}

$bagDir = "bags/$Session"
if (Test-Path $bagDir) {
    Write-Error ("Output bag $bagDir already exists. The bag writer will not " +
                 "overwrite it - move or delete it first, e.g.:`n" +
                 "  Rename-Item $bagDir ${bagDir}_old")
}

if ($Rebuild) {
    docker compose build tools
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

docker compose run --rm tools nclt-convert `
    --session "/data/$Session" `
    --output  "/bags/$Session"
exit $LASTEXITCODE
