#!/usr/bin/env bash
# Runs every 2-D test case with all four schemes. Results go to results/.
set -euo pipefail
cd "$(dirname "$0")"
BIN=./build/euler2d
mkdir -p results
SCHEMES="sw vl kfvs roe"

for s in $SCHEMES; do
  # 1-D tests on the 2-D grid: aligned with the grid and rotated by 45°
  for c in contact_x contact_diag shock_x shock_diag sod_x sod_diag; do
    $BIN --case $c --scheme $s
  done
  $BIN --case sod_diag --scheme $s --order 2

  # genuinely 2-D problems
  $BIN --case oblique   --scheme $s --cfl 0.8
  $BIN --case explosion --scheme $s
  $BIN --case explosion --scheme $s --order 2
  $BIN --case riemann3  --scheme $s
  $BIN --case riemann3  --scheme $s --order 2
  $BIN --case quirk     --scheme $s
  $BIN --case carbuncle --scheme $s
done
