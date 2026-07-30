#!/usr/bin/env bash
# Sweep PACER's block size on HumanEval, one process per value so each gets a
# clean compile. Nothing else may use the GPU while this runs.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-benchmarks/pacer_block_sweep}
BLOCKS=${BLOCKS:-"1 2 3 4 5 6 7"}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"

POLICY="$OUT/calibration.json"
CSV="$OUT/block_sweep.csv"
rm -f "$CSV"

$PY pacer/calibrate_policy.py \
    --block-sizes $BLOCKS \
    --output "$POLICY" 2>&1 | tee "$OUT/calibration.log"

for block in $BLOCKS; do
    $PY scripts/sweep_pacer_block.py \
        --block-size "$block" \
        --policy "$POLICY" \
        --full-dataset \
        --output "$CSV" 2>&1 | tee "$OUT/block$block.log"
done

$PY scripts/sweep_pacer_block.py --report --output "$CSV" | tee "$OUT/table.txt"
