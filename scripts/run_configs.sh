#!/usr/bin/env bash
# Measure every decoding configuration on the full HumanEval set under one
# harness: throughput, speedup, acceptance length, forward-pass counts,
# verifier calls and peak GPU memory.
#
# Nothing else may use the GPU while this runs; every number here is a timing.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-benchmarks/configs_humaneval_20260726}
GAMMA=${GAMMA:-7}
# Largest multiple of the block size within the verifier's max_gamma of 50.
ORACLE_CAP=${ORACLE_CAP:-48}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"

SUMMARY="$OUT/configs.csv"
STEPS="$OUT/steps.csv"
rm -f "$SUMMARY" "$STEPS"

run() {
    local name=$1
    shift
    $PY scripts/bench_configs.py \
        --full-dataset \
        --summary-csv "$SUMMARY" \
        --steps-csv "$STEPS" \
        "$@" 2>&1 | tee "$OUT/$name.log"
}

run ar --config ar
run "fixed_gamma$GAMMA" --config fixed --gamma "$GAMMA"
run pacer --config pacer
run "oracle_free_cap$ORACLE_CAP" --config oracle --max-window "$ORACLE_CAP"
run "oracle_charged_cap$ORACLE_CAP" --config oracle-charged --max-window "$ORACLE_CAP"

$PY scripts/report_configs.py --summary-csv "$SUMMARY" --output "$OUT/table.md"
