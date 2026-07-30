#!/usr/bin/env bash
# Measure every decoding configuration on the full HumanEval set under one
# harness: throughput, speedup, acceptance length, forward-pass counts,
# verifier calls and peak GPU memory.
#
# Nothing else may use the GPU while this runs; every number here is a timing.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-benchmarks/configs_humaneval}
GAMMA=${GAMMA:-7}
BLOCK_SIZE=${BLOCK_SIZE:-4}
THRESHOLD=${THRESHOLD:-0.65}
RHO=${RHO:-1.04}
VERIFIER=${VERIFIER:-pacer/experiments/verifiers/layer1/best.pt}
# Largest multiple of the block size within the verifier's max_gamma of 50.
ORACLE_CAP=${ORACLE_CAP:-48}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"

SUMMARY="$OUT/configs.csv"
STEPS="$OUT/steps.csv"
if [[ -e "$SUMMARY" || -e "$STEPS" ]]; then
    echo "$OUT already contains benchmark CSVs; remove them before rerunning" >&2
    exit 1
fi

run() {
    local name=$1
    shift
    "$PY" scripts/bench_configs.py \
        --full-dataset \
        --summary-csv "$SUMMARY" \
        --steps-csv "$STEPS" \
        "$@" 2>&1 | tee "$OUT/$name.log"
}

run ar --config ar
run "fixed_gamma$GAMMA" --config fixed --gamma "$GAMMA"
run pacer --config pacer \
    --verifier "$VERIFIER" \
    --block-size "$BLOCK_SIZE" \
    --threshold "$THRESHOLD" \
    --rho "$RHO"
run "oracle_free_cap$ORACLE_CAP" --config oracle --max-window "$ORACLE_CAP"
run "oracle_charged_cap$ORACLE_CAP" \
    --config oracle-charged \
    --verifier "$VERIFIER" \
    --block-size "$BLOCK_SIZE" \
    --max-window "$ORACLE_CAP"

"$PY" scripts/report_configs.py \
    --summary-csv "$SUMMARY" \
    --output "$OUT/table.md"
