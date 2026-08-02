#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
dataset=${1:-humaneval}
if [[ "$dataset" != humaneval && "$dataset" != gsm8k ]]; then
    echo "usage: $0 [humaneval|gsm8k]" >&2
    exit 2
fi

output="benchmarks/pacer_rho_sweep/$dataset"
threshold=${THRESHOLD:-0.60}
block_size=${BLOCK_SIZE:-4}
mkdir -p "$output"

if [[ -e "$output/rho_sweep.csv" ]]; then
    echo "$output/rho_sweep.csv already exists; remove it before rerunning" >&2
    exit 1
fi

.venv/bin/python scripts/sweep_pacer_rho.py \
    --dataset "$dataset" \
    --full-dataset \
    --passes 1 \
    --threshold "$threshold" \
    --block-size "$block_size" \
    --output "$output/rho_sweep.csv" \
    2>&1 | tee "$output/rho_sweep.log"
