#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/bench_speculative_windows.py \
    --draft-model Qwen/Qwen2.5-0.5B-Instruct \
    --target-model Qwen/Qwen2.5-3B-Instruct \
    --modes eager \
    --gammas 1 2 3 4 5 6 7 8 9 10 \
    --full-dataset

python scripts/bench_speculative_windows.py \
    --draft-model Qwen/Qwen2.5-0.5B-Instruct \
    --target-model Qwen/Qwen2.5-3B-Instruct \
    --modes compiled \
    --gammas 1 2 3 4 5 6 7 8 9 10 \
    --full-dataset
