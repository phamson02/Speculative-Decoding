#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/collect_oracle_acceptance.py \
    --draft-model Qwen/Qwen2.5-0.5B-Instruct \
    --target-model Qwen/Qwen2.5-3B-Instruct \
    --mode compiled \
    --gamma 128 \
    --num-decoding-steps 50 \
    --num-prompts 1
