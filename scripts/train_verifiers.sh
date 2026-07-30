#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT=${OUT:-pacer/experiments/verifiers}
PY=${PY:-.venv/bin/python}
DATASET=${DATASET:-pacer/codealpaca_acceptance_dataset}

for layers in 1 2 4; do
    if [[ -e "$OUT/layer$layers" ]]; then
        echo "$OUT/layer$layers already exists; choose an empty OUT directory" >&2
        exit 1
    fi
done

for layers in 1 2 4; do
    layer_out="$OUT/layer$layers"
    mkdir -p "$layer_out"
    "$PY" -m pacer.train_acceptance_model \
        --dataset "$DATASET" \
        --draft-model Qwen/Qwen2.5-0.5B-Instruct \
        --max-gamma 50 \
        --max-packed-tokens 32768 \
        --draft-layer -1 \
        --num-layers "$layers" \
        --epochs 5 \
        --learning-rate 1e-4 \
        --seed 42 \
        --output "$layer_out/best.pt" \
        2>&1 | tee "$layer_out/train.log"
done
