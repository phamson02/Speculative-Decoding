#!/usr/bin/env bash
# Collect draft acceptance traces on the CodeAlpaca test split, aggregate them
# by relative draft position, and render the report figure.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-benchmarks/acceptance_by_position}
TARGET_RESPONSES=${TARGET_RESPONSES:-pacer/codealpaca_qwen2.5_3b_responses.jsonl}
DRAFT_MODEL=${DRAFT_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
MAX_GAMMA=${MAX_GAMMA:-50}
MAX_RESPONSES=${MAX_RESPONSES:--1}
PY=${PY:-.venv/bin/python}

BRANCHES="$OUT/acceptance_branches.csv"
mkdir -p "$OUT"

if [[ -e "$BRANCHES" ]]; then
    echo "Reusing $BRANCHES"
else
    "$PY" scripts/collect_acceptance_by_position.py \
        --target-responses "$TARGET_RESPONSES" \
        --draft-model "$DRAFT_MODEL" \
        --split test \
        --split-seed 42 \
        --max-gamma "$MAX_GAMMA" \
        --max-responses "$MAX_RESPONSES" \
        --output "$BRANCHES" \
        2>&1 | tee "$OUT/collection.log"
fi

"$PY" scripts/plot_acceptance_by_position.py \
    --input "$BRANCHES" \
    --max-gamma "$MAX_GAMMA" \
    --output-dir "$OUT"
