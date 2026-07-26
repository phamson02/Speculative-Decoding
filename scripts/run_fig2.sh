#!/usr/bin/env bash
# Reproduce Figure 2 of arXiv 2602.01274 for the Qwen2.5 3B/0.5B pair on
# HumanEval: sweep the fixed draft window, measure the best fixed window and
# the oracle window side by side, then plot both panels.

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-benchmarks/fig2_humaneval_20260726}
GAMMA=${GAMMA:-7}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"

# 1. Which fixed window is the one to beat? (skipped if already measured)
if [ ! -f "$OUT/gamma_sweep.csv" ]; then
    $PY scripts/bench_speculative_windows.py \
        --modes compiled \
        --gammas 1 2 3 4 5 6 7 8 9 10 \
        --full-dataset \
        --output "$OUT/gamma_sweep.csv" 2>&1 | tee "$OUT/gamma_sweep.log"
fi

# 2. The two configurations of panel (b), one process each so neither inherits
#    the other's CUDA graphs. The oracle run also emits panel (a)'s per-step
#    maximum acceptance lengths.
rm -f "$OUT/fig2_configs.csv" "$OUT/fig2_steps.csv"
$PY scripts/bench_fig2_configs.py \
    --config oracle \
    --max-window 64 \
    --block-size 4 \
    --full-dataset \
    --summary-csv "$OUT/fig2_configs.csv" \
    --steps-csv "$OUT/fig2_steps.csv" 2>&1 | tee "$OUT/oracle.log"

$PY scripts/bench_fig2_configs.py \
    --config fixed \
    --gamma "$GAMMA" \
    --full-dataset \
    --summary-csv "$OUT/fig2_configs.csv" \
    --steps-csv "$OUT/fig2_steps.csv" 2>&1 | tee "$OUT/fixed_gamma$GAMMA.log"

# 3. Both panels.
$PY scripts/plot_fig2.py \
    --steps-csv "$OUT/fig2_steps.csv" \
    --summary-csv "$OUT/fig2_configs.csv" \
    --gamma "$GAMMA" \
    --num-steps 150 \
    --ymax 64 \
    --output "$OUT/fig2.png" "$OUT/fig2.pdf"
