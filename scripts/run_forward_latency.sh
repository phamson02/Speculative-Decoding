#!/usr/bin/env bash
# Benchmark model's forward latency and regenerate benchmarks/forward_latency.png.
# Extra arguments are passed to bench_forward.py, for example:
#   ./scripts/run_forward_latency.sh --modes eager --batch-sizes 1 8 64
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/bench_forward_latency.py --model Qwen/Qwen2.5-0.5B-Instruct --label 0.5B --modes eager "$@"
python scripts/bench_forward_latency.py --model Qwen/Qwen2.5-3B-Instruct --label 3B --modes eager "$@"

python scripts/bench_forward_latency.py --model Qwen/Qwen2.5-0.5B-Instruct --label 0.5B --modes compiled "$@"
python scripts/bench_forward_latency.py --model Qwen/Qwen2.5-3B-Instruct --label 3B --modes compiled "$@"

python scripts/plot_forward_latency.py
