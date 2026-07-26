# Figure 2 replication — fixed vs optimal draft window

Reproduction of Figure 2 of [arXiv 2602.01274](https://arxiv.org/html/2602.01274)
for this repo's model pair. The paper measured DeepSeek-Coder 1.3B/33B; only the
qualitative claim transfers, not the absolute numbers.

Run on 2026-07-26.

- GPU: NVIDIA GeForce RTX 5070 Ti, driver 595.71.05
- PyTorch: 2.13.0+cu130, CUDA runtime 13.0
- Transformers: 5.13.0, flash-attn-4 4.0.0b21, datasets 5.0.0
- Repository HEAD: `f4b21f955d3ce6208711c54dee9264fa63971864` (Figure 2 scripts
  were still in the working tree during these runs)
- Target: Qwen2.5-3B-Instruct, drafter: Qwen2.5-0.5B-Instruct
- Dataset: all 164 HumanEval prompts, raw completion stubs (no chat template)
- Greedy decoding, at most 512 new tokens, block size 4, all runs `--compile`
- Timing excludes prefill for every configuration (`on_prefill_done`)

`fig2.png` / `fig2.pdf` hold both panels.

## A stopping-rule correction

Earlier HumanEval runs in this repo (`benchmarks/speculative_windows.csv`)
stopped on `tokenizer.eos_token_id`, which for Qwen2.5-Instruct is `<|im_end|>`
(151645). Raw completion stubs never emit it — they end with `<|endoftext|>`
(151643) — so every prompt ran to the full 512-token budget. HumanEval/0's real
completion is 57 tokens; the remaining 455 were the model re-emitting the same
commented block over and over, which the drafter predicts perfectly (single
steps with 291- and 501-token acceptance runs).

All runs here stop on `<|endoftext|>` via the new `--stop-token` flag, which
drops the benchmark from 83,968 to 61,841 generated tokens. Roughly a third of
the prompts still reach the 512-token cap without terminating, so some
repetition remains in the workload.

## Panel (b): fixed window vs optimal window

Whole dataset, one row per configuration:

| | Fixed γ = 7 | Optimal γ⋆ | Change |
| --- | ---: | ---: | ---: |
| Tokens/s | 234.5 | 333.3 | **+42.1%** |
| # Draft forwards | 68,215 | 58,061 | −14.9% |
| # Target forwards | 9,745 | 4,069 | −58.2% |
| Acceptance length τ | 5.35 | 14.04 | +162% |
| Decode seconds | 263.7 | 183.6 | −30.4% |

The paper's own panel (b) moves the same way — draft −17.6%, target −62.3%,
throughput +40.5% — so the mechanism replicates closely even though this pair is
3B/0.5B rather than 33B/1.3B and runs an order of magnitude faster in absolute
tokens/s.

Autoregressive baseline for reference: 108.2 tok/s, so fixed γ = 7 is 2.17× and
the oracle 3.08×.

The two configurations generate 61,841 and 61,212 tokens respectively (1.0%
apart) rather than identical text: bf16 numerics differ between a batched
γ+1-token target forward and a single-token one, so greedy argmax occasionally
diverges and the completions stop at slightly different points.

## The fixed window to beat: γ = 7

`gamma_sweep.csv`, compiled, full dataset, corrected stopping rule:

| γ | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| tok/s | 148.2 | 179.9 | 207.2 | 219.5 | 226.3 | 232.0 | **233.4** | 232.9 | 230.0 | 229.4 |
| accept. rate | .931 | .897 | .865 | .836 | .810 | .787 | .760 | .736 | .717 | .695 |

The optimum is interior, so γ = 7 is the paper's γ = 9 analogue here. The
independent γ = 7 measurement in `fig2_configs.csv` lands at 234.5 tok/s, 0.5%
from the sweep.

## Panel (a): how often is one window right?

Maximum acceptance length L_A⋆ per decoding step, over the 3,674 oracle steps of
the whole dataset:

| statistic | value |
| --- | ---: |
| mean | 15.70 |
| median | 3 |
| 90th percentile | 33 |
| max | 505 |
| steps where L_A⋆ = 7 exactly | **3.0%** |
| steps where L_A⋆ > 7 | 33.8% |
| steps where L_A⋆ > 32 | 10.2% |

The best fixed window is exactly right on 3% of steps: on 62% of them it drafts
tokens the target will throw away, and on 34% it stops short of what the drafter
could have carried. Panel (a) shows the first 150 steps in dataset order, with
faint separators at task boundaries; the y-axis is clipped at 64 and bars above
it carry their value as a label.

## Caveats

- "Optimal" is an oracle upper bound, not a runnable policy: its windows come
  from a match table built by replaying the drafter against the target's own
  greedy output, and it carries no window-predictor cost. PACER's verifier cost
  is quantified separately in `benchmarks/pacer_oracle_fa4_20260719`.
- Panel (a) plots uncapped L_A⋆, while the timed oracle run caps windows at 64
  (174 of its steps hit the cap) and pads target verify shapes up to the next
  multiple of block size 4. Its throughput is therefore slightly pessimistic
  against a truly unbounded, unbucketed optimum.
- Long acceptance runs (the 100+ bars) come mostly from prompts that never emit
  `<|endoftext|>` and fall into repetition, where the drafter tracks the target
  perfectly. They are real decoding behaviour for this pair, not a measurement
  artifact, but they are why the mean L_A⋆ (15.7) sits so far above the median (3).

## Commands

```bash
# Full pipeline (sweep, both configurations, both panels):
scripts/run_fig2.sh

# or individually:
.venv/bin/python scripts/bench_speculative_windows.py --modes compiled \
    --gammas 1 2 3 4 5 6 7 8 9 10 --full-dataset \
    --output benchmarks/fig2_humaneval_20260726/gamma_sweep.csv

.venv/bin/python scripts/bench_fig2_configs.py --config oracle --max-window 64 \
    --block-size 4 --full-dataset \
    --summary-csv benchmarks/fig2_humaneval_20260726/fig2_configs.csv \
    --steps-csv benchmarks/fig2_humaneval_20260726/fig2_steps.csv

.venv/bin/python scripts/bench_fig2_configs.py --config fixed --gamma 7 \
    --full-dataset \
    --summary-csv benchmarks/fig2_humaneval_20260726/fig2_configs.csv \
    --steps-csv benchmarks/fig2_humaneval_20260726/fig2_steps.csv

.venv/bin/python scripts/plot_fig2.py \
    --steps-csv benchmarks/fig2_humaneval_20260726/fig2_steps.csv \
    --summary-csv benchmarks/fig2_humaneval_20260726/fig2_configs.csv \
    --gamma 7 --num-steps 150 --ymax 64 \
    --output benchmarks/fig2_humaneval_20260726/fig2.png \
             benchmarks/fig2_humaneval_20260726/fig2.pdf
```

The corresponding logs are stored beside this file.
