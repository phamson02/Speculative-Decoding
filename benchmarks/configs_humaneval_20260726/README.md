# Decoding configuration comparison — HumanEval

Every decoding configuration measured under one harness on 2026-07-26, so
throughput, forward-pass counts, acceptance length and peak GPU memory are
directly comparable.

- GPU: NVIDIA GeForce RTX 5070 Ti, driver 595.71.05
- PyTorch: 2.13.0+cu130, CUDA runtime 13.0
- Transformers: 5.13.0, flash-attn-4 4.0.0b21, datasets 5.0.0
- Repository HEAD: `f4b21f955d3ce6208711c54dee9264fa63971864` (the benchmark
  scripts were still in the working tree during these runs)
- Target: Qwen2.5-3B-Instruct, drafter: Qwen2.5-0.5B-Instruct
- Dataset: all 164 HumanEval prompts, raw completion stubs (no chat template)
- Greedy decoding, at most 512 new tokens, stopping on `<|endoftext|>`
- Block size 4, every configuration compiled (`flex_fa4` + CUDA graphs)
- Timing excludes prefill for every configuration (`on_prefill_done`)

## Results

| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 108.4 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window γ = 7 | 235.2 | 2.17× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER-lite (real verifier) | 246.2 | 2.27× | 6.37 | 65,768 | 8,429 | 24,816 | 7,441 |
| Oracle windows (free) | 329.6 | 3.04× | 13.37 | 57,876 | 4,261 | 0 | 7,718 |
| Oracle windows (verifier charged) | 322.7 | 2.98× | 13.37 | 57,876 | 4,261 | 20,576 | 7,907 |

Acceptance length is tokens committed per target verification. γ = 7 is the
best fixed window for this pair on HumanEval, from the sweep in
`benchmarks/fig2_humaneval_20260726/gamma_sweep.csv`.

## What the numbers say

**PACER-lite beats the best fixed window by 4.7%** (246.2 vs 235.2 tok/s), and
does so on every count: fewer draft forwards, 13.5% fewer target forwards, and
a longer acceptance length (6.37 vs 5.35) even though it runs at cap 16 against
a fixed window of 7. The margin is larger than the ~2% measured on GSM8K in
`benchmarks/pacer_oracle_fa4_20260719`.

**The bottleneck is decision quality, not verifier compute.** The two oracle
rows run identical windows — their forward counts are identical to the token —
so their throughput gap isolates the cost of carrying a verifier:

- verifier compute: 6.9 tok/s, 2.1% of free-oracle throughput;
- PACER-lite trails the free oracle by 83.4 tok/s, of which 8% is verifier
  compute and 92% is the windows the verifier chooses.

This reproduces the GSM8K decomposition (there: ~8% compute, ~92% decisions) on
a second dataset.

**Peak memory is essentially flat**, 7.2–7.9 GiB, dominated by the two models
and their static caches. The verifier adds ~200 MiB; the cap-48 oracle's larger
target verify buffers add another ~280 MiB.

## Verifier checkpoint and policy

PACER-lite and the charged oracle use
`pacer/experiments/verifier_capacity_20260719/layer1/best.pt` (one layer, epoch
4, test AP 0.786) with `t0 = 0.70, rho = 1.00`, the checkpoint and policy
selected in `benchmarks/verifier_capacity_20260719`. That experiment
deliberately did **not** copy its winner over `pacer/acceptance_verifier.pt`,
which still holds the weaker one-epoch model (test AP 0.767) with a different
operating point (`t0 = 0.60, rho = 1.03`) — so the defaults in
`run_pacer_lite.py` are not the configuration benchmarked here.

`rho = 1.00` means a flat threshold: drafting stops when a block's mean
predicted acceptance falls to `t0`, with no added penalty for longer windows.

The checkpoint and policy were selected on CodeAlpaca validation only; GSM8K and
HumanEval were both held out of that selection. HumanEval completion stubs are
nonetheless a domain shift from CodeAlpaca instructions, so `t0` is not
necessarily at HumanEval's optimum.

### rho sweep on HumanEval

`rho` was re-swept directly on this workload at 0.01 granularity, one timed pass
over all 164 prompts per value, every value sharing one process and one compile
(rho changes no tensor shapes) with a two-prompt untimed burn-in before each:

| rho | 1.00 | 1.01 | 1.02 | 1.03 | 1.04 | 1.05 | 1.06 | 1.07 | 1.08 | 1.09 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 246.41 | 246.64 | 245.32 | 245.45 | 245.05 | 244.36 | 244.83 | 245.66 | 245.49 | 244.65 |
| accept. length | 6.37 | 6.34 | 6.33 | 6.30 | 6.28 | 6.18 | 6.19 | 6.17 | 6.16 | 6.13 |
| draft fwd | 65,768 | 65,950 | 65,153 | 65,267 | 65,015 | 64,956 | 64,971 | 64,865 | 64,506 | 64,397 |
| target fwd | 8,429 | 8,502 | 8,399 | 8,453 | 8,444 | 8,548 | 8,568 | 8,594 | 8,583 | 8,630 |

**rho is not worth tuning at this operating point.** The whole range spans 2.28
tok/s (0.93%), and the nominal best (1.01) beats 1.00 by 0.23 tok/s — inside the
0.15–0.74 tok/s run-to-run spread measured in
`benchmarks/verifier_capacity_20260719`. Throughput is also non-monotone in rho
(1.07 and 1.08 both beat 1.05) while acceptance length is strictly monotone,
which is the noise floor showing through: neighbouring rho values are not
resolvable in a single pass.

Acceptance length is the clean signal, falling 6.37 → 6.13 as rho grows —
the expected mechanism, since a rising threshold cuts windows shorter. That
trades 1,371 fewer draft forwards for 201 more target verifications across the
range, and because the 3B target forward costs far more than the 0.5B draft
forward, the trade is mildly unfavourable. Hence the slight downward drift.

`rho = 1.00` is kept: it matches the original CodeAlpaca selection, nothing in
[1.00, 1.09] improves on it measurably, and a flat threshold is the simpler
policy. The 1.00-versus-1.05 gap does reproduce across processes (246.21 then
246.41; 244.35 then 244.36), so the ~2 tok/s difference between the ends of the
range is real even though the 0.01 steps are not.

Raw per-prompt rows: `benchmarks/pacer_rho_sweep_20260726/rho_sweep.csv`.
Ascending sweep order showed no downward tilt over the 43-minute run, so
thermal drift does not appear to bias it.

## Caveats

- The oracle rows cap windows at 48, not the 64 used for the Figure 2 panels:
  the verifier's draft-position embeddings only index up to `max_gamma = 50`, and
  a larger cap fails as a CUDA device-side assert. `scripts/bench_configs.py`
  now refuses the mismatch with a readable error. The free oracle measured
  329.6 tok/s at cap 48 versus 333.3 at cap 64.
- PACER runs at its tuned cap of 16 while the oracle rows run at 48, so the
  forward-pass columns are not compared at equal window budgets.
- "Oracle" is an upper bound, not a runnable policy: its windows come from a
  match table built by replaying the drafter against the target's own greedy
  output.
- Generated token counts differ slightly across configurations (AR and both
  oracle rows 61,212; fixed 61,841, +1.0%; PACER 62,086, +1.4%). bf16 numerics
  differ between a batched multi-token target forward and a single-token one, so
  greedy argmax occasionally diverges and completions stop at different points.
- Roughly a third of HumanEval prompts never emit `<|endoftext|>` within 512
  tokens and fall into repetition, which the drafter predicts unusually well.
  See `benchmarks/fig2_humaneval_20260726/README.md`.

## Commands

```bash
scripts/run_configs.sh          # all five configurations, then the table

# the rho sweep in the subsection above:
.venv/bin/python scripts/sweep_pacer_rho.py --full-dataset --passes 1 \
    --output benchmarks/pacer_rho_sweep_20260726/rho_sweep.csv

# or individually, appending to the same CSV:
.venv/bin/python scripts/bench_configs.py --config ar --full-dataset \
    --summary-csv benchmarks/configs_humaneval_20260726/configs.csv \
    --steps-csv benchmarks/configs_humaneval_20260726/steps.csv
# ... --config fixed --gamma 7 / --config pacer
# ... --config oracle --max-window 48 / --config oracle-charged --max-window 48

.venv/bin/python scripts/report_configs.py \
    --summary-csv benchmarks/configs_humaneval_20260726/configs.csv \
    --output benchmarks/configs_humaneval_20260726/table.md
```

Per-prompt rows are in `configs.csv`, per-step oracle acceptance lengths in
`steps.csv`, and the full logs beside this file.
