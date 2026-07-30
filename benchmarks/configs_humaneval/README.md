# HumanEval decoding configurations

This benchmark compares five decoding configurations under the same harness:
target-only autoregressive decoding, fixed-window speculative decoding with
\(\gamma=7\), PACER, and free and verifier-charged oracle policies.

## Setup

- Target: Qwen2.5-3B-Instruct
- Drafter: Qwen2.5-0.5B-Instruct
- Dataset: all 164 HumanEval completion prompts, without a chat template
- Greedy decoding, at most 512 new tokens, stopping on `<|endoftext|>`
- Block size \(b=4\), compiled `flex_fa4` execution
- Timing excludes prompt prefill
- PACER checkpoint: `pacer/experiments/verifiers/layer1/best.pt`
- PACER policy: \(t_0=0.65\), \(\rho=1.04\), and checkpoint-derived horizon
  \(H=48\)
- Oracle horizon: 48 tokens

The charged oracle makes the same oracle window decisions as the free oracle
but executes the pre-verifier, isolating its compute overhead.

## Results

| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 107.9 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window \(\gamma=7\) | 234.6 | 2.18× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER | 250.2 | 2.32× | 7.24 | 67,521 | 7,489 | 24,307 | 7,779 |
| Oracle windows (free) | 328.9 | 3.05× | 13.37 | 57,876 | 4,261 | 0 | 7,718 |
| Oracle windows (verifier charged) | 321.6 | 2.98× | 13.37 | 57,876 | 4,261 | 20,576 | 7,907 |

PACER is 6.6% faster than the best fixed-window configuration. The charged
oracle is 2.2% slower than the free oracle, while PACER trails the free oracle
by 78.7 tokens/s. This attributes approximately 9% of that gap to verifier
compute and 91% to policy decisions.

`configs.csv` contains per-prompt measurements, `steps.csv` contains step-level
oracle acceptance lengths, `table.md` is the generated summary, and the log
files contain the output of each run.

The PACER policy was calibrated on the CodeAlpaca validation split rather than
HumanEval. Related policy and block-size studies are in
`benchmarks/pacer_rho_sweep` and `benchmarks/pacer_block_sweep`.
