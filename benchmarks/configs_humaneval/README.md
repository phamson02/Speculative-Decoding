# HumanEval decoding configurations

This benchmark compares five decoding configurations under the same harness:
target-only autoregressive decoding, fixed-window speculative decoding with
\(\gamma=7\), PACER, and oracle policies with and without pre-verifier
overhead.

## Setup

- Target: Qwen2.5-3B-Instruct
- Drafter: Qwen2.5-0.5B-Instruct
- Dataset: all 164 HumanEval completion prompts, without a chat template
- Greedy decoding, at most 512 new tokens, stopping on `<|endoftext|>`
- Block size \(b=4\), compiled `flex_fa4` execution
- Timing excludes prompt prefill
- PACER checkpoint: `pacer/experiments/verifiers/layer1/best.pt`
- PACER policy: \(t_0=0.60\), \(\rho=1.01\), and checkpoint-derived horizon
  \(H=48\)
- Oracle horizon: 48 tokens

Both oracle settings continue through every fully accepted block and compute
the complete first block containing a rejection. The setting with
pre-verifier overhead executes the pre-verifier without using its scores,
thereby making the same oracle decisions as the setting without that overhead.

## Results

| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 107.9 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window \(\gamma=7\) | 234.6 | 2.18× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER-lite (real verifier) | 247.6 | 2.30× | 8.02 | 71,398 | 6,873 | 24,664 | 7,779 |
| Oracle without pre-verifier overhead | 290.0 | 2.69× | 13.35 | 67,181 | 4,267 | 0 | 7,718 |
| Oracle with pre-verifier overhead | 283.1 | 2.62× | 13.35 | 67,181 | 4,267 | 21,004 | 7,811 |

PACER-lite is 5.6% faster than the best fixed-window configuration. The oracle
with pre-verifier overhead is 2.4% slower than the oracle without that
overhead, while PACER-lite trails the latter by 42.3 tokens/s. This attributes
approximately 16% of that gap to pre-verifier computation and 84% to window
decisions.

`configs.csv` contains per-prompt measurements, `table.md` is the generated
summary, and the log files contain the output of each run.

The PACER policy was calibrated on the CodeAlpaca validation split rather than
HumanEval. Related policy and block-size studies are in
`benchmarks/pacer_rho_sweep` and `benchmarks/pacer_block_sweep`.
