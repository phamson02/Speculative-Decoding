# PACER block-size sweep

This experiment measures rho-terminated PACER on HumanEval while recalibrating
the inference policy for every block size. The pre-verifier checkpoint remains
fixed; only the block size and its validation-selected policy change.

## Method

- Draft model: `Qwen/Qwen2.5-0.5B-Instruct`
- Target model: `Qwen/Qwen2.5-3B-Instruct`
- Pre-verifier: one-layer epoch-4 checkpoint selected by validation BCE
- Calibration data: CodeAlpaca validation split
- Evaluation data: all 164 HumanEval test prompts
- Decoding: greedy, at most 512 new tokens, stop token `<|endoftext|>`
- Execution: compiled FA4 path, one fresh process per block size
- Hardware: NVIDIA GeForce RTX 5070 Ti

For each block size \(b\), calibration uses the largest block-aligned horizon

\[
H_b = \left\lfloor \frac{50}{b} \right\rfloor b.
\]

The grid searches \(t_0\) from 0.10 through 0.90 in steps of 0.05 and \(\rho\)
from 1.01 through 1.20 in steps of 0.01. A candidate is retained only if its
threshold reaches 1 within \(H_b\), and candidates are ranked by window MAE,
then exact-window rate and excess drafting. Branches shorter than \(H_b\) are
excluded; all-accepted branches of sufficient length are retained with
horizon-capped oracle window \(H_b\).

## Validation calibration

| \(b\) | \(H_b\) | \(t_0\) | \(\rho\) | Eligible branches | Window MAE | Exact rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50 | 0.40 | 1.02 | 33,644 | 5.5018 | 0.0775 |
| 2 | 50 | 0.50 | 1.03 | 33,644 | 5.2809 | 0.2036 |
| 3 | 48 | 0.65 | 1.03 | 33,913 | 4.9989 | 0.4096 |
| **4** | **48** | **0.65** | **1.04** | **33,913** | **4.8123** | **0.4877** |
| 5 | 50 | 0.65 | 1.05 | 33,644 | 4.7426 | 0.5439 |
| 6 | 48 | 0.70 | 1.06 | 33,913 | 4.5236 | 0.6203 |
| 7 | 49 | 0.75 | 1.05 | 33,772 | 4.3339 | 0.6893 |

The validation metrics are not directly comparable as a model-quality sweep:
changing \(b\) changes both the block-aligned oracle target and its granularity.
Their purpose is to select a policy independently for each block size.

## HumanEval results

| \(b\) | Tokens/s | Acceptance length | Draft fwd. | Target fwd. | Verifier fwd. | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 238.85 | 7.13 | 67,626 | 7,683 | 75,222 | 8,584 |
| 2 | 247.13 | 7.38 | 68,099 | 7,489 | 41,471 | 8,298 |
| 3 | 247.15 | 6.51 | 65,053 | 8,251 | 29,882 | 7,936 |
| **4** | **248.88** | **7.24** | **67,521** | **7,489** | **24,307** | **7,779** |
| 5 | 247.97 | 7.81 | 71,299 | 7,075 | 21,275 | 7,704 |
| 6 | 245.93 | 7.83 | 72,587 | 7,083 | 19,128 | 7,621 |
| 7 | 245.92 | 7.93 | 73,729 | 6,981 | 17,458 | 7,583 |

Block size 4 is the measured peak. Block sizes 2, 3, and 5 are within
0.91 tokens/s of it, so the central values form a narrow plateau in this
single-pass measurement. Block size 1 is 10.03 tokens/s slower and performs
75,222 verifier forwards. At the other end, block sizes 6 and 7 reduce verifier
and target calls but increase draft work and finish about 2.95 tokens/s below
the peak.

Every target shape was compiled before timing. The harness checked Dynamo's
compiled-frame counter around each timed prompt; no prompt required a discarded
retry.

Generated-token totals range from 61,720 to 62,784 across block sizes. BF16
differences between target query shapes can change close greedy argmax
decisions and subsequent stopping points, so forward-count comparisons include
this at-most-1.7% workload difference.

## Artifacts and command

- `calibration.json`: validation-selected policy and metrics for each block size
- `block_sweep.csv`: 1,148 per-prompt rows, 164 for each block size
- `table.txt`: aggregate benchmark table
- `calibration.log` and `block1.log` through `block7.log`: complete run logs

Run the full calibration and benchmark:

```bash
scripts/run_block_sweep.sh
```

The script writes to `benchmarks/pacer_block_sweep/` and does not create a
timestamped experiment directory.
