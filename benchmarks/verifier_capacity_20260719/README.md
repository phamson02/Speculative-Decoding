# Verifier epoch and capacity sweep

Run on 2026-07-19 with the compiled FA4 runtime. The experiment used the
existing CodeAlpaca trajectory dataset (18,020 train / 1,001 validation /
1,001 test responses) and trained verifier depths 1, 2, and 4 for five epochs.
Every depth clones the final contiguous Qwen2.5-0.5B draft-model layers.

Checkpoint and policy selection used CodeAlpaca validation only. The policy
sweep used block size 4, `t0` from 0.10 through 0.90 in steps of 0.05, and
`rho` in 1.00, 1.03, and 1.06. GSM8K was reserved for the compiled end-to-end
comparison.

## Selected checkpoints

| Layers | Parameters | Epoch | Val AP | Test AP | Cap-16 window MAE | Exact window | Early tokens | Excess tokens | Policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 14,958,977 | 4 | 0.7832 | 0.7859 | 2.523 | 0.573 | 1.712 | 0.811 | `t0=0.70, rho=1.00` |
| 2 | 29,871,361 | 4 | 0.7896 | 0.7952 | 2.497 | 0.578 | 1.625 | 0.872 | `t0=0.70, rho=1.00` |
| 4 | 59,696,129 | 5 | 0.7901 | 0.7960 | 2.505 | 0.583 | 1.653 | 0.853 | `t0=0.75, rho=1.00` |

The original one-epoch checkpoint had validation AP 0.7608. Its replicated
cap-16 throughput was 214.3 tok/s; the repeated baseline below measured
215.03 tok/s.

## Compiled GSM8K screen

First 20 GSM8K test prompts, 512 maximum new tokens, block size 4:

| Layers | Cap | Real PACER | Charged oracle | Free oracle | Acceptance | Mean window | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 221.7 | 288.0 | 294.7 | 0.71 | 9.8 | 11/20 |
| 2 | 16 | 220.9 | 284.7 | 294.7 | 0.71 | 9.8 | 10/20 |
| 4 | 16 | 211.2 | 278.4 | 294.7 | 0.68 | 10.9 | 11/20 |
| 1 | 32 | 222.6 | 303.0 | 310.3 | 0.69 | 11.0 | 11/20 |
| 2 | 32 | 218.7 | 298.9 | 310.3 | 0.69 | 11.1 | 11/20 |
| 4 | 32 | 204.7 | 294.1 | 310.3 | 0.64 | 13.2 | 12/20 |

Cap-16 gap decomposition:

| Layers | Verifier compute | Decision gap | Total gap | Compute share |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.7 tok/s | 66.3 tok/s | 73.0 tok/s | 9.2% |
| 2 | 10.0 tok/s | 63.8 tok/s | 73.8 tok/s | 13.6% |
| 4 | 16.3 tok/s | 67.2 tok/s | 83.5 tok/s | 19.5% |

Two layers improve the decision component by 2.5 tok/s relative to one layer,
but add 3.3 tok/s of verifier cost, for a net 0.8 tok/s regression. Four
layers improve offline AP but do not improve GSM8K decisions and add still
more compute. One layer is therefore the best capacity at this operating
point.

## Repeated promotion comparison

Three independent compiled process runs at cap 16:

| Checkpoint | Runs (tok/s) | Mean | Sample standard deviation | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Original one epoch (`t0=0.60, rho=1.03`) | 215.3, 215.6, 214.2 | 215.03 | 0.74 | 11/20 each |
| One layer, epoch 4 (`t0=0.70, rho=1.00`) | 222.4, 222.5, 222.7 | 222.53 | 0.15 | 11/20 each |

The selected one-layer checkpoint improves mean throughput by 3.49%.

## Token-identity warning

The experimental checkpoint was not copied over `pacer/acceptance_verifier.pt`.
The compiled selected verifier and compiled target-only AR matched exact full
token sequences on only 7/20 prompts. The old and new compiled PACER policies
matched each other on 11/20 full sequences, despite producing the same
extracted answer on all 20 prompts. An eager SDPA target-AR comparison also
matched 7/20.

The first mismatches occur after different target query shapes and then
cascade through greedy generation. This experiment therefore establishes a
throughput improvement, but it does not satisfy an exact-token promotion gate.

## Commands

Reproduce all three training runs:

```bash
scripts/train_verifiers.sh
```

Set `OUT` to train alongside existing checkpoints, for example
`OUT=pacer/experiments/verifiers_reproduced scripts/train_verifiers.sh`.

Training one capacity:

```bash
.venv/bin/python -m pacer.train_acceptance_model \
  --num-layers 1 --epochs 5 \
  --output pacer/experiments/verifiers/layer1/best.pt
```

Real PACER and charged-oracle examples:

```bash
.venv/bin/python run_pacer_lite.py \
  --compile --dataset gsm8k --num-prompts 20 --max-new-tokens 512 \
  --block-size 4 --max-window 16 --threshold 0.70 --rho 1.00 \
  --verifier pacer/experiments/verifiers/layer1/best.pt

.venv/bin/python run_oracle_spec.py \
  --compile --dataset gsm8k --num-prompts 20 --max-new-tokens 512 \
  --block-size 4 --max-window 16 \
  --verifier pacer/experiments/verifiers/layer1/best.pt
```

Full raw logs, per-epoch metrics, selected checkpoints, and token-ID comparison
artifacts remain in this directory and under
`pacer/experiments/verifiers/` locally.
