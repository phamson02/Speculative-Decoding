# PACER pre-verifier training

This directory contains the data collection, training and calibrating termination for the PACER pre-verifier.

The recorded setup uses:

- target model: `Qwen/Qwen2.5-3B-Instruct`
- draft model: `Qwen/Qwen2.5-0.5B-Instruct`
- source data: `sahil2801/CodeAlpaca-20k`
- maximum draft branch length: 50 tokens
- split seed: 42
- splits: 18,020 train / 1,001 validation / 1,001 test responses

The full packed trajectory dataset occupies roughly 80 GB.

## 1. Collect target responses

Generate a greedy target-model response and retain its exact token IDs for each CodeAlpaca instruction:

```bash
.venv/bin/python -m pacer.collect_target_responses
```

This writes `pacer/codealpaca_qwen2.5_3b_responses.jsonl`. Collection resumes from an existing compatible file; pass `--overwrite` only when intentionally replacing it.

## 2. Collect draft trajectories

Replay the draft model against every target response:

```bash
.venv/bin/python -m pacer.construct_acceptance_labels
```

For each speculative branch, the collector saves the draft hidden states and a binary label for every proposed token. Labels are `1` through the draft-target matching prefix and `0` after the first mismatch. The output is the sharded dataset under `pacer/codealpaca_acceptance_dataset/`:

```text
manifest.json
metadata/shard-*.parquet
features/shard-*.safetensors
```

The default collection uses `max_gamma=50`, 32,768 packed tokens, 64 responses per shard, eight workers, and a 90/5/5 split with seed 42. Reduce `--num-workers` if GPU memory is limited. Complete compatible shards are skipped when collection is resumed.


## 3. Train the pre-verifier

Train the one-layer pre-verifier for five epochs:

```bash
.venv/bin/python -m pacer.train_acceptance_model \
  --num-layers 1 \
  --epochs 5 \
  --output pacer/experiments/verifiers/layer1/best.pt
```

The final decoder block of the draft model initializes the one-layer pre-verifier. Deeper variants clone the corresponding contiguous final draft blocks. Training uses response-level optimization over packed branches, and `best.pt` is selected by the lowest validation binary cross-entropy. Each run also writes `epoch-*.pt`, `latest.pt`, and `metrics.jsonl`.

To reproduce the one-, two-, and four-layer runs together, use:

```bash
scripts/train_verifiers.sh
```

## 4. Calibrate the decoding policy

After selecting and freezing a checkpoint, calibrate the block threshold policy (\(t_0\) and \(\rho\)) on CodeAlpaca validation:

```bash
.venv/bin/python -m pacer.calibrate_policy \
  --checkpoint pacer/experiments/verifiers/layer1/best.pt \
  --block-sizes 4 \
  --output pacer/experiments/verifiers/layer1/policy.json
```
