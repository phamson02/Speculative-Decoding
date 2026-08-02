# Speculative Decoding

Minimal research implementations for comparing greedy autoregressive decoding, fixed-window speculative decoding, PACER blockwise pre-verification, and an oracle upper bound. The default model pair is:

- target: `Qwen/Qwen2.5-3B-Instruct`
- drafter: `Qwen/Qwen2.5-0.5B-Instruct`

All generation paths are greedy (`argmax`); there is no sampling or repetition penalty.

## Entry points

| Script | Purpose |
| --- | --- |
| `run_baseline_ar.py` | Target-only autoregressive baseline |
| `run_spec_decode.py` | Fixed draft window of `gamma` tokens |
| `run_pacer_lite.py` | Learned PACER pre-verifier chooses the draft window block by block |
| `run_oracle_spec.py` | Token-level oracle windows used for the Figure 2 upper bound |
| `run_oracle_pacer.py` | Perfect PACER block selection, with optional pre-verifier overhead |

Each runner accepts either one chat prompt or the GSM8K test set. Run `python <script> --help` for its complete CLI.

## Tested system

The paper experiments in this repository were run on the following machine on 2026-07-26:

| Component | Version |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16,303 MiB VRAM |
| GPU architecture | compute capability 12.0 (`sm_120`) |
| NVIDIA driver | 595.71.05 |
| NVIDIA-SMI CUDA compatibility | 13.2 |
| CPU | Intel Core Ultra 9 285K, 24 cores |
| System memory | 30 GiB |
| OS | Ubuntu 26.04 LTS |
| Python | 3.14.4 |
| PyTorch | 2.13.0+cu130, CUDA runtime 13.0 |
| Transformers | 5.13.0 |
| FlashAttention | flash-attn-4 4.0.0b21 |
| Datasets | 5.0.0 |

## Setup

The project requires Python 3.13 or newer and uses `uv.lock` for reproducible dependency installation.

```bash
git clone git@github.com:phamson02/Speculative-Decoding.git
cd Speculative-Decoding

# Install uv if it is not already available.
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create .venv and install the locked dependencies.
uv sync --frozen
```

## Download the PACER checkpoint

The selected one-layer, epoch-4 pre-verifier is stored in the private [`preverifier-v1` GitHub Release](https://github.com/phamson02/Speculative-Decoding/releases/tag/preverifier-v1). Authenticate with an account that can access this repository, then download the asset:

```bash
gh auth login
mkdir -p pacer/experiments/preverifier-v1
gh release download preverifier-v1 \
  --repo phamson02/Speculative-Decoding \
  --pattern pacer-preverifier-layer1-epoch4.pt \
  --dir pacer/experiments/preverifier-v1
```

Expected SHA-256:

```text
c3f02cc58fd6c0c2c4a21ad931cf2fcebe2190f5390bb6675d3163845984c1f3
```

Verify it with:

```bash
sha256sum pacer/experiments/preverifier-v1/pacer-preverifier-layer1-epoch4.pt
```

The checkpoint was trained for `Qwen/Qwen2.5-0.5B-Instruct`. The recommended
validation-calibrated policy is block size 4, `t0=0.60`, and `rho=1.01`.

## Run a prompt

### Autoregressive baseline

```bash
.venv/bin/python run_baseline_ar.py \
  --compile \
  --max-new-tokens 256 \
  --prompt "Explain speculative decoding in two paragraphs."
```

This runs greedy decoding with the 3B target model only.

### Fixed-window speculative decoding

```bash
.venv/bin/python run_spec_decode.py \
  --compile \
  --gamma 7 \
  --max-new-tokens 256 \
  --prompt "Explain speculative decoding in two paragraphs."
```

The 0.5B drafter proposes `gamma` tokens and the 3B target verifies the block. The CLI default is `gamma=4`; `gamma=7` was the best fixed window in this repository's compiled HumanEval sweep.

### PACER pre-verification

```bash
.venv/bin/python run_pacer_lite.py \
  --compile \
  --verifier pacer/experiments/preverifier-v1/pacer-preverifier-layer1-epoch4.pt \
  --block-size 4 \
  --threshold 0.60 \
  --rho 1.01 \
  --max-new-tokens 256 \
  --prompt "Explain speculative decoding in two paragraphs."
```

PACER scores each drafted block before deciding whether to extend the window. It reports acceptance rate, mean proposed window, and mean accepted tokens per target verification.

### Oracle upper bound

```bash
.venv/bin/python run_oracle_spec.py \
  --compile \
  --block-size 4 \
  --max-window 32 \
  --max-new-tokens 256 \
  --prompt "Explain speculative decoding in two paragraphs."
```

This first builds the target's greedy reference and a drafter-match table, then times only the token-level oracle decode loop. The separate PACER oracle retains block-level computation and can include the pre-verifier overhead:

```bash
.venv/bin/python run_oracle_pacer.py \
  --compile \
  --verifier pacer/experiments/verifiers/layer1/best.pt \
  --block-size 4 \
  --max-window 48 \
  --max-new-tokens 256 \
  --prompt "Explain speculative decoding in two paragraphs."
```

## Run GSM8K

Replace `--prompt` with `--dataset gsm8k`. For example:

```bash
.venv/bin/python run_pacer_lite.py \
  --compile \
  --verifier pacer/experiments/preverifier-v1/pacer-preverifier-layer1-epoch4.pt \
  --block-size 4 \
  --threshold 0.60 \
  --rho 1.01 \
  --dataset gsm8k \
  --num-prompts 20 \
  --max-new-tokens 512
```

Use `--num-prompts -1` for the complete GSM8K test split. The runners report answer accuracy and aggregate decode throughput; speculative runners also report their acceptance statistics.

## Eager and compiled execution

Without `--compile`, the runners use SDPA with a dynamic KV cache. This is the simpler path for debugging:

```bash
.venv/bin/python run_spec_decode.py \
  --gamma 7 \
  --max-new-tokens 64 \
  --prompt "Write a Python binary search."
```

With `--compile`, they use FlashAttention 4, a fixed-capacity static KV cache, `torch.compile`, and CUDA graphs. Compilation includes disposable warmup runs and can take several minutes before generation begins. The static cache holds 1,024 tokens, so keep the chat-formatted prompt, requested output, and the runner's extra draft window within that capacity. Short prompts with the default 512-token output budget fit.

## Reproducibility notes

- Timings cover generation, not model loading or compile warmup.
- The runners use BF16 model weights.
- Drafter and target models must share the same vocabulary.
- Batched multi-token verification and single-token autoregressive decoding can resolve close BF16 argmax ties differently. Compare exact token IDs before claiming output identity across configurations.
- `run_oracle_spec.py` excludes target-reference generation and oracle-table construction from its reported decode time.
- Benchmark reports and raw outputs are under `benchmarks/`.
