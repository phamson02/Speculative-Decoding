# Pacer/oracle GSM8K replication

Run on 2026-07-19 with the current FA4 verifier path.

- GPU: NVIDIA GeForce RTX 5070 Ti, driver 595.71.05
- PyTorch: 2.13.0+cu130
- Transformers: 5.13.0
- flash-attn-4: 4.0.0b21
- CUDA runtime: 13.0
- Repository HEAD: `f4b21f955d3ce6208711c54dee9264fa63971864`
- The PACER refactor was still in the working tree during these runs.
- Dataset: first 20 GSM8K test prompts
- Maximum new tokens: 512
- Block size: 4
- All timed runs use `--compile`

## Results

| Configuration | Cap 16 | Cap 32 |
| --- | ---: | ---: |
| Pacer-lite, real decisions, threshold 0.6 | 214.3 tok/s | not run |
| Oracle decisions, verifier compute charged | 287.1 tok/s | 302.3 tok/s |
| Free oracle | 293.8 tok/s | 310.2 tok/s |

The quoted experiment is closely reproduced:

| Configuration | Quoted | Current |
| --- | ---: | ---: |
| Pacer-lite, cap 16 | 213.0 | 214.3 |
| Charged oracle, cap 16 | 279.4 | 287.1 |
| Free oracle, cap 16 | 292.9 | 293.8 |
| Charged oracle, cap 32 | 298.3 | 302.3 |
| Free oracle, cap 32 | 308.9 | 310.2 |

At cap 16, the current 79.5 tok/s gap from Pacer-lite to the free oracle decomposes as:

- verifier compute: 6.7 tok/s, or 2.3% of free-oracle throughput and 8.4% of the total gap;
- verifier decisions: 72.8 tok/s, or 91.6% of the total gap.

Charged and free oracle runs followed identical measured trajectories:

- cap 16: mean window 8.8 and 26 replay divergences;
- cap 32: mean window 11.4 and 28 replay divergences.

The verifier-compute description from the older SDPA experiment no longer
applies literally: the current verifier uses FA4 live-length attention and does
not build dense StaticCache masks.

## Commands

```bash
.venv/bin/python run_pacer_lite.py --compile --dataset gsm8k --num-prompts 20 --max-new-tokens 512 --block-size 4 --max-window 16 --threshold 0.6

.venv/bin/python run_oracle_spec.py --compile --verifier pacer/acceptance_verifier.pt --dataset gsm8k --num-prompts 20 --max-new-tokens 512 --block-size 4 --max-window 16

.venv/bin/python run_oracle_spec.py --compile --dataset gsm8k --num-prompts 20 --max-new-tokens 512 --block-size 4 --max-window 16

.venv/bin/python run_oracle_spec.py --compile --verifier pacer/acceptance_verifier.pt --dataset gsm8k --num-prompts 20 --max-new-tokens 512 --block-size 4 --max-window 32

.venv/bin/python run_oracle_spec.py --compile --dataset gsm8k --num-prompts 20 --max-new-tokens 512 --block-size 4 --max-window 32
```

The corresponding full logs are stored beside this file. `pacer_cap16.log` is
an additional diagnostic run at the current default threshold of 0.25;
`pacer_cap16_t06.log` is the replication run used in the tables above.
