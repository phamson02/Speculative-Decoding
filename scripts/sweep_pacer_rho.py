"""Sweep PACER's threshold growth factor rho on HumanEval.

rho scales the block acceptance threshold after every accepted block, so it
trades draft forwards against target verifications: rho = 1.00 leaves the
threshold flat, larger values shorten windows as a cycle goes on.

All rho values share one process and one compile — rho changes no tensor
shapes, only the stopping arithmetic — so the comparison is not confounded by
different CUDA-graph state. Each value is measured once per pass, and the
passes run in opposite orders, so drift over the session shows up as a
disagreement between passes rather than as a trend across rho.

    python scripts/sweep_pacer_rho.py --rhos 1.00 1.01 1.02 --passes 2
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_configs import append_csv, load_checked_verifier, peak_mib, timed_generate
from run_pacer_lite import pacer_generate
from run_pacer_lite import warmup_compile as pacer_warmup_compile
from utils import STATIC_CACHE_LEN, stop_token

FIELDS = [
    "pass",
    "rho",
    "threshold",
    "task_id",
    "num_tokens",
    "decode_seconds",
    "steps",
    "draft_forwards",
    "target_forwards",
    "verifier_forwards",
    "mean_acceptance",
    "peak_alloc_mib",
]


def run_one(drafter, target, verifier, prompts, stop_token_id, rho, index, args):
    """Time every prompt at one rho, after a short untimed burn-in that forces
    any target-verify shape this policy reaches to compile outside the clock."""
    for _, input_ids in prompts[: args.burn_in]:
        pacer_generate(
            drafter,
            target,
            verifier,
            input_ids,
            stop_token_id,
            args.max_new_tokens,
            args.block_size,
            args.threshold,
            rho,
            args.max_window,
            use_compile=True,
        )

    rows = []
    for task_id, input_ids in tqdm(prompts, desc=f"pass {index} rho={rho:.2f}"):
        (output, stats), elapsed = timed_generate(
            lambda start_timer, ids=input_ids: pacer_generate(
                drafter,
                target,
                verifier,
                ids,
                stop_token_id,
                args.max_new_tokens,
                args.block_size,
                args.threshold,
                rho,
                args.max_window,
                use_compile=True,
                on_prefill_done=start_timer,
            )
        )
        rows.append(
            {
                "pass": index,
                "rho": rho,
                "threshold": args.threshold,
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "verifier_forwards": stats["verifier_calls"],
                "mean_acceptance": stats["mean_accepted"],
                "peak_alloc_mib": peak_mib(),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict[float, dict[int, float]]:
    """tokens/s per (rho, pass)."""
    totals: dict[tuple[float, int], list[float]] = {}
    for row in rows:
        key = (row["rho"], row["pass"])
        tokens, seconds = totals.setdefault(key, [0.0, 0.0])
        totals[key] = [tokens + row["num_tokens"], seconds + row["decode_seconds"]]
    out: dict[float, dict[int, float]] = {}
    for (rho, index), (tokens, seconds) in totals.items():
        out.setdefault(rho, {})[index] = tokens / seconds
    return out


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    dataset = load_dataset("openai/openai_humaneval", split="test")
    if not args.full_dataset:
        dataset = dataset.select(range(min(args.num_prompts, len(dataset))))
    prompts = [
        (sample["task_id"], tokenizer(sample["prompt"])["input_ids"])
        for sample in dataset
    ]
    span = (
        max(len(ids) for _, ids in prompts) + args.max_new_tokens + args.max_window + 1
    )
    assert span <= STATIC_CACHE_LEN, (
        f"{span} tokens exceed the static cache capacity {STATIC_CACHE_LEN}"
    )
    stop_token_id = stop_token(tokenizer, args.stop_token)

    common = {"dtype": torch.bfloat16, "attn_implementation": "flex_fa4"}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **common).to(
        "cuda"
    )
    drafter = AutoModelForCausalLM.from_pretrained(args.draft_model, **common).to(
        "cuda"
    )
    target.eval()
    drafter.eval()
    verifier = load_checked_verifier(drafter, args.verifier, args.max_window)

    print("Compiling decode graphs...")
    pacer_warmup_compile(
        drafter,
        target,
        verifier,
        tokenizer,
        args.max_new_tokens,
        args.block_size,
        args.threshold,
        args.rhos[0],
        args.max_window,
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = []
    for index in range(args.passes):
        # Opposite orders, so session drift cannot masquerade as a rho trend.
        order = args.rhos if index % 2 == 0 else list(reversed(args.rhos))
        for rho in order:
            rows += run_one(
                drafter, target, verifier, prompts, stop_token_id, rho, index, args
            )
    print(f"Finished in {time.perf_counter() - start:.1f}s")

    append_csv(Path(args.output), FIELDS, rows)

    table = summarise(rows)
    passes = sorted({row["pass"] for row in rows})
    header = "  ".join(f"pass {index:>1}" for index in passes)
    print(f"\nt0={args.threshold}, cap {args.max_window}, {len(prompts)} prompts")
    print(f"{'rho':>6}  {header}    mean")
    for rho in sorted(table):
        per_pass = table[rho]
        cells = "  ".join(
            f"{per_pass.get(index, float('nan')):6.2f}" for index in passes
        )
        mean = sum(per_pass.values()) / len(per_pass)
        print(f"{rho:6.2f}  {cells}  {mean:6.2f}")
    best = max(table, key=lambda rho: sum(table[rho].values()) / len(table[rho]))
    print(f"\nBest mean throughput at rho = {best:.2f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--verifier",
        default="pacer/experiments/verifier_capacity_20260719/layer1/best.pt",
    )
    parser.add_argument(
        "--rhos",
        nargs="+",
        type=float,
        default=[1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09],
    )
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--max-window", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument(
        "--passes",
        type=int,
        default=2,
        help="Measurement passes; odd ones run the rho list in reverse.",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=2,
        help="Untimed prompts before each rho, to keep compiles off the clock.",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--num-prompts", type=int, default=20)
    dataset_group.add_argument("--full-dataset", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--stop-token", default="<|endoftext|>")
    parser.add_argument(
        "--output", default="benchmarks/pacer_rho_sweep_20260726/rho_sweep.csv"
    )
    args = parser.parse_args()
    main()
