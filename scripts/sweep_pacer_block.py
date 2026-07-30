"""Sweep PACER's block size on HumanEval.

The block size is how many draft tokens are produced between verifier scores:
it sets how finely the verifier can stop a window, and it buckets the compiled
target verify shapes. Small blocks decide more precisely but score more often;
large blocks score rarely but overshoot the ideal window.

Block size changes tensor shapes, and a torch._dynamo.reset() between values in
one process does not restore compiled execution — the second value runs roughly
3x slower than it should. One value per process, therefore; scripts/
run_block_sweep.sh drives the sweep and --report prints the collected table.

    python scripts/sweep_pacer_block.py --block-size 4 --full-dataset
    python scripts/sweep_pacer_block.py --report
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_configs import append_csv, peak_mib, timed_generate
from torch._dynamo.utils import counters

from pacer.runtime import block_aligned_horizon, load_verifier
from run_pacer_lite import pacer_generate
from run_pacer_lite import warmup_compile as pacer_warmup_compile
from utils import STATIC_CACHE_LEN, stop_token

MAX_TIMED_ATTEMPTS = 3

FIELDS = [
    "block_size",
    "rho",
    "threshold",
    "model_horizon",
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


def load_policy(path: Path, block_size: int) -> dict[str, float]:
    """Load the validation-selected policy for one block size."""
    calibration = json.loads(path.read_text())
    try:
        return calibration["policies"][str(block_size)]["best"]
    except KeyError as error:
        raise ValueError(
            f"{path} has no calibrated policy for block size {block_size}"
        ) from error


def timed_without_compile(fn, task_id):
    """Discard and retry an attempt if Dynamo compiled inside its timing."""
    for attempt in range(1, MAX_TIMED_ATTEMPTS + 1):
        compiled_before = counters["frames"]["total"]
        torch.cuda.reset_peak_memory_stats()
        result, elapsed = timed_generate(fn)
        compiled = counters["frames"]["total"] - compiled_before
        if not compiled:
            return result, elapsed, peak_mib()
        tqdm.write(
            f"{task_id}: discarded timed attempt {attempt} after "
            f"{compiled} frame(s) compiled"
        )
    raise RuntimeError(
        f"{task_id}: compilation did not stabilize after "
        f"{MAX_TIMED_ATTEMPTS} timed attempts"
    )


def run_one(drafter, target, verifier, tokenizer, prompts, stop_id, block_size, args):
    pacer_warmup_compile(
        drafter,
        target,
        verifier,
        tokenizer,
        args.max_new_tokens,
        block_size,
        args.threshold,
        args.rho,
        args.max_window,
    )

    rows = []
    for task_id, input_ids in tqdm(prompts, desc=f"block={block_size}"):
        (output, stats), elapsed, peak = timed_without_compile(
            lambda start_timer, ids=input_ids: pacer_generate(
                drafter,
                target,
                verifier,
                ids,
                stop_id,
                args.max_new_tokens,
                block_size,
                args.threshold,
                args.rho,
                args.max_window,
                use_compile=True,
                on_prefill_done=start_timer,
            ),
            task_id,
        )
        rows.append(
            {
                "block_size": block_size,
                "rho": args.rho,
                "threshold": args.threshold,
                "model_horizon": args.max_window,
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "verifier_forwards": stats["verifier_calls"],
                "mean_acceptance": stats["mean_accepted"],
                "peak_alloc_mib": peak,
            }
        )

    return rows


def report(path: Path) -> None:
    """Print the table collected so far, one row per block size."""
    import csv as csv_module

    with path.open() as f:
        rows = [
            {
                key: float(value) if key != "task_id" else value
                for key, value in row.items()
            }
            for row in csv_module.DictReader(f)
        ]
    sizes = sorted({int(row["block_size"]) for row in rows})
    print(
        f"{'block':>6} {'H':>4} {'t0':>5} {'rho':>5} {'tok/s':>8} "
        f"{'accept':>8} {'draft':>9} {'target':>8} {'verif':>8}"
    )
    for block_size in sizes:
        block = [row for row in rows if int(row["block_size"]) == block_size]
        tokens = sum(row["num_tokens"] for row in block)
        seconds = sum(row["decode_seconds"] for row in block)
        steps = sum(row["steps"] for row in block)
        print(
            f"{block_size:6} {block[0]['model_horizon']:4.0f} "
            f"{block[0]['threshold']:5.2f} {block[0]['rho']:5.2f} "
            f"{tokens / seconds:8.2f} {(tokens - steps) / steps:8.2f} "
            f"{sum(row['draft_forwards'] for row in block):9.0f} "
            f"{sum(row['target_forwards'] for row in block):8.0f} "
            f"{sum(row['verifier_forwards'] for row in block):8.0f}"
        )


def main() -> None:
    policy = load_policy(Path(args.policy), args.block_size)
    args.threshold = policy["threshold"]
    args.rho = policy["rho"]

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    dataset = load_dataset("openai/openai_humaneval", split="test")
    if not args.full_dataset:
        dataset = dataset.select(range(min(args.num_prompts, len(dataset))))
    prompts = [
        (sample["task_id"], tokenizer(sample["prompt"])["input_ids"])
        for sample in dataset
    ]
    stop_id = stop_token(tokenizer, args.stop_token)

    common = {"dtype": torch.bfloat16, "attn_implementation": "flex_fa4"}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **common).to(
        "cuda"
    )
    drafter = AutoModelForCausalLM.from_pretrained(args.draft_model, **common).to(
        "cuda"
    )
    target.eval()
    drafter.eval()
    verifier, checkpoint = load_verifier(args.verifier, drafter, "flex_fa4")
    args.max_window = block_aligned_horizon(
        checkpoint["max_gamma"], args.block_size
    )
    span = (
        max(len(ids) for _, ids in prompts)
        + args.max_new_tokens
        + args.max_window
        + 1
    )
    assert span <= STATIC_CACHE_LEN, (
        f"{span} tokens exceed the static cache capacity {STATIC_CACHE_LEN}"
    )

    start = time.perf_counter()
    rows = run_one(
        drafter, target, verifier, tokenizer, prompts, stop_id, args.block_size, args
    )
    print(f"Finished in {time.perf_counter() - start:.1f}s")
    append_csv(Path(args.output), FIELDS, rows)

    tokens = sum(row["num_tokens"] for row in rows)
    seconds = sum(row["decode_seconds"] for row in rows)
    steps = sum(row["steps"] for row in rows)
    print(
        f"\nblock {args.block_size}, t0={args.threshold}, rho={args.rho}, "
        f"horizon {args.max_window}, {len(prompts)} prompts"
    )
    print(f"  tokens/s          {tokens / seconds:.2f}")
    print(f"  acceptance length {(tokens - steps) / steps:.2f}")
    print(f"  draft forwards    {sum(r['draft_forwards'] for r in rows)}")
    print(f"  target forwards   {sum(r['target_forwards'] for r in rows)}")
    print(f"  verifier forwards {sum(r['verifier_forwards'] for r in rows)}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--verifier",
        default="pacer/experiments/verifiers/layer1/best.pt",
    )
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the table collected in --output and exit.",
    )
    parser.add_argument(
        "--policy",
        default="benchmarks/pacer_block_sweep/calibration.json",
        help="Validation calibration containing a policy for this block size.",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--num-prompts", type=int, default=20)
    dataset_group.add_argument("--full-dataset", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--stop-token", default="<|endoftext|>")
    parser.add_argument(
        "--output", default="benchmarks/pacer_block_sweep/block_sweep.csv"
    )
    args = parser.parse_args()
    if args.report:
        report(Path(args.output))
    else:
        main()
