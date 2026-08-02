"""Measure the fixed-window and oracle-window configurations of Figure 2.

Reproduces, for the repo's Qwen2.5 3B/0.5B pair on HumanEval, the comparison
between speculative decoding with the best fixed draft window and with the
optimal per-step window gamma* (arXiv 2602.01274, Figure 2).

One configuration per invocation so each gets a clean Dynamo/CUDA-graph state:

    python scripts/bench_fig2_configs.py --config fixed --gamma 7 --full-dataset
    python scripts/bench_fig2_configs.py --config oracle --full-dataset

Writes one summary row per prompt to --summary-csv and, for the oracle config,
the per-step maximum acceptance lengths (panel (a)'s data) to --steps-csv.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_baseline_ar import autoregressive_generate
from run_oracle_spec import drafter_match_table, oracle_generate, warmup_compile
from run_spec_decode import speculative_generate
from utils import STATIC_CACHE_LEN, stop_token

SUMMARY_FIELDS = [
    "config",
    "gamma",
    "task_id",
    "num_tokens",
    "decode_seconds",
    "steps",
    "draft_forwards",
    "target_forwards",
    "accepted",
    "mean_acceptance",
    "clipped_steps",
]
STEP_FIELDS = ["config", "gamma", "task_id", "step", "generated_position", "accepted"]


def timed_generate(fn):
    """Run fn(start_timer) and return (result, decode seconds). The callback
    starts the clock after prefill, as scripts/bench_speculative_windows.py does."""
    start = None

    def start_decode_timer():
        nonlocal start
        torch.cuda.synchronize()
        start = time.perf_counter()

    result = fn(start_decode_timer)
    torch.cuda.synchronize()
    assert start is not None
    return result, time.perf_counter() - start


def oracle_step_trace(
    match_lengths: list[int], num_tokens: int
) -> list[tuple[int, int]]:
    """Walk the oracle table the way the decode loop does and return
    (generated_position, maximum acceptance length) for every step.

    The lengths are uncapped: match_lengths already stops at the end of the
    reference, so no clamping against the token budget is needed."""
    trace, position = [], 0
    while position < num_tokens:
        length = match_lengths[position]
        trace.append((position, length))
        position += length + 1
    return trace


def run_fixed(drafter, target, tokenizer, prompts, args):
    stop_token_id = stop_token(tokenizer, args.stop_token)
    # The second warmup reaches steady CUDA-graph replay, as in
    # scripts/bench_speculative_windows.py.
    for _ in range(2):
        speculative_generate(
            drafter,
            target,
            prompts[0][1],
            -1,
            args.max_new_tokens,
            args.gamma,
            use_compile=True,
        )

    summary_rows, step_rows = [], []
    for task_id, input_ids in tqdm(prompts, desc=f"fixed gamma={args.gamma}"):
        accepted: list[int] = []
        (output, _), elapsed = timed_generate(
            lambda start_timer, ids=input_ids, accepted=accepted: speculative_generate(
                drafter,
                target,
                ids,
                stop_token_id,
                args.max_new_tokens,
                args.gamma,
                on_prefill_done=start_timer,
                on_acceptance=accepted.append,
                use_compile=True,
            )
        )
        # The drafter loop runs exactly gamma times per step and the target
        # verifies every step in one forward.
        steps = len(accepted)
        summary_rows.append(
            {
                "config": "fixed",
                "gamma": args.gamma,
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": steps,
                "draft_forwards": steps * args.gamma,
                "target_forwards": steps,
                "accepted": sum(accepted),
                "mean_acceptance": sum(accepted) / steps,
                "clipped_steps": sum(length == args.gamma for length in accepted),
            }
        )
        position = 0
        for step, length in enumerate(accepted):
            step_rows.append(
                {
                    "config": "fixed",
                    "gamma": args.gamma,
                    "task_id": task_id,
                    "step": step,
                    "generated_position": position,
                    "accepted": length,
                }
            )
            position += length + 1
    return summary_rows, step_rows


def run_oracle(drafter, target, tokenizer, prompts, args):
    stop_token_id = stop_token(tokenizer, args.stop_token)
    warmup_compile(
        drafter, target, tokenizer, args.block_size, args.max_window, verifier=None
    )

    summary_rows, step_rows = [], []
    for task_id, input_ids in tqdm(prompts, desc=f"oracle cap={args.max_window}"):
        # Preparing the oracle table is untimed: the target's greedy reference
        # and the drafter replay that scores it, as run_oracle_spec.py does.
        reference = autoregressive_generate(
            target,
            input_ids,
            stop_token_id,
            args.max_new_tokens,
            use_compile=True,
        )
        match_lengths = drafter_match_table(drafter, input_ids, reference, True)
        trace = oracle_step_trace(match_lengths, len(reference))

        (output, stats), elapsed = timed_generate(
            lambda start_timer, ids=input_ids, reference=reference, match_lengths=match_lengths: (
                oracle_generate(
                    drafter,
                    target,
                    ids,
                    reference,
                    match_lengths,
                    args.max_window,
                    args.block_size,
                    use_compile=True,
                    on_prefill_done=start_timer,
                )
            )
        )
        assert output == reference
        summary_rows.append(
            {
                "config": "oracle",
                "gamma": "",
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "accepted": len(output) - stats["steps"],
                "mean_acceptance": stats["mean_window"],
                # Steps whose ideal window the --max-window cap truncated.
                "clipped_steps": sum(length > args.max_window for _, length in trace),
            }
        )
        for step, (position, length) in enumerate(trace):
            step_rows.append(
                {
                    "config": "oracle",
                    "gamma": "",
                    "task_id": task_id,
                    "step": step,
                    "generated_position": position,
                    "accepted": length,
                }
            )
    return summary_rows, step_rows


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    dataset = load_dataset("openai/openai_humaneval", split="test")
    if not args.full_dataset:
        dataset = dataset.select(range(min(args.num_prompts, len(dataset))))
    # Raw completion stubs, matching scripts/bench_speculative_windows.py.
    prompts = [
        (sample["task_id"], tokenizer(sample["prompt"])["input_ids"])
        for sample in dataset
    ]
    longest = max(len(input_ids) for _, input_ids in prompts)
    span = longest + args.max_new_tokens + args.max_window + 1
    assert span <= STATIC_CACHE_LEN, (
        f"{span} tokens exceed the static cache capacity {STATIC_CACHE_LEN}"
    )

    common = {"dtype": torch.bfloat16, "attn_implementation": "flex_fa4"}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **common).to(
        "cuda"
    )
    drafter = AutoModelForCausalLM.from_pretrained(args.draft_model, **common).to(
        "cuda"
    )
    target.eval()
    drafter.eval()
    assert drafter.config.vocab_size == target.config.vocab_size

    print(f"Compiling decode graphs for config={args.config}...")
    start = time.perf_counter()
    runner = run_fixed if args.config == "fixed" else run_oracle
    summary_rows, step_rows = runner(drafter, target, tokenizer, prompts, args)
    print(f"Finished in {time.perf_counter() - start:.1f}s")

    append_csv(Path(args.summary_csv), SUMMARY_FIELDS, summary_rows)
    append_csv(Path(args.steps_csv), STEP_FIELDS, step_rows)

    tokens = sum(row["num_tokens"] for row in summary_rows)
    seconds = sum(row["decode_seconds"] for row in summary_rows)
    steps = sum(row["steps"] for row in summary_rows)
    print(
        f"\n{args.config} (gamma={args.gamma if args.config == 'fixed' else '*'}) "
        f"over {len(summary_rows)} prompts:"
    )
    print(f"  tokens/s          {tokens / seconds:.2f}")
    print(f"  draft forwards    {sum(r['draft_forwards'] for r in summary_rows)}")
    print(f"  target forwards   {sum(r['target_forwards'] for r in summary_rows)}")
    print(f"  acceptance length {(tokens - steps) / steps:.2f}")
    print(f"  clipped steps     {sum(r['clipped_steps'] for r in summary_rows)}")
    print(f"\nSaved {args.summary_csv} and {args.steps_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--config", choices=["fixed", "oracle"], required=True)
    parser.add_argument(
        "--gamma", type=int, default=7, help="Fixed draft window (config=fixed)."
    )
    parser.add_argument(
        "--max-window",
        type=int,
        default=64,
        help="Cap on the oracle window; large enough to be effectively unbounded.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4,
        help="Bucket granularity for the compiled target verify shapes.",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--num-prompts", type=int, default=20)
    dataset_group.add_argument("--full-dataset", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--stop-token",
        default="<|endoftext|>",
        help="Token that ends a completion (empty: the tokenizer's eos token).",
    )
    parser.add_argument(
        "--summary-csv", default="benchmarks/fig2_humaneval/fig2_configs.csv"
    )
    parser.add_argument(
        "--steps-csv", default="benchmarks/fig2_humaneval/fig2_steps.csv"
    )
    args = parser.parse_args()
    main()
