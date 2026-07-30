"""Benchmark every decoding configuration on HumanEval under one harness.

Measures autoregressive decoding, fixed-window speculative decoding, PACER-lite
with its trained acceptance verifier, and oracle windows with and without the
verifier's compute charged to the critical path. Every configuration is timed
the same way (prefill excluded) and reports throughput, forward-pass counts,
acceptance length and peak GPU memory.

One configuration per invocation so each gets a clean Dynamo/CUDA-graph state:

    python scripts/bench_configs.py --config ar --full-dataset
    python scripts/bench_configs.py --config fixed --gamma 7 --full-dataset
    python scripts/bench_configs.py --config pacer --full-dataset
    python scripts/bench_configs.py --config oracle --full-dataset
    python scripts/bench_configs.py --config oracle-charged --full-dataset

Writes one summary row per prompt to --summary-csv and, for the oracle config,
the per-step maximum acceptance lengths (Figure 2 panel (a)) to --steps-csv.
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

from pacer.runtime import block_aligned_horizon, load_verifier
from run_baseline_ar import autoregressive_generate
from run_oracle_spec import drafter_match_table, oracle_generate, warmup_compile
from run_pacer_lite import pacer_generate
from run_pacer_lite import warmup_compile as pacer_warmup_compile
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
    "verifier_forwards",
    "accepted",
    "mean_acceptance",
    "clipped_steps",
    "peak_alloc_mib",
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


def load_checked_verifier(drafter, path: str, max_window: int):
    """Load the verifier and refuse a window its draft-position embeddings
    cannot index; overrunning max_gamma only shows up as a CUDA device assert."""
    verifier, checkpoint = load_verifier(path, drafter, "flex_fa4")
    max_gamma = checkpoint["max_gamma"]
    if max_window > max_gamma:
        raise SystemExit(
            f"window cap {max_window} exceeds the verifier's max_gamma {max_gamma}"
        )
    return verifier


def peak_mib() -> float:
    """Peak GPU memory allocated since the last reset, in MiB. Read after each
    prompt, so the maximum over a configuration's rows is its peak."""
    return torch.cuda.max_memory_allocated() / 2**20


def run_ar(drafter, target, tokenizer, prompts, args):
    """Target-only greedy decoding: one target forward per token."""
    stop_token_id = stop_token(tokenizer, args.stop_token)
    for _ in range(2):
        autoregressive_generate(
            target, prompts[0][1], -1, args.max_new_tokens, use_compile=True
        )

    torch.cuda.reset_peak_memory_stats()
    summary_rows = []
    for task_id, input_ids in tqdm(prompts, desc="ar"):
        output, elapsed = timed_generate(
            lambda start_timer, ids=input_ids: autoregressive_generate(
                target,
                ids,
                stop_token_id,
                args.max_new_tokens,
                use_compile=True,
                on_prefill_done=start_timer,
            )
        )
        summary_rows.append(
            {
                "config": "ar",
                "gamma": "",
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": len(output),
                "draft_forwards": 0,
                "target_forwards": len(output),
                "verifier_forwards": 0,
                "accepted": 0,
                "mean_acceptance": 0.0,
                "clipped_steps": 0,
                "peak_alloc_mib": peak_mib(),
            }
        )
    return summary_rows, []


def run_pacer(drafter, target, tokenizer, prompts, args):
    """PACER-lite: the trained verifier chooses every window for real."""
    stop_token_id = stop_token(tokenizer, args.stop_token)
    verifier, checkpoint = load_verifier(
        args.verifier, drafter, "flex_fa4"
    )
    draft_horizon = block_aligned_horizon(
        checkpoint["max_gamma"], args.block_size
    )
    pacer_warmup_compile(
        drafter,
        target,
        verifier,
        tokenizer,
        args.max_new_tokens,
        args.block_size,
        args.threshold,
        args.rho,
        draft_horizon,
    )

    torch.cuda.reset_peak_memory_stats()
    summary_rows = []
    for task_id, input_ids in tqdm(prompts, desc=f"pacer t0={args.threshold}"):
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
                args.rho,
                draft_horizon,
                use_compile=True,
                on_prefill_done=start_timer,
            )
        )
        summary_rows.append(
            {
                "config": "pacer",
                "gamma": "",
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "verifier_forwards": stats["verifier_calls"],
                "accepted": len(output) - stats["steps"],
                "mean_acceptance": stats["mean_accepted"],
                "clipped_steps": 0,
                "peak_alloc_mib": peak_mib(),
            }
        )
    return summary_rows, []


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

    torch.cuda.reset_peak_memory_stats()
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
                "verifier_forwards": 0,
                "accepted": sum(accepted),
                "mean_acceptance": sum(accepted) / steps,
                "clipped_steps": sum(length == args.gamma for length in accepted),
                "peak_alloc_mib": peak_mib(),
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
    """Oracle windows. With --config oracle-charged the verifier's compute runs
    on the critical path while the decisions still come from the oracle table,
    so the throughput gap against the free oracle is the cost of carrying a
    verifier rather than the cost of its mistakes."""
    stop_token_id = stop_token(tokenizer, args.stop_token)
    charged = args.config == "oracle-charged"
    verifier = (
        load_checked_verifier(drafter, args.verifier, args.max_window)
        if charged
        else None
    )
    warmup_compile(
        drafter, target, tokenizer, args.block_size, args.max_window, verifier=verifier
    )

    torch.cuda.reset_peak_memory_stats()
    summary_rows, step_rows = [], []
    for task_id, input_ids in tqdm(
        prompts, desc=f"{args.config} cap={args.max_window}"
    ):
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
            lambda start_timer,
            ids=input_ids,
            reference=reference,
            match_lengths=match_lengths: oracle_generate(
                drafter,
                target,
                ids,
                reference,
                match_lengths,
                args.max_window,
                args.block_size,
                verifier=verifier,
                use_compile=True,
                on_prefill_done=start_timer,
            )
        )
        assert output == reference
        summary_rows.append(
            {
                "config": args.config,
                "gamma": "",
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "verifier_forwards": stats["verifier_calls"],
                "accepted": len(output) - stats["steps"],
                "mean_acceptance": stats["mean_window"],
                # Steps whose ideal window the --max-window cap truncated.
                "clipped_steps": sum(length > args.max_window for _, length in trace),
                "peak_alloc_mib": peak_mib(),
            }
        )
        for step, (position, length) in enumerate(trace):
            step_rows.append(
                {
                    "config": args.config,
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
    if args.config == "pacer":
        checkpoint = torch.load(args.verifier, map_location="cpu", weights_only=True)
        window = block_aligned_horizon(
            checkpoint["max_gamma"], args.block_size
        )
    else:
        window = args.max_window
    span = longest + args.max_new_tokens + window + 1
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
    runner = {
        "ar": run_ar,
        "fixed": run_fixed,
        "pacer": run_pacer,
        "oracle": run_oracle,
        "oracle-charged": run_oracle,
    }[args.config]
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
    print(f"  verifier forwards {sum(r['verifier_forwards'] for r in summary_rows)}")
    print(f"  acceptance length {(tokens - steps) / steps:.2f}")
    print(f"  clipped steps     {sum(r['clipped_steps'] for r in summary_rows)}")
    print(f"  peak alloc MiB    {max(r['peak_alloc_mib'] for r in summary_rows):.0f}")
    print(f"\nSaved {args.summary_csv} and {args.steps_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--config",
        choices=["ar", "fixed", "pacer", "oracle", "oracle-charged"],
        required=True,
    )
    parser.add_argument(
        "--gamma", type=int, default=7, help="Fixed draft window (config=fixed)."
    )
    parser.add_argument(
        "--verifier",
        default="pacer/experiments/verifiers/layer1/best.pt",
        help="Acceptance verifier checkpoint (config=pacer, oracle-charged).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="PACER's initial block acceptance threshold t0.",
    )
    parser.add_argument(
        "--rho", type=float, default=1.04, help="PACER's threshold growth factor."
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
        "--summary-csv", default="benchmarks/configs_humaneval/configs.csv"
    )
    parser.add_argument(
        "--steps-csv", default="benchmarks/configs_humaneval/steps.csv"
    )
    args = parser.parse_args()
    main()
