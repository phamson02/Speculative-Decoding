"""Benchmark speculative-decoding window sizes on HumanEval."""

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
from run_spec_decode import speculative_generate
from utils import stop_token


def timed_generate(fn):
    start = None

    def start_decode_timer():
        nonlocal start
        torch.cuda.synchronize()
        start = time.perf_counter()

    result = fn(start_decode_timer)
    torch.cuda.synchronize()
    assert start is not None
    return result, time.perf_counter() - start


def load_models(args, mode):
    attn = "flex_fa4" if mode == "compiled" else "sdpa"
    common = {"dtype": torch.bfloat16, "attn_implementation": attn}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **common).to(
        "cuda"
    )
    drafter = AutoModelForCausalLM.from_pretrained(args.draft_model, **common).to(
        "cuda"
    )
    target.eval()
    drafter.eval()
    assert drafter.config.vocab_size == target.config.vocab_size
    return drafter, target


def main():
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    dataset = load_dataset("openai/openai_humaneval", split="test")
    if not args.full_dataset:
        dataset = dataset.select(range(min(args.num_prompts, len(dataset))))
    prompts = [tokenizer(sample["prompt"])["input_ids"] for sample in dataset]
    # Raw completion stubs end with <|endoftext|>, never with the chat
    # tokenizer's <|im_end|>; stopping on the wrong one lets every prompt run
    # to the token budget and measures the model's repetition loop instead.
    stop_token_id = stop_token(tokenizer, args.stop_token)
    rows = []

    for mode in args.modes:
        use_compile = mode == "compiled"
        drafter, target = load_models(args, mode)

        # The second warmup reaches steady CUDA-graph replay in compiled mode.
        for _ in range(2):
            autoregressive_generate(target, prompts[0], -1, 2, use_compile=use_compile)
        baseline_tokens = 0
        baseline_seconds = 0.0
        for input_ids in tqdm(prompts, desc=f"{mode} baseline"):
            output, elapsed = timed_generate(
                lambda start_timer, ids=input_ids, target=target, use_compile=use_compile: (
                    autoregressive_generate(
                        target,
                        ids,
                        stop_token_id,
                        args.max_new_tokens,
                        use_compile=use_compile,
                        on_prefill_done=start_timer,
                    )
                )
            )
            baseline_tokens += len(output)
            baseline_seconds += elapsed
        baseline_tps = baseline_tokens / baseline_seconds
        rows.append(
            {
                "mode": mode,
                "gamma": "baseline",
                "num_prompts": len(prompts),
                "num_tokens": baseline_tokens,
                "decode_seconds": baseline_seconds,
                "tokens_per_second": baseline_tps,
                "speedup": 1.0,
                "acceptance_rate": "",
            }
        )

        for gamma in args.gammas:
            # Each gamma gives the target a different verification shape.
            # Start a fresh compiler cache instead of hitting Dynamo's limit.
            if use_compile:
                torch._dynamo.reset()
            for _ in range(2):
                speculative_generate(
                    drafter,
                    target,
                    prompts[0],
                    -1,
                    args.max_new_tokens,
                    gamma,
                    use_compile=use_compile,
                )
            total_tokens = 0
            total_seconds = 0.0
            acceptance_rates = []
            for input_ids in tqdm(prompts, desc=f"{mode} gamma={gamma}"):
                (output, acceptance), elapsed = timed_generate(
                    lambda start_timer, ids=input_ids, drafter=drafter, target=target, gamma=gamma, use_compile=use_compile: (
                        speculative_generate(
                            drafter,
                            target,
                            ids,
                            stop_token_id,
                            args.max_new_tokens,
                            gamma,
                            use_compile=use_compile,
                            on_prefill_done=start_timer,
                        )
                    )
                )
                total_tokens += len(output)
                total_seconds += elapsed
                acceptance_rates.append(acceptance)
            tps = total_tokens / total_seconds
            rows.append(
                {
                    "mode": mode,
                    "gamma": gamma,
                    "num_prompts": len(prompts),
                    "num_tokens": total_tokens,
                    "decode_seconds": total_seconds,
                    "tokens_per_second": tps,
                    "speedup": tps / baseline_tps,
                    "acceptance_rate": sum(acceptance_rates) / len(acceptance_rates),
                }
            )

        del drafter, target
        torch.cuda.empty_cache()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    print(f"{'mode':10} {'gamma':>8} {'tok/s':>10} {'speedup':>9} {'accept':>9}")
    for row in rows:
        acceptance = row["acceptance_rate"]
        acceptance_text = "-" if acceptance == "" else f"{acceptance:.3f}"
        print(
            f"{row['mode']:10} {row['gamma']!s:>8} "
            f"{row['tokens_per_second']:10.2f} {row['speedup']:8.2f}x "
            f"{acceptance_text:>9}"
        )
    print(f"\nSaved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["eager", "compiled"],
        default=["eager", "compiled"],
    )
    parser.add_argument("--gammas", nargs="+", type=int, default=[1, 2, 4, 8])
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument(
        "--num-prompts",
        type=int,
        default=20,
        help="Number of HumanEval prompts to run (default: 20).",
    )
    dataset_group.add_argument(
        "--full-dataset",
        action="store_true",
        help="Run the entire HumanEval test split.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--stop-token",
        default="<|endoftext|>",
        help="Token that ends a completion (empty: the tokenizer's eos token).",
    )
    parser.add_argument("--output", default="benchmarks/speculative_windows.csv")
    args = parser.parse_args()
    main()
