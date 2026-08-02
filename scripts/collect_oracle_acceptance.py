"""Collect speculative-decoding acceptance lengths on a prompt or HumanEval."""

import argparse
import csv
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_spec_decode import speculative_generate
from utils import STATIC_CACHE_LEN, StreamPrinter


def main():
    use_compile = args.mode == "compiled"
    attn = "flex_fa4" if use_compile else "sdpa"
    common = {"dtype": torch.bfloat16, "attn_implementation": attn}
    target = (
        AutoModelForCausalLM.from_pretrained(args.target_model, **common)
        .to("cuda")
        .eval()
    )
    drafter = (
        AutoModelForCausalLM.from_pretrained(args.draft_model, **common)
        .to("cuda")
        .eval()
    )
    assert drafter.config.vocab_size == target.config.vocab_size
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    if args.prompt:
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
        )["input_ids"]
        samples = [({"task_id": "custom"}, input_ids)]
    else:
        dataset = load_dataset("openai/openai_humaneval", split="test")
        if not args.full_dataset:
            dataset = dataset.select(range(min(args.num_prompts, len(dataset))))
        samples = [
            (sample, tokenizer(sample["prompt"])["input_ids"]) for sample in dataset
        ]
    max_new_tokens = args.num_decoding_steps * (args.gamma + 1)
    static_cache_len = max(len(input_ids) for _, input_ids in samples)
    static_cache_len += max_new_tokens + args.gamma + 1
    static_cache_len = max(STATIC_CACHE_LEN, static_cache_len)
    if use_compile:
        print(f"Static cache capacity: {static_cache_len} tokens")
        print("Compiling decode graphs...")
        warmup_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
        )["input_ids"]
        for _ in range(2):
            speculative_generate(
                drafter,
                target,
                warmup_ids,
                -1,
                2 * (args.gamma + 1),
                args.gamma,
                use_compile=True,
                max_steps=2,
                static_cache_len=static_cache_len,
            )

    rows = []
    iterator = (
        samples
        if args.prompt
        else tqdm(samples, desc=f"{args.mode} gamma={args.gamma}")
    )
    if args.prompt:
        print("Response:")
    for sample, input_ids in iterator:
        acceptance_lengths = []
        output, _ = speculative_generate(
            drafter,
            target,
            input_ids,
            -1,
            max_new_tokens,
            args.gamma,
            use_compile=use_compile,
            on_tokens=StreamPrinter(tokenizer) if args.prompt else None,
            on_acceptance=acceptance_lengths.append,
            max_steps=args.num_decoding_steps,
            static_cache_len=static_cache_len,
        )
        if args.prompt:
            print()
        generated_position = 0
        for step, accepted in enumerate(acceptance_lengths):
            rows.append(
                {
                    "mode": args.mode,
                    "task_id": sample["task_id"],
                    "step": step,
                    "generated_position": generated_position,
                    "gamma": args.gamma,
                    "accepted": accepted,
                }
            )
            generated_position += min(accepted + 1, len(output) - generated_position)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} decoding steps to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--mode", choices=["eager", "compiled"], default="compiled")
    parser.add_argument("--gamma", type=int, default=64)
    parser.add_argument(
        "--prompt",
        help="Use one custom chat prompt instead of loading HumanEval.",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--num-prompts", type=int, default=20)
    dataset_group.add_argument("--full-dataset", action="store_true")
    parser.add_argument(
        "--num-decoding-steps",
        type=int,
        default=8,
        help="Speculative decoding rounds per prompt (default: 8).",
    )
    parser.add_argument("--output", default="benchmarks/oracle_acceptance_lengths.csv")
    args = parser.parse_args()
    main()
