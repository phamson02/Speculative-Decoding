"""Collect branch-level draft acceptance lengths for one CodeAlpaca split."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


def load_rows(path: Path) -> list[dict]:
    with path.open() as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def assign_splits(rows: list[dict], seed: int) -> dict[int, str]:
    indices = sorted(row["index"] for row in rows)
    random.Random(seed).shuffle(indices)
    val_size = round(len(indices) * 0.05)
    test_size = round(len(indices) * 0.05)
    train_size = len(indices) - val_size - test_size
    splits = {index: "train" for index in indices[:train_size]}
    splits.update(
        {index: "val" for index in indices[train_size : train_size + val_size]}
    )
    splits.update({index: "test" for index in indices[train_size + val_size :]})
    return splits


def prompt_token_ids(tokenizer, row: dict) -> list[int]:
    content = row["instruction"]
    if row["input"].strip():
        content += f"\n\nInput:\n{row['input']}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
    )["input_ids"]


@torch.no_grad()
def draft_logits(drafter, token_ids: list[int], cache: DynamicCache) -> torch.Tensor:
    return drafter(
        input_ids=torch.tensor([token_ids], device=drafter.device),
        past_key_values=cache,
        use_cache=True,
    ).logits[0, -1]


@torch.no_grad()
def collect_response(drafter, prompt_ids, target_ids, max_gamma):
    """Yield each speculative branch as (start, observed length, accepted length)."""
    cache = DynamicCache(config=drafter.config)
    logits = draft_logits(drafter, prompt_ids, cache)
    eos_ids = drafter.config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    prefix_length = 0

    while prefix_length < len(target_ids):
        committed_length = cache.get_seq_length()
        draft_ids = []
        for _ in range(min(max_gamma, len(target_ids) - prefix_length)):
            draft_id = int(logits.argmax())
            draft_ids.append(draft_id)
            logits = draft_logits(drafter, [draft_id], cache)
            if draft_id in eos_ids:
                break

        target_window = target_ids[prefix_length : prefix_length + len(draft_ids)]
        accepted = 0
        while (
            accepted < len(target_window)
            and draft_ids[accepted] == target_window[accepted]
        ):
            accepted += 1

        yield prefix_length, len(draft_ids), accepted

        committed_token = None
        if accepted < len(target_window):
            committed_token = target_window[accepted]
        elif accepted == max_gamma and prefix_length + accepted < len(target_ids):
            committed_token = target_ids[prefix_length + accepted]

        cache.crop(committed_length + accepted)
        if committed_token is not None:
            logits = draft_logits(drafter, [committed_token], cache)
        prefix_length += accepted + int(committed_token is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-responses",
        type=Path,
        default=Path("pacer/codealpaca_qwen2.5_3b_responses.jsonl"),
    )
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--max-gamma", type=int, default=50)
    parser.add_argument(
        "--max-responses",
        type=int,
        default=-1,
        help="Limit collection for a smoke test; -1 uses the full selected split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/acceptance_by_position/acceptance_branches.csv"),
    )
    args = parser.parse_args()

    if args.max_gamma < 1:
        raise ValueError("--max-gamma must be positive")
    if args.max_responses < -1:
        raise ValueError("--max-responses must be -1 or non-negative")
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists")

    rows = load_rows(args.target_responses)
    rows.sort(key=lambda row: row["index"])
    splits = assign_splits(rows, args.split_seed)
    rows = [row for row in rows if splits[row["index"]] == args.split]
    if args.max_responses >= 0:
        rows = rows[: args.max_responses]
    if not rows:
        raise ValueError(f"No target responses found for split {args.split!r}")
    if any("output_token_ids" not in row for row in rows):
        raise ValueError("Target responses do not contain exact output token IDs")

    target_models = {row["model"] for row in rows}
    if len(target_models) != 1:
        raise ValueError("Target responses contain multiple target models")
    tokenizer = AutoTokenizer.from_pretrained(target_models.pop())
    drafter = (
        AutoModelForCausalLM.from_pretrained(
            args.draft_model,
            dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    drafter.requires_grad_(False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "response_index",
        "branch_index",
        "start_position",
        "observed_length",
        "accepted_length",
    ]
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for row in tqdm(rows, desc="Collecting acceptance branches", unit="response"):
            prompt_ids = prompt_token_ids(tokenizer, row)
            for branch_index, (start, observed, accepted) in enumerate(
                collect_response(
                    drafter,
                    prompt_ids,
                    row["output_token_ids"],
                    args.max_gamma,
                )
            ):
                writer.writerow(
                    {
                        "response_index": row["index"],
                        "branch_index": branch_index,
                        "start_position": start,
                        "observed_length": observed,
                        "accepted_length": accepted,
                    }
                )
    print("saved", args.output)
