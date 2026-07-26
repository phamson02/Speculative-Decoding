"""Collect Qwen target-model responses for the CodeAlpaca instructions."""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation import ContinuousBatchingConfig


def format_prompt(tokenizer, sample):
    content = sample["instruction"]
    if sample["input"].strip():
        content += f"\n\nInput:\n{sample['input']}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def completed_indices(path, dataset_name, split, model_name):
    completed = set()
    if not path.exists():
        return completed

    with path.open() as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from error
            if "output_token_ids" not in row:
                raise ValueError(
                    f"{path} does not contain exact generated token IDs; "
                    "rerun with --overwrite"
                )
            if (
                row.get("dataset") != dataset_name
                or row.get("split") != split
                or row.get("model") != model_name
            ):
                raise ValueError(
                    f"{path} contains rows from a different collection configuration"
                )
            completed.add(row["index"])
    return completed


def main(args):
    if args.num_samples < -1:
        raise ValueError("--num-samples must be -1 or non-negative")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    output_path = Path(args.output)
    dataset = load_dataset(args.dataset, split=args.split)
    required_columns = {"instruction", "input", "output"}
    if missing := required_columns - set(dataset.column_names):
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    limit = (
        len(dataset) if args.num_samples == -1 else min(args.num_samples, len(dataset))
    )
    completed = (
        set()
        if args.overwrite
        else completed_indices(
            output_path,
            args.dataset,
            args.split,
            args.model,
        )
    )
    pending = [index for index in range(limit) if index not in completed]
    if not pending:
        print(
            f"Nothing to collect; {output_path} already contains all {limit} samples."
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    generation_config = model.generation_config
    generation_config.do_sample = False
    generation_config.num_beams = 1
    generation_config.repetition_penalty = 1.0
    generation_config.max_new_tokens = args.max_new_tokens
    generation_config.pad_token_id = tokenizer.pad_token_id
    batching_config = ContinuousBatchingConfig(
        max_memory_percent=0.8,
        max_requests_per_batch=args.batch_size,
        use_async_batching=True,
        use_cuda_graph=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "a"
    with (
        output_path.open(mode) as output_file,
        tqdm(
            total=len(pending), desc="Collecting target responses", unit="sample"
        ) as progress,
        model.continuous_batching_context_manager(
            generation_config=generation_config,
            continuous_batching_config=batching_config,
        ) as manager,
    ):
        for index in pending:
            prompt = format_prompt(tokenizer, dataset[index])
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            manager.add_request(prompt_ids, request_id=str(index))

        remaining = len(pending)
        while remaining:
            result = manager.get_result(timeout=1)
            if result is None:
                continue
            if result.error is not None:
                raise RuntimeError(
                    f"Generation failed for sample {result.request_id}: {result.error}"
                )
            if not result.is_finished():
                continue

            index = int(result.request_id)
            sample = dataset[index]
            token_ids = result.generated_tokens
            response = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            row = {
                "index": index,
                "instruction": sample["instruction"],
                "input": sample["input"],
                "output": response.strip(),
                "output_token_ids": token_ids,
                "source_output": sample["output"],
                "model": args.model,
                "dataset": args.dataset,
                "split": args.split,
            }
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output_file.flush()
            progress.update(1)
            remaining -= 1

    print(f"Saved {len(pending)} responses to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", default="sahil2801/CodeAlpaca-20k")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--output", default="pacer/codealpaca_qwen2.5_3b_responses.jsonl"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Number of samples to collect; -1 uses the full split.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Maximum number of requests active at once.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Maximum generated tokens per response.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output instead of resuming it.",
    )
    main(parser.parse_args())
