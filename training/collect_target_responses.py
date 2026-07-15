"""Collect Qwen target-model responses for the CodeAlpaca instructions."""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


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
    output_path = Path(args.output)
    dataset = load_dataset(args.dataset, split=args.split)
    required_columns = {"instruction", "input", "output"}
    if missing := required_columns - set(dataset.column_names):
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    limit = (
        len(dataset)
        if args.num_samples == -1
        else min(args.num_samples, len(dataset))
    )
    completed = set() if args.overwrite else completed_indices(
        output_path,
        args.dataset,
        args.split,
        args.model,
    )
    pending = [index for index in range(limit) if index not in completed]
    if not pending:
        print(f"Nothing to collect; {output_path} already contains all {limit} samples.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    ).cuda().eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "a"
    with output_path.open(mode) as output_file, tqdm(
        total=len(pending), desc="Collecting target responses", unit="sample"
    ) as progress:
        for start in range(0, len(pending), args.batch_size):
            indices = pending[start : start + args.batch_size]
            samples = [dataset[index] for index in indices]
            prompts = [format_prompt(tokenizer, sample) for sample in samples]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")

            with torch.inference_mode():
                max_new_tokens = (
                    model.config.max_position_embeddings - inputs["input_ids"].shape[1]
                )
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_length = inputs["input_ids"].shape[1]
            responses = tokenizer.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            for index, sample, response in zip(indices, samples, responses, strict=True):
                row = {
                    "index": index,
                    "instruction": sample["instruction"],
                    "input": sample["input"],
                    "output": response.strip(),
                    "source_output": sample["output"],
                    "model": args.model,
                    "dataset": args.dataset,
                    "split": args.split,
                }
                output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output_file.flush()
            progress.update(len(indices))

    print(f"Saved {len(pending)} responses to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", default="sahil2801/CodeAlpaca-20k")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--output", default="training/codealpaca_qwen2.5_3b_responses.jsonl"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Number of samples to collect; -1 uses the full split.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output instead of resuming it.",
    )
    main(parser.parse_args())
