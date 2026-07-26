"""Collect trajectory draft branches and frozen draft hidden states."""

import argparse
import json
import multiprocessing as mp
import os
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM


JsonObject = dict[str, Any]
DATASET_FORMAT = "packed_trajectory_safetensors_v1"
METADATA_SCHEMA = pa.schema(
    [
        ("index", pa.int32()),
        ("data_split", pa.string()),
        ("prompt_input_ids", pa.list_(pa.int32())),
        ("target_response_ids", pa.list_(pa.int32())),
        ("prompt_offset", pa.int64()),
        ("prompt_length", pa.int32()),
        ("response_offset", pa.int64()),
        ("response_length", pa.int32()),
        (
            "branches",
            pa.list_(
                pa.struct(
                    [
                        ("start_position", pa.int32()),
                        ("draft_token_ids", pa.list_(pa.int32())),
                        ("target_token_ids", pa.list_(pa.int32())),
                        ("first_mismatch", pa.int32()),
                        ("acceptance_labels", pa.list_(pa.int8())),
                    ]
                )
            ),
        ),
        (
            "packs",
            pa.list_(
                pa.struct(
                    [
                        ("branch_indices", pa.list_(pa.int32())),
                        ("response_prefix_length", pa.int32()),
                        ("feature_offset", pa.int64()),
                        ("feature_length", pa.int32()),
                    ]
                )
            ),
        ),
    ]
)


def prompt_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    row: JsonObject,
) -> list[int]:
    content = row["instruction"]
    if row["input"].strip():
        content += f"\n\nInput:\n{row['input']}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
    )["input_ids"]


@torch.no_grad()
def draft_forward(
    drafter: Qwen2ForCausalLM,
    token_ids: list[int],
    cache: Cache,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = drafter.model(
        input_ids=torch.tensor([token_ids], device="cuda"),
        past_key_values=cache,
        use_cache=True,
    )
    next_logits = drafter.lm_head(output.last_hidden_state[:, -1])[0]
    return output.last_hidden_state[0], next_logits


def split_branch_packs(
    prompt_length: int,
    branches: list[JsonObject],
    draft_hidden_states: list[torch.Tensor],
    max_packed_tokens: int,
) -> list[JsonObject]:
    packs = []
    branch_indices = []
    draft_length = 0

    for branch_index, hidden_states in enumerate(draft_hidden_states):
        start_position = branches[branch_index]["start_position"]
        candidate_length = (
            prompt_length + start_position + draft_length + len(hidden_states)
        )
        if branch_indices and candidate_length > max_packed_tokens:
            packs.append(
                {
                    "branch_indices": branch_indices,
                    "response_prefix_length": branches[branch_indices[-1]][
                        "start_position"
                    ],
                    "draft_hidden_states": torch.cat(
                        [draft_hidden_states[index] for index in branch_indices]
                    ),
                }
            )
            branch_indices = []
            draft_length = 0
            candidate_length = prompt_length + start_position + len(hidden_states)

        if candidate_length > max_packed_tokens:
            raise ValueError(
                f"Branch {branch_index} needs {candidate_length} packed tokens, "
                f"exceeding --max-packed-tokens {max_packed_tokens}"
            )
        branch_indices.append(branch_index)
        draft_length += len(hidden_states)

    if branch_indices:
        packs.append(
            {
                "branch_indices": branch_indices,
                "response_prefix_length": branches[branch_indices[-1]][
                    "start_position"
                ],
                "draft_hidden_states": torch.cat(
                    [draft_hidden_states[index] for index in branch_indices]
                ),
            }
        )
    return packs


@torch.no_grad()
def collect_response(
    drafter: Qwen2ForCausalLM,
    prompt_ids: list[int],
    target_ids: list[int],
    max_gamma: int,
    max_packed_tokens: int,
) -> tuple[list[JsonObject], list[JsonObject], JsonObject]:
    if not target_ids:
        raise ValueError("Target response must contain at least one token")
    draft_cache = DynamicCache(config=drafter.config)
    eos_token_ids = drafter.config.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = {eos_token_ids}
    else:
        eos_token_ids = set(eos_token_ids or [])
    prompt_hidden_states, next_logits = draft_forward(drafter, prompt_ids, draft_cache)
    predicting_hidden_state = prompt_hidden_states[-1]
    response_hidden_states: list[torch.Tensor] = []
    branch_hidden_states: list[torch.Tensor] = []
    branches: list[JsonObject] = []
    prefix_length = 0

    while prefix_length < len(target_ids):
        committed_length = draft_cache.get_seq_length()
        draft_ids = []
        predicting_hidden_states = []
        draft_token_hidden_states = []
        for _ in range(min(max_gamma, len(target_ids) - prefix_length)):
            draft_id = int(next_logits.argmax())
            predicting_hidden_states.append(predicting_hidden_state)
            hidden_states, next_logits = draft_forward(drafter, [draft_id], draft_cache)
            draft_ids.append(draft_id)
            predicting_hidden_state = hidden_states[0]
            draft_token_hidden_states.append(predicting_hidden_state)
            if draft_id in eos_token_ids:
                break

        target_window = target_ids[prefix_length : prefix_length + len(draft_ids)]
        accepted = 0
        while (
            accepted < len(target_window)
            and draft_ids[accepted] == target_window[accepted]
        ):
            accepted += 1

        bonus_token_id = None
        if accepted == max_gamma and prefix_length + accepted < len(target_ids):
            bonus_token_id = target_ids[prefix_length + accepted]

        committed_token_id = None
        if accepted < len(target_window):
            committed_token_id = target_window[accepted]
        elif bonus_token_id is not None:
            committed_token_id = bonus_token_id

        branches.append(
            {
                "start_position": prefix_length,
                "draft_token_ids": draft_ids,
                "target_token_ids": target_window,
                "first_mismatch": accepted if accepted < len(draft_ids) else None,
                "acceptance_labels": [1] * accepted + [0] * (len(draft_ids) - accepted),
            }
        )
        branch_hidden_states.append(
            torch.stack(predicting_hidden_states).to("cpu", torch.bfloat16)
        )

        response_hidden_states.extend(draft_token_hidden_states[:accepted])
        draft_cache.crop(committed_length + accepted)
        if committed_token_id is not None:
            hidden_states, next_logits = draft_forward(
                drafter, [committed_token_id], draft_cache
            )
            predicting_hidden_state = hidden_states[0]
            response_hidden_states.append(predicting_hidden_state)

        prefix_length += accepted + int(committed_token_id is not None)
        expected_length = len(prompt_ids) + prefix_length
        if draft_cache.get_seq_length() != expected_length:
            raise RuntimeError("Draft cache and committed target prefix diverged")

    if len(response_hidden_states) != len(target_ids):
        raise RuntimeError("Collected response hidden states have the wrong length")
    packs = split_branch_packs(
        len(prompt_ids),
        branches,
        branch_hidden_states,
        max_packed_tokens,
    )
    features = {
        "prompt_hidden_states": prompt_hidden_states.to("cpu", torch.bfloat16),
        "response_hidden_states": torch.stack(response_hidden_states).to(
            "cpu", torch.bfloat16
        ),
        "packs": [
            {"draft_hidden_states": pack.pop("draft_hidden_states")} for pack in packs
        ],
    }
    return branches, packs, features


def load_rows(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open() as f:
        for line_number, line in enumerate(f, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from error
    return rows


def assign_splits(
    rows: list[JsonObject],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[int, str]:
    indices = [row["index"] for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError("Input contains duplicate dataset indices")
    shuffled = sorted(indices)
    random.Random(seed).shuffle(shuffled)
    val_size = round(len(shuffled) * val_fraction)
    test_size = round(len(shuffled) * test_fraction)
    train_size = len(shuffled) - val_size - test_size
    if train_size < 1:
        raise ValueError("The split leaves no training responses")

    splits = {index: "train" for index in shuffled[:train_size]}
    splits.update(
        {index: "val" for index in shuffled[train_size : train_size + val_size]}
    )
    splits.update({index: "test" for index in shuffled[train_size + val_size :]})
    return splits


def write_json_atomic(path: Path, value: JsonObject) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary_path.write_text(json.dumps(value, indent=2) + "\n")
    temporary_path.replace(path)


def shard_is_complete(
    metadata_path: Path,
    features_path: Path,
    expected_indices: list[int],
) -> bool:
    if not metadata_path.exists() or not features_path.exists():
        return False
    table = pq.read_table(metadata_path, columns=["index"])
    if table.column("index").to_pylist() != expected_indices:
        raise ValueError(f"{metadata_path} contains unexpected response indices")
    with safe_open(features_path, framework="pt", device="cpu") as features:
        if features.keys() != ["hidden_states"]:
            raise ValueError(f"{features_path} has unexpected tensor names")
        shape = features.get_slice("hidden_states").get_shape()
        if len(shape) != 2:
            raise ValueError(f"{features_path} has an invalid hidden-state tensor")
    return True


def collect_shard(
    drafter: Qwen2ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    rows: list[JsonObject],
    splits: dict[int, str],
    max_gamma: int,
    max_packed_tokens: int,
    progress: tqdm,
) -> tuple[list[JsonObject], torch.Tensor]:
    metadata_rows = []
    feature_tensors = []
    feature_offset = 0
    for row in rows:
        prompt_ids = prompt_token_ids(tokenizer, row)
        target_ids = row["output_token_ids"]
        branches, packs, features = collect_response(
            drafter,
            prompt_ids,
            target_ids,
            max_gamma,
            max_packed_tokens,
        )

        prompt_states = features["prompt_hidden_states"]
        prompt_offset = feature_offset
        feature_offset += len(prompt_states)
        feature_tensors.append(prompt_states)

        response_states = features["response_hidden_states"]
        response_offset = feature_offset
        feature_offset += len(response_states)
        feature_tensors.append(response_states)

        for pack, pack_features in zip(packs, features["packs"], strict=True):
            draft_states = pack_features["draft_hidden_states"]
            pack["feature_offset"] = feature_offset
            pack["feature_length"] = len(draft_states)
            feature_offset += len(draft_states)
            feature_tensors.append(draft_states)

        metadata_rows.append(
            {
                "index": row["index"],
                "data_split": splits[row["index"]],
                "prompt_input_ids": prompt_ids,
                "target_response_ids": target_ids,
                "prompt_offset": prompt_offset,
                "prompt_length": len(prompt_states),
                "response_offset": response_offset,
                "response_length": len(response_states),
                "branches": branches,
                "packs": packs,
            }
        )
        progress.update()

    return metadata_rows, torch.cat(feature_tensors).contiguous()


def collect(
    args: argparse.Namespace,
    worker_id: int,
    progress_lock: Any = None,
) -> None:
    if progress_lock is not None:
        tqdm.set_lock(progress_lock)
    if args.max_gamma < 1:
        raise ValueError("--max-gamma must be positive")
    if args.max_packed_tokens < 1:
        raise ValueError("--max-packed-tokens must be positive")
    if args.num_samples < -1:
        raise ValueError("--num-samples must be -1 or non-negative")
    if args.shard_size < 1:
        raise ValueError("--shard-size must be positive")
    if not 0 <= args.val_fraction < 1:
        raise ValueError("--val-fraction must be in [0, 1)")
    if not 0 <= args.test_fraction < 1:
        raise ValueError("--test-fraction must be in [0, 1)")
    if args.val_fraction + args.test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1")

    rows = load_rows(Path(args.input))
    rows.sort(key=lambda row: row["index"])
    if args.num_samples >= 0:
        rows = rows[: args.num_samples]
    if not rows:
        print("No target responses found.")
        return
    splits = assign_splits(
        rows,
        args.split_seed,
        args.val_fraction,
        args.test_fraction,
    )

    target_models = {row["model"] for row in rows}
    if len(target_models) != 1:
        raise ValueError("Input contains responses from multiple target models")
    target_model = target_models.pop()
    if any("output_token_ids" not in row for row in rows):
        raise ValueError(
            "Input lacks exact generated token IDs; rerun the response collector "
            "with --overwrite"
        )

    output_dir = Path(args.output_dir)
    metadata_dir = output_dir / "metadata"
    features_dir = output_dir / "features"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    num_shards = (len(rows) + args.shard_size - 1) // args.shard_size
    split_counts = {
        split: sum(value == split for value in splits.values())
        for split in ("train", "val", "test")
    }
    manifest = {
        "format": DATASET_FORMAT,
        "num_responses": len(rows),
        "num_shards": num_shards,
        "shard_size": args.shard_size,
        "draft_model": args.draft_model,
        "target_model": target_model,
        "max_gamma": args.max_gamma,
        "max_packed_tokens": args.max_packed_tokens,
        "split_seed": args.split_seed,
        "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "split_counts": split_counts,
    }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not args.overwrite:
        existing_manifest = json.loads(manifest_path.read_text())
        if existing_manifest != manifest:
            raise ValueError(
                f"{manifest_path} contains a different dataset configuration"
            )
    else:
        write_json_atomic(manifest_path, manifest)

    assigned_shards = list(range(worker_id, num_shards, args.num_workers))
    pending_shards = []
    for shard_index in assigned_shards:
        start = shard_index * args.shard_size
        shard_rows = rows[start : start + args.shard_size]
        metadata_path = metadata_dir / f"shard-{shard_index:05d}.parquet"
        features_path = features_dir / f"shard-{shard_index:05d}.safetensors"
        expected_indices = [row["index"] for row in shard_rows]
        if args.overwrite or not shard_is_complete(
            metadata_path, features_path, expected_indices
        ):
            pending_shards.append(shard_index)

    if not pending_shards:
        print(
            f"Worker {worker_id} has nothing to collect; all "
            f"{len(assigned_shards)} assigned shards are complete."
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(target_model)
    drafter = (
        AutoModelForCausalLM.from_pretrained(args.draft_model, dtype=torch.bfloat16)
        .cuda()
        .eval()
    )
    drafter.requires_grad_(False)

    pending_responses = sum(
        len(rows[shard_index * args.shard_size : (shard_index + 1) * args.shard_size])
        for shard_index in pending_shards
    )
    progress = tqdm(
        total=pending_responses,
        desc=f"Worker {worker_id}",
        unit="response",
        position=worker_id,
    )
    with progress:
        for shard_index in pending_shards:
            start = shard_index * args.shard_size
            shard_rows = rows[start : start + args.shard_size]
            metadata_path = metadata_dir / f"shard-{shard_index:05d}.parquet"
            features_path = features_dir / f"shard-{shard_index:05d}.safetensors"
            metadata_rows, hidden_states = collect_shard(
                drafter,
                tokenizer,
                shard_rows,
                splits,
                args.max_gamma,
                args.max_packed_tokens,
                progress,
            )
            metadata_tmp = metadata_path.with_name(
                f".{metadata_path.name}.{os.getpid()}.tmp"
            )
            features_tmp = features_path.with_name(
                f".{features_path.name}.{os.getpid()}.tmp"
            )
            metadata_tmp.unlink(missing_ok=True)
            features_tmp.unlink(missing_ok=True)
            pq.write_table(
                pa.Table.from_pylist(metadata_rows, schema=METADATA_SCHEMA),
                metadata_tmp,
                compression="zstd",
            )
            save_file({"hidden_states": hidden_states}, str(features_tmp))
            features_tmp.replace(features_path)
            metadata_tmp.replace(metadata_path)
            write_json_atomic(manifest_path, manifest)

    print(
        f"Worker {worker_id} collected {len(pending_shards)} of "
        f"{num_shards} shards in {output_dir}"
    )


def main(args: argparse.Namespace) -> None:
    if args.num_workers < 1:
        raise ValueError("--num-workers must be positive")
    if args.num_workers == 1:
        collect(args, 0)
        return

    context = mp.get_context("spawn")
    progress_lock = context.RLock()
    workers = [
        context.Process(
            target=collect,
            args=(args, worker_id, progress_lock),
            name=f"label-worker-{worker_id}",
        )
        for worker_id in range(args.num_workers)
    ]
    print(f"Starting {args.num_workers} parallel draft-model workers")
    for worker in workers:
        worker.start()

    try:
        while any(worker.exitcode is None for worker in workers):
            for worker in workers:
                worker.join(timeout=0.2)
            failed = [worker for worker in workers if worker.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(
                    ", ".join(
                        f"{worker.name} exited with code {worker.exitcode}"
                        for worker in failed
                    )
                )
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default="pacer/codealpaca_qwen2.5_3b_responses.jsonl"
    )
    parser.add_argument("--output-dir", default="pacer/codealpaca_acceptance_dataset")
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-gamma", type=int, default=50)
    parser.add_argument("--max-packed-tokens", type=int, default=32768)
    parser.add_argument("--num-samples", type=int, default=-1)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    main(parser.parse_args())
