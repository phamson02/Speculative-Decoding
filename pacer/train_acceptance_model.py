"""Train a draft-token acceptance verifier from packed trajectories."""

import argparse
import gc
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from pacer.acceptance_model import DraftBlockAcceptanceModel


compiled_create_block_mask = torch.compile(create_block_mask)
JsonObject = dict[str, Any]
DATASET_FORMAT = "packed_trajectory_safetensors_v1"


class PackedBatch(NamedTuple):
    hidden_states: torch.Tensor
    draft_positions: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: BlockMask
    prefix_length: int
    labels: torch.Tensor


def index_rows(
    dataset_dir: Path,
    limit: int,
    draft_model: str,
    max_gamma: int,
    max_packed_tokens: int,
) -> tuple[dict[str, dict[int, list[int]]], JsonObject]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != DATASET_FORMAT:
        raise ValueError("Dataset does not use Parquet/Safetensors trajectory shards")
    if manifest.get("draft_model") != draft_model:
        raise ValueError("Dataset uses a different draft model")
    if manifest.get("max_gamma") != max_gamma:
        raise ValueError("Dataset uses a different max_gamma")
    if manifest.get("max_packed_tokens") != max_packed_tokens:
        raise ValueError("Dataset uses a different max_packed_tokens")

    shard_rows = {split: {} for split in ("train", "val", "test")}
    split_counts = {split: 0 for split in shard_rows}
    for shard_index in range(manifest["num_shards"]):
        metadata_path = dataset_dir / "metadata" / f"shard-{shard_index:05d}.parquet"
        features_path = (
            dataset_dir / "features" / f"shard-{shard_index:05d}.safetensors"
        )
        if not metadata_path.exists() or not features_path.exists():
            raise ValueError(f"Dataset shard {shard_index} is incomplete")
        splits = pq.read_table(metadata_path, columns=["data_split"]).column(0)
        for row_index, split in enumerate(splits.to_pylist()):
            if split not in shard_rows:
                raise ValueError(f"Invalid data split {split!r} in {metadata_path}")
            if limit < 0 or split_counts[split] < limit:
                shard_rows[split].setdefault(shard_index, []).append(row_index)
                split_counts[split] += 1

    return shard_rows, manifest


def iter_rows(
    dataset_dir: Path,
    shard_rows: dict[int, list[int]],
    shuffle_seed: int | None = None,
) -> Iterator[tuple[JsonObject, torch.Tensor]]:
    shards = list(shard_rows.items())
    random_generator = random.Random(shuffle_seed)
    if shuffle_seed is not None:
        random_generator.shuffle(shards)
    for shard_index, row_indices in shards:
        row_indices = row_indices.copy()
        if shuffle_seed is not None:
            random_generator.shuffle(row_indices)
        metadata_path = dataset_dir / "metadata" / f"shard-{shard_index:05d}.parquet"
        features_path = (
            dataset_dir / "features" / f"shard-{shard_index:05d}.safetensors"
        )
        rows = pq.read_table(metadata_path).to_pylist()
        hidden_states = load_file(str(features_path), device="cpu")["hidden_states"]
        for row_index in row_indices:
            yield rows[row_index], hidden_states


def make_branch_mask(
    token_types: torch.Tensor,
    response_positions: torch.Tensor,
    branch_ids: torch.Tensor,
) -> BlockMask:
    def mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        query_is_draft = token_types[query_index] == 2
        key_is_prompt = token_types[key_index] == 0
        key_is_response_prefix = (token_types[key_index] == 1) & (
            response_positions[key_index] < branch_ids[query_index]
        )
        key_is_same_branch = (token_types[key_index] == 2) & (
            branch_ids[key_index] == branch_ids[query_index]
        )
        allowed_for_draft = key_is_prompt | key_is_response_prefix | key_is_same_branch
        return (query_index >= key_index) & (~query_is_draft | allowed_for_draft)

    length = len(token_types)
    return compiled_create_block_mask(
        mask_mod,
        B=1,
        H=None,
        Q_LEN=length,
        KV_LEN=length,
        device=token_types.device,
        BLOCK_SIZE=128,
    )


def build_pack(
    row: JsonObject,
    hidden_states: torch.Tensor,
    pack_index: int,
) -> PackedBatch:
    pack = row["packs"][pack_index]
    branch_indices = pack["branch_indices"]
    if not branch_indices:
        raise ValueError("A pack must contain at least one complete branch")
    response_length = pack["response_prefix_length"]
    expected_response_length = max(
        row["branches"][index]["start_position"] for index in branch_indices
    )
    if response_length != expected_response_length:
        raise ValueError("Pack response prefix does not match its latest branch")
    prompt_start = row["prompt_offset"]
    prompt_hidden_states = hidden_states[
        prompt_start : prompt_start + row["prompt_length"]
    ]
    response_start = row["response_offset"]
    response_hidden_states = hidden_states[
        response_start : response_start + row["response_length"]
    ]
    if response_length > len(response_hidden_states):
        raise ValueError("Pack response prefix exceeds saved response states")
    response_hidden_states = response_hidden_states[:response_length]
    draft_start = pack["feature_offset"]
    draft_hidden_states = hidden_states[
        draft_start : draft_start + pack["feature_length"]
    ]

    branch_lengths = [
        len(row["branches"][index]["acceptance_labels"]) for index in branch_indices
    ]
    if sum(branch_lengths) != len(draft_hidden_states):
        raise ValueError("Packed draft features and labels have different lengths")

    prompt_length = len(prompt_hidden_states)
    prefix_length = prompt_length + response_length
    packed_hidden_states = torch.cat(
        [prompt_hidden_states, response_hidden_states, draft_hidden_states]
    ).to("cuda", torch.float32)
    packed_length = len(packed_hidden_states)

    token_types = torch.empty(packed_length, dtype=torch.int32, device="cuda")
    token_types[:prompt_length] = 0
    token_types[prompt_length:prefix_length] = 1
    token_types[prefix_length:] = 2
    response_positions = torch.full(
        (packed_length,), -1, dtype=torch.int32, device="cuda"
    )
    response_positions[prompt_length:prefix_length] = torch.arange(
        response_length, dtype=torch.int32, device="cuda"
    )
    branch_ids = torch.full((packed_length,), -1, dtype=torch.int32, device="cuda")
    draft_positions = torch.full((packed_length,), -1, dtype=torch.long, device="cuda")

    position_ids = [torch.arange(prefix_length, dtype=torch.long, device="cuda")]
    labels = []
    offset = prefix_length
    for branch_index, branch_length in zip(branch_indices, branch_lengths, strict=True):
        start_position = row["branches"][branch_index]["start_position"]
        relative_positions = torch.arange(
            branch_length, dtype=torch.long, device="cuda"
        )
        branch_ids[offset : offset + branch_length] = start_position
        draft_positions[offset : offset + branch_length] = relative_positions
        position_ids.append(prompt_length + start_position + relative_positions)
        labels.extend(row["branches"][branch_index]["acceptance_labels"])
        offset += branch_length

    position_ids = torch.cat(position_ids).unsqueeze(0)
    draft_positions = draft_positions.unsqueeze(0)
    labels = torch.tensor(labels, dtype=torch.float32, device="cuda")
    attention_mask = make_branch_mask(
        token_types,
        response_positions,
        branch_ids,
    )
    return PackedBatch(
        packed_hidden_states.unsqueeze(0),
        draft_positions,
        position_ids,
        attention_mask,
        prefix_length,
        labels,
    )


def train_response(
    verifier: DraftBlockAcceptanceModel,
    row: JsonObject,
    hidden_states: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    total_tokens = sum(len(branch["acceptance_labels"]) for branch in row["branches"])
    if total_tokens == 0:
        raise ValueError("A response must contain at least one draft label")
    loss_sum = 0.0
    correct = 0
    probability_sum = 0.0

    for pack_index in range(len(row["packs"])):
        batch = build_pack(row, hidden_states, pack_index)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = verifier.forward_packed(
                batch.hidden_states,
                batch.draft_positions,
                batch.position_ids,
                batch.attention_mask,
            )[0, batch.prefix_length :]
            pack_loss = F.binary_cross_entropy_with_logits(
                logits, batch.labels, reduction="sum"
            )
            (pack_loss / total_tokens).backward()

        probabilities = logits.detach().sigmoid()
        loss_sum += float(pack_loss.detach())
        correct += int(((probabilities >= 0.5) == batch.labels.bool()).sum())
        probability_sum += float(probabilities.sum())

    torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
    optimizer.step()
    return {
        "loss_sum": loss_sum,
        "correct": correct,
        "probability_sum": probability_sum,
        "tokens": total_tokens,
    }


def binary_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    loss_sum: float,
) -> dict[str, float]:
    labels = labels.bool()
    predictions = probabilities >= 0.5
    positives = int(labels.sum())
    negatives = len(labels) - positives
    true_positives = int((predictions & labels).sum())
    false_positives = int((predictions & ~labels).sum())
    true_negatives = int((~predictions & ~labels).sum())
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(positives, 1)
    specificity = true_negatives / max(negatives, 1)

    if positives:
        order = probabilities.argsort(descending=True)
        sorted_labels = labels[order]
        precision_at_rank = sorted_labels.cumsum(0) / torch.arange(
            1, len(labels) + 1, dtype=torch.float32
        )
        average_precision = float((precision_at_rank * sorted_labels).sum() / positives)
    else:
        average_precision = 0.0

    return {
        "loss": loss_sum / len(labels),
        "accuracy": (true_positives + true_negatives) / len(labels),
        "precision": precision,
        "recall": recall,
        "balanced_accuracy": (recall + specificity) / 2,
        "average_precision": average_precision,
        "positive_rate": positives / len(labels),
        "acceptance_probability": float(probabilities.mean()),
        "tokens": float(len(labels)),
    }


def policy_metrics(
    branches: list[tuple[torch.Tensor, int]],
    block_size: int,
    max_window: int,
) -> dict[str, float]:
    """Select the policy with the smallest validation oracle-window error."""
    branches = [branch for branch in branches if len(branch[0]) >= max_window]
    if not branches:
        raise ValueError(f"No complete {max_window}-token branches to evaluate")
    probabilities = torch.stack(
        [probabilities[:max_window] for probabilities, _ in branches]
    )
    block_scores = probabilities.unflatten(1, (-1, block_size)).mean(dim=-1)
    accepted_prefixes = torch.tensor([accepted for _, accepted in branches])
    oracle_windows = (
        accepted_prefixes.add(block_size - 1)
        .div(block_size, rounding_mode="floor")
        .mul(block_size)
        .clamp(block_size, max_window)
    )
    num_blocks = max_window // block_size
    best: dict[str, float] | None = None
    for threshold_index in range(10, 91, 5):
        threshold = threshold_index / 100
        for rho in (1.0, 1.03, 1.06):
            thresholds = threshold * rho ** torch.arange(num_blocks)
            continued = (block_scores > thresholds).cumprod(dim=1)
            predicted_windows = (continued.sum(dim=1) + 1).clamp_max(
                num_blocks
            ) * block_size
            differences = predicted_windows - oracle_windows

            count = len(branches)
            candidate = {
                "threshold": threshold,
                "rho": rho,
                "mean_absolute_window_error": float(differences.abs().float().mean()),
                "mean_early_tokens": float((-differences).clamp_min(0).float().mean()),
                "mean_excess_tokens": float(differences.clamp_min(0).float().mean()),
                "exact_window_rate": float((differences == 0).float().mean()),
                "mean_predicted_window": float(predicted_windows.float().mean()),
                "mean_oracle_window": float(oracle_windows.float().mean()),
                "branches": float(count),
            }
            if best is None or (
                candidate["mean_absolute_window_error"],
                -candidate["exact_window_rate"],
                candidate["mean_excess_tokens"],
                candidate["threshold"],
                candidate["rho"],
            ) < (
                best["mean_absolute_window_error"],
                -best["exact_window_rate"],
                best["mean_excess_tokens"],
                best["threshold"],
                best["rho"],
            ):
                best = candidate
    if best is None:
        raise ValueError("Cannot evaluate a policy without trajectory branches")
    return best


@torch.no_grad()
def evaluate_split(
    verifier: DraftBlockAcceptanceModel,
    dataset_dir: Path,
    shard_rows: dict[int, list[int]],
    split: str,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    verifier.eval()
    probabilities = []
    labels = []
    branches: list[tuple[torch.Tensor, int]] = []
    loss_sum = 0.0
    total_rows = sum(len(indices) for indices in shard_rows.values())
    for row, hidden_states in tqdm(
        iter_rows(dataset_dir, shard_rows),
        total=total_rows,
        desc=f"Evaluating {split}",
        unit="response",
    ):
        for pack_index in range(len(row["packs"])):
            batch = build_pack(row, hidden_states, pack_index)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = verifier.forward_packed(
                    batch.hidden_states,
                    batch.draft_positions,
                    batch.position_ids,
                    batch.attention_mask,
                )[0, batch.prefix_length :]
                loss_sum += float(
                    F.binary_cross_entropy_with_logits(
                        logits, batch.labels, reduction="sum"
                    )
                )
            probabilities.append(logits.sigmoid().float().cpu())
            labels.append(batch.labels.bool().cpu())
            offset = 0
            for branch_index in row["packs"][pack_index]["branch_indices"]:
                branch_labels = row["branches"][branch_index]["acceptance_labels"]
                branch_length = len(branch_labels)
                branch_probabilities = probabilities[-1][
                    offset : offset + branch_length
                ]
                branches.append((branch_probabilities, sum(branch_labels)))
                offset += branch_length

    if not labels:
        raise ValueError(f"The {split} split is empty")
    token_metrics = binary_metrics(
        torch.cat(probabilities),
        torch.cat(labels),
        loss_sum,
    )
    policies = {
        str(max_window): policy_metrics(branches, 4, max_window)
        for max_window in (16, 32)
    }
    verifier.train()
    return token_metrics, policies


def print_metrics(name: str, metrics: dict[str, float]) -> None:
    print(
        f"{name}: loss={metrics['loss']:.4f} "
        f"AP={metrics['average_precision']:.4f} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"positive_rate={metrics['positive_rate']:.4f}"
    )


def save_checkpoint(checkpoint_data: JsonObject, path: Path) -> None:
    """Atomically save a checkpoint without leaving a partial artifact."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_data, temporary_path)
    temporary_path.replace(path)


def checkpoint_metadata(
    verifier: DraftBlockAcceptanceModel,
    args: argparse.Namespace,
    manifest: JsonObject,
) -> JsonObject:
    return {
        "draft_model": args.draft_model,
        "max_gamma": args.max_gamma,
        "max_packed_tokens": args.max_packed_tokens,
        "draft_layer": args.draft_layer,
        "draft_layers": verifier.draft_layers,
        "num_layers": verifier.num_layers,
        "split_seed": manifest["split_seed"],
        "val_fraction": manifest["val_fraction"],
        "test_fraction": manifest["test_fraction"],
        "dataset_format": manifest["format"],
    }


def main(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.num_samples < -1:
        raise ValueError("--num-samples must be -1 or non-negative")
    torch.manual_seed(args.seed)
    dataset_dir = Path(args.dataset)
    split_rows, manifest = index_rows(
        dataset_dir,
        args.num_samples,
        args.draft_model,
        args.max_gamma,
        args.max_packed_tokens,
    )
    split_counts = {
        split: sum(len(indices) for indices in split_rows[split].values())
        for split in ("train", "val", "test")
    }
    if any(not split_counts[split] for split in split_counts):
        raise ValueError("Train, validation, and test splits must all be non-empty")
    print(
        f"Responses: train={split_counts['train']:,}, "
        f"val={split_counts['val']:,}, test={split_counts['test']:,} "
        f"(split seed {manifest['split_seed']})"
    )

    # The full draft model is needed only once to clone its final decoder layers.
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, dtype=torch.bfloat16
    ).eval()
    verifier = DraftBlockAcceptanceModel(
        draft_model,
        max_gamma=args.max_gamma,
        draft_layer=args.draft_layer,
        num_layers=args.num_layers,
    )
    del draft_model
    gc.collect()
    verifier = verifier.cuda().float().train()
    if args.gradient_checkpointing:
        verifier.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(verifier.parameters(), lr=args.learning_rate)

    trainable = sum(parameter.numel() for parameter in verifier.parameters())
    print(
        f"Verifier layers: {verifier.draft_layers} | "
        f"trainable parameters: {trainable:,}"
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = output_path.parent / "latest.pt"
    metrics_path = output_path.parent / "metrics.jsonl"
    start_epoch = 0
    best_score = (float("inf"), float("inf"))
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=True,
        )
        if resume_checkpoint.get("num_layers", 1) != verifier.num_layers:
            raise ValueError("Resume checkpoint uses a different verifier depth")
        verifier.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = resume_checkpoint["epoch"]
        best_score = tuple(resume_checkpoint["best_score"])
        print(f"Resuming after epoch {start_epoch} from {args.resume}")

    metadata = checkpoint_metadata(verifier, args, manifest)
    for epoch in range(start_epoch, args.epochs):
        progress = tqdm(
            iter_rows(
                dataset_dir,
                split_rows["train"],
                shuffle_seed=args.seed + epoch,
            ),
            total=split_counts["train"],
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            unit="response",
        )
        loss_sum = probability_sum = 0.0
        correct = tokens = 0
        for row, hidden_states in progress:
            metrics = train_response(
                verifier,
                row,
                hidden_states,
                optimizer,
            )
            loss_sum += metrics["loss_sum"]
            correct += int(metrics["correct"])
            probability_sum += metrics["probability_sum"]
            tokens += int(metrics["tokens"])
            progress.set_postfix(
                loss=f"{loss_sum / tokens:.4f}",
                accuracy=f"{correct / tokens:.3f}",
                probability=f"{probability_sum / tokens:.3f}",
            )

        train_metrics = {
            "loss": loss_sum / tokens,
            "accuracy": correct / tokens,
            "acceptance_probability": probability_sum / tokens,
            "tokens": float(tokens),
        }
        print(
            f"Train: loss={train_metrics['loss']:.4f} "
            f"accuracy={train_metrics['accuracy']:.4f} "
            f"acceptance_probability={train_metrics['acceptance_probability']:.4f}"
        )
        val_metrics, val_policies = evaluate_split(
            verifier,
            dataset_dir,
            split_rows["val"],
            "validation",
        )
        print_metrics("Validation", val_metrics)
        for max_window, policy in val_policies.items():
            print(
                f"Policy cap {max_window}: t0={policy['threshold']:.2f} "
                f"rho={policy['rho']:.2f} "
                f"window_MAE={policy['mean_absolute_window_error']:.3f} "
                f"exact={policy['exact_window_rate']:.3f} "
                f"early={policy['mean_early_tokens']:.3f} "
                f"excess={policy['mean_excess_tokens']:.3f}"
            )

        checkpoint_data = {
            **metadata,
            "model": verifier.state_dict(),
            "epoch": epoch + 1,
            "train_metrics": train_metrics,
            "validation_metrics": val_metrics,
            "validation_policies": val_policies,
        }
        epoch_path = output_path.parent / f"epoch-{epoch + 1:03d}.pt"
        save_checkpoint(checkpoint_data, epoch_path)

        score = (
            val_policies["16"]["mean_absolute_window_error"],
            -val_metrics["average_precision"],
        )
        if score < best_score:
            best_score = score
            save_checkpoint(checkpoint_data, output_path)
            print(f"Saved best checkpoint to {output_path}")

        save_checkpoint(
            {
                **checkpoint_data,
                "optimizer": optimizer.state_dict(),
                "best_score": best_score,
            },
            latest_path,
        )
        with metrics_path.open("a") as metrics_file:
            metrics_file.write(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train": train_metrics,
                        "validation": val_metrics,
                        "policies": val_policies,
                    }
                )
                + "\n"
            )
        print(f"Saved epoch checkpoint to {epoch_path}")

    checkpoint = torch.load(output_path, map_location="cpu", weights_only=True)
    verifier.load_state_dict(checkpoint["model"])
    test_metrics, test_policies = evaluate_split(
        verifier,
        dataset_dir,
        split_rows["test"],
        "test",
    )
    print_metrics("Test", test_metrics)
    checkpoint["test_metrics"] = test_metrics
    checkpoint["test_policies"] = test_policies
    save_checkpoint(checkpoint, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pacer/codealpaca_acceptance_dataset")
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-gamma", type=int, default=50)
    parser.add_argument("--max-packed-tokens", type=int, default=32768)
    parser.add_argument("--draft-layer", type=int, default=-1)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Maximum responses to use from each split; -1 uses all rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", help="Resume from a latest.pt checkpoint")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--output", default="pacer/acceptance_verifier.pt")
    main(parser.parse_args())
