"""Calibrate a rho-terminated PACER policy on CodeAlpaca validation."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pacer.acceptance_model import DraftBlockAcceptanceModel
from pacer.runtime import block_aligned_horizon
from pacer.train_acceptance_model import build_pack, index_rows, iter_rows


def policy_inputs(branches, block_size, max_gamma):
    """Build block scores and horizon-capped oracle windows for calibration.

    Each branch contains its per-token acceptance probabilities and the number
    of consecutive draft tokens accepted by the target model.
    """
    horizon = block_aligned_horizon(max_gamma, block_size)
    # Short response-tail branches cannot score every block in the horizon.
    eligible = [branch for branch in branches if len(branch[0]) >= horizon]
    if not eligible:
        raise ValueError(f"No branches contain the required {horizon}-token horizon")
    probabilities = torch.stack(
        [probabilities[:horizon] for probabilities, _ in eligible]
    )
    block_scores = probabilities.unflatten(1, (-1, block_size)).mean(dim=-1)
    accepted = torch.tensor([accepted for _, accepted in eligible])
    # Round acceptance up to a block boundary, then cap it at the model horizon.
    oracle = (
        accepted.add(block_size - 1)
        .div(block_size, rounding_mode="floor")
        .mul(block_size)
        .clamp(block_size, horizon)
    )
    return block_scores, oracle, horizon, len(eligible)


def score_policy(block_scores, oracle, block_size, threshold, rho):
    """Evaluate one geometrically increasing threshold policy."""
    num_blocks = block_scores.shape[1]
    thresholds = threshold * rho ** torch.arange(num_blocks)
    if thresholds[-1] < 1:
        raise ValueError("Policy does not guarantee rho-terminated drafting")
    # Once a threshold reaches one, no probability can pass it.
    stop_block = int((thresholds >= 1).nonzero()[0]) + 1
    # A block is drafted only if every preceding block passed its threshold.
    continued = (block_scores > thresholds).cumprod(dim=1)
    predicted = (continued.sum(dim=1) + 1).clamp_max(num_blocks) * block_size
    differences = predicted - oracle
    return {
        "threshold": threshold,
        "rho": rho,
        "mean_absolute_window_error": float(differences.abs().float().mean()),
        "mean_early_tokens": float(
            (-differences).clamp_min(0).float().mean()
        ),
        "mean_excess_tokens": float(
            differences.clamp_min(0).float().mean()
        ),
        "exact_window_rate": float((differences == 0).float().mean()),
        "mean_predicted_window": float(predicted.float().mean()),
        "mean_oracle_window": float(oracle.float().mean()),
        "last_block_threshold": float(thresholds[-1]),
        "guaranteed_max_window": stop_block * block_size,
    }


def policy_metrics(branches, block_size, max_gamma):
    """Search the threshold grid and return the best validation policy."""
    block_scores, oracle, horizon, eligible = policy_inputs(
        branches, block_size, max_gamma
    )
    candidates = []
    for threshold_index in range(10, 91, 5):
        threshold = threshold_index / 100
        for rho_index in range(101, 121):
            rho = rho_index / 100
            thresholds = threshold * rho ** torch.arange(horizon // block_size)
            if thresholds[-1] >= 1:
                candidates.append(
                    score_policy(block_scores, oracle, block_size, threshold, rho)
                )
    # Prefer low window error, then more exact matches and less excess drafting.
    candidates.sort(
        key=lambda candidate: (
            candidate["mean_absolute_window_error"],
            -candidate["exact_window_rate"],
            candidate["mean_excess_tokens"],
        )
    )
    if not candidates:
        raise ValueError("No rho-terminated policy candidates")
    result = {
        "block_size": block_size,
        "max_gamma": max_gamma,
        "model_horizon": horizon,
        "eligible_branches": eligible,
        "total_branches": len(branches),
        "selection": "minimum window MAE, then exact rate and excess",
        "best": candidates[0],
    }
    return result


@torch.no_grad()
def collect_branches(verifier, dataset_dir, shard_rows):
    """Run the frozen verifier and collect validation branch trajectories."""
    branches = []
    total = sum(len(indices) for indices in shard_rows.values())
    for row, hidden_states in tqdm(
        iter_rows(dataset_dir, shard_rows),
        total=total,
        desc="Evaluating validation",
        unit="response",
    ):
        for pack_index, pack in enumerate(row["packs"]):
            batch = build_pack(row, hidden_states, pack_index)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = verifier.forward_packed(
                    batch.hidden_states,
                    batch.draft_positions,
                    batch.position_ids,
                    batch.attention_mask,
                )[0, batch.prefix_length :]
            probabilities = logits.sigmoid().float().cpu()
            offset = 0
            for branch_index in pack["branch_indices"]:
                labels = row["branches"][branch_index]["acceptance_labels"]
                length = len(labels)
                # Packed logits are contiguous in the same order as the branches.
                branches.append((probabilities[offset : offset + length], sum(labels)))
                offset += length
    return branches


def main(args):
    """Load a trained verifier and calibrate its policy on validation data."""
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset_dir = Path(args.dataset)
    split_rows, _ = index_rows(
        dataset_dir,
        -1,
        checkpoint["draft_model"],
        checkpoint["max_gamma"],
        checkpoint["max_packed_tokens"],
    )
    draft = AutoModelForCausalLM.from_pretrained(
        checkpoint["draft_model"], dtype=torch.bfloat16
    ).eval()
    verifier = DraftBlockAcceptanceModel(
        draft,
        max_gamma=checkpoint["max_gamma"],
        draft_layer=checkpoint["draft_layer"],
        num_layers=checkpoint.get("num_layers", 1),
    )
    del draft
    gc.collect()
    verifier.load_state_dict(checkpoint["model"])
    verifier = verifier.cuda().float().eval()

    branches = collect_branches(verifier, dataset_dir, split_rows["val"])
    result = {
        "checkpoint": args.checkpoint,
        "data_split": "validation",
        "policies": {
            str(block_size): policy_metrics(
                branches,
                block_size,
                checkpoint["max_gamma"],
            )
            for block_size in args.block_sizes
        },
    }
    print(json.dumps(result, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="pacer/experiments/verifiers/layer1/best.pt",
    )
    parser.add_argument(
        "--dataset", default="pacer/codealpaca_acceptance_dataset"
    )
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4])
    parser.add_argument("--output")
    main(parser.parse_args())
