"""Sweep PACER's threshold growth factor rho on HumanEval or GSM8K.

rho scales the block acceptance threshold after every accepted block, so it
trades draft forwards against target verifications: rho = 1.00 leaves the
threshold flat, larger values shorten windows as a cycle goes on.

All rho values share one process and one compile — rho changes no tensor
shapes, only the stopping arithmetic — so the comparison is not confounded by
different CUDA-graph state. Each value is measured once per pass, and the
passes run in opposite orders, so drift over the session shows up as a
disagreement between passes rather than as a trend across rho.

    python scripts/sweep_pacer_rho.py --dataset humaneval --full-dataset --passes 1
    python scripts/sweep_pacer_rho.py --dataset gsm8k --full-dataset --passes 1
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_configs import append_csv, peak_mib, timed_generate
from torch._dynamo.utils import counters

from pacer.runtime import block_aligned_horizon, load_verifier
from run_pacer_lite import pacer_generate
from run_pacer_lite import warmup_compile as pacer_warmup_compile
from utils import STATIC_CACHE_LEN, stop_token

MAX_TIMED_ATTEMPTS = 3

FIELDS = [
    "pass",
    "block_size",
    "rho",
    "threshold",
    "model_horizon",
    "task_id",
    "num_tokens",
    "decode_seconds",
    "steps",
    "draft_forwards",
    "target_forwards",
    "verifier_forwards",
    "mean_acceptance",
    "peak_alloc_mib",
]


def timed_without_compile(fn, task_id):
    """Discard and retry an attempt if Dynamo compiles inside its timing."""
    for attempt in range(1, MAX_TIMED_ATTEMPTS + 1):
        compiled_before = counters["frames"]["total"]
        torch.cuda.reset_peak_memory_stats()
        result, elapsed = timed_generate(fn)
        compiled = counters["frames"]["total"] - compiled_before
        if not compiled:
            return result, elapsed, peak_mib()
        tqdm.write(
            f"{task_id}: discarded timed attempt {attempt} after "
            f"{compiled} frame(s) compiled"
        )
    raise RuntimeError(
        f"{task_id}: compilation did not stabilize after "
        f"{MAX_TIMED_ATTEMPTS} timed attempts"
    )


def run_one(drafter, target, verifier, prompts, stop_token_id, rho, index, args):
    """Time every prompt at one rho, after a short untimed burn-in that forces
    any target-verify shape this policy reaches to compile outside the clock."""
    for _, input_ids in prompts[: args.burn_in]:
        pacer_generate(
            drafter,
            target,
            verifier,
            input_ids,
            stop_token_id,
            args.max_new_tokens,
            args.block_size,
            args.threshold,
            rho,
            args.max_window,
            use_compile=True,
        )

    rows = []
    for task_id, input_ids in tqdm(prompts, desc=f"pass {index} rho={rho:.2f}"):
        (output, stats), elapsed, peak = timed_without_compile(
            lambda start_timer, ids=input_ids: pacer_generate(
                drafter,
                target,
                verifier,
                ids,
                stop_token_id,
                args.max_new_tokens,
                args.block_size,
                args.threshold,
                rho,
                args.max_window,
                use_compile=True,
                on_prefill_done=start_timer,
            ),
            task_id,
        )
        rows.append(
            {
                "pass": index,
                "block_size": args.block_size,
                "rho": rho,
                "threshold": args.threshold,
                "model_horizon": args.model_horizon,
                "task_id": task_id,
                "num_tokens": len(output),
                "decode_seconds": elapsed,
                "steps": stats["steps"],
                "draft_forwards": stats["drafter_calls"],
                "target_forwards": stats["target_calls"],
                "verifier_forwards": stats["verifier_calls"],
                "mean_acceptance": stats["mean_accepted"],
                "peak_alloc_mib": peak,
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict[float, dict[int, dict[str, float]]]:
    """Aggregate throughput and verifier forwards for each rho and pass."""
    totals: dict[tuple[float, int], dict[str, float]] = {}
    for row in rows:
        key = (row["rho"], row["pass"])
        total = totals.setdefault(
            key, {"tokens": 0.0, "seconds": 0.0, "verifier_forwards": 0.0}
        )
        total["tokens"] += row["num_tokens"]
        total["seconds"] += row["decode_seconds"]
        total["verifier_forwards"] += row["verifier_forwards"]
    out: dict[float, dict[int, dict[str, float]]] = {}
    for (rho, index), total in totals.items():
        out.setdefault(rho, {})[index] = {
            "tokens_per_second": total["tokens"] / total["seconds"],
            "verifier_forwards": total["verifier_forwards"],
        }
    return out


def load_prompts(tokenizer, dataset_name, full_dataset, num_prompts):
    """Load raw HumanEval stubs or chat-formatted GSM8K questions."""
    if dataset_name == "humaneval":
        dataset = load_dataset("openai/openai_humaneval", split="test")
        make_prompt = lambda sample: tokenizer(sample["prompt"])["input_ids"]
        task_id = lambda index, sample: sample["task_id"]
    else:
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        make_prompt = lambda sample: tokenizer.apply_chat_template(
            [{"role": "user", "content": sample["question"]}],
            add_generation_prompt=True,
        )["input_ids"]
        task_id = lambda index, sample: f"GSM8K/{index}"

    if not full_dataset:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))
    return [
        (task_id(index, sample), make_prompt(sample))
        for index, sample in enumerate(dataset)
    ]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    prompts = load_prompts(
        tokenizer,
        args.dataset,
        args.full_dataset,
        args.num_prompts,
    )
    stop_token_id = stop_token(tokenizer, args.stop_token)

    common = {"dtype": torch.bfloat16, "attn_implementation": "flex_fa4"}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **common).to(
        "cuda"
    )
    drafter = AutoModelForCausalLM.from_pretrained(args.draft_model, **common).to(
        "cuda"
    )
    target.eval()
    drafter.eval()
    verifier, checkpoint = load_verifier(args.verifier, drafter, "flex_fa4")
    args.model_horizon = block_aligned_horizon(checkpoint["max_gamma"], args.block_size)
    args.max_window = args.model_horizon
    span = (
        max(len(ids) for _, ids in prompts)
        + args.max_new_tokens
        + args.model_horizon
        + 1
    )
    assert span <= STATIC_CACHE_LEN, (
        f"{span} tokens exceed the static cache capacity {STATIC_CACHE_LEN}"
    )

    print("Compiling decode graphs...")
    pacer_warmup_compile(
        drafter,
        target,
        verifier,
        tokenizer,
        args.max_new_tokens,
        args.block_size,
        args.threshold,
        args.rhos[0],
        args.max_window,
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = []
    for index in range(args.passes):
        # Opposite orders, so session drift cannot masquerade as a rho trend.
        order = args.rhos if index % 2 == 0 else list(reversed(args.rhos))
        for rho in order:
            rows += run_one(
                drafter, target, verifier, prompts, stop_token_id, rho, index, args
            )
    print(f"Finished in {time.perf_counter() - start:.1f}s")

    append_csv(Path(args.output), FIELDS, rows)

    table = summarise(rows)
    passes = sorted({row["pass"] for row in rows})
    header = "  ".join(f"pass {index:>1}" for index in passes)
    print(
        f"\nb={args.block_size}, t0={args.threshold}, "
        f"model horizon {args.model_horizon}, {len(prompts)} prompts"
    )
    print(f"{'rho':>6}  {header}    mean  {'verifier fwd.':>13}")
    for rho in sorted(table):
        per_pass = table[rho]
        cells = "  ".join(
            f"{per_pass[index]['tokens_per_second']:6.2f}" for index in passes
        )
        mean = sum(result["tokens_per_second"] for result in per_pass.values()) / len(
            per_pass
        )
        verifier_forwards = sum(
            result["verifier_forwards"] for result in per_pass.values()
        ) / len(per_pass)
        print(f"{rho:6.2f}  {cells}  {mean:6.2f}  {verifier_forwards:13,.0f}")
    best = max(
        table,
        key=lambda rho: (
            sum(result["tokens_per_second"] for result in table[rho].values())
            / len(table[rho])
        ),
    )
    print(f"\nBest mean throughput at rho = {best:.2f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--verifier",
        default="pacer/experiments/verifiers/layer1/best.pt",
    )
    parser.add_argument(
        "--rhos",
        nargs="+",
        type=float,
        default=[1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09],
    )
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument(
        "--dataset", choices=["humaneval", "gsm8k"], default="humaneval"
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=2,
        help="Measurement passes; odd ones run the rho list in reverse.",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=2,
        help="Untimed prompts before each rho, to keep compiles off the clock.",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--num-prompts", type=int, default=20)
    dataset_group.add_argument("--full-dataset", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--stop-token", default="<|endoftext|>")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.output is None:
        args.output = f"benchmarks/pacer_rho_sweep/{args.dataset}/rho_sweep.csv"
    main()
