"""Measure single-token decode forward latency for a causal LM.

Modes:
    eager          - sdpa attention, DynamicCache
    compiled       - FlashAttention-4 with live-length cache skipping,
                     StaticCache, torch.compile + CUDA graphs
                     (run_*.py --compile default)
Records one CSV row per (model, mode, batch size) combination. Rows are
appended, so you can benchmark models one at a time across separate runs;
the plotting script (scripts/plot_forward.py) uses the last row when the
same configuration appears twice.

Examples:
    # all modes, default batch sweep
    python scripts/bench_forward.py --model Qwen/Qwen2.5-0.5B-Instruct --label 0.5B

    # a quick eager-only spot check
    python scripts/bench_forward.py --model Qwen/Qwen2.5-3B-Instruct --label 3B \
        --modes eager --batch-sizes 1 8 64
"""

import argparse
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, StaticCache
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import utils  # noqa: F401


@torch.no_grad()
def measure_decode_latency(
    model, forward, cache, batch_size, prompt_len, warmup, iters
):
    """Mean latency (ms) of a batched single-token forward pass with KV cache."""
    device = model.device
    prompt = torch.randint(1000, 2000, (batch_size, prompt_len), device=device)
    # Prefill is not torch.compile-wrapped; attention and cache still follow the
    # selected mode. Only the final prompt logit is needed.
    model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)

    token = torch.full((batch_size, 1), 1234, dtype=torch.long, device=device)
    for _ in range(warmup):  # Compiled mode records its CUDA graph here.
        forward(input_ids=token, past_key_values=cache, use_cache=True)

    # Graph capture can execute the forward more than once and every warmup
    # appends to the cache. Restore the requested context before timing.
    torch.cuda.synchronize()
    cache.reset()
    model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        forward(input_ids=token, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


def main() -> None:
    # Match the CUDA-graph configuration used by generation.
    torch._inductor.config.triton.cudagraph_trees = False
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for mode in args.modes:
        attn = {"eager": "sdpa", "compiled": "flex_fa4"}[mode]
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, attn_implementation=attn
            )
            .to("cuda")
            .eval()
        )
        for batch_size in args.batch_sizes:
            if mode == "eager":
                cache = DynamicCache()
                forward = model.forward
            else:
                # Isolate each shape because compiled callables retain their
                # shape-specific CUDA graph allocations.
                forward = torch.compile(
                    model.forward, mode="reduce-overhead", fullgraph=True
                )
                cache = StaticCache(config=model.config, max_cache_len=args.cache_len)
                for layer in model.model.layers:
                    layer.self_attn._flex_cache = cache
            try:
                ms = measure_decode_latency(
                    model,
                    forward,
                    cache,
                    batch_size,
                    args.prompt_len,
                    args.warmup,
                    args.iters,
                )
            finally:
                if mode != "eager":
                    # Release the layer-held cache reference with the graph.
                    for layer in model.model.layers:
                        layer.self_attn._flex_cache = None
                    torch._dynamo.reset()
                del forward, cache
                gc.collect()
                torch.cuda.empty_cache()

            print(
                f"{args.label} {mode:8s} batch={batch_size:3d}: {ms:7.2f} ms",
                flush=True,
            )
            row = pd.DataFrame(
                [
                    {
                        "date": datetime.now().astimezone().date(),
                        "model": args.label,
                        "mode": mode,
                        "batch_size": batch_size,
                        "prompt_len": args.prompt_len,
                        "cache_len": args.cache_len,
                        "latency_ms": round(ms, 3),
                    }
                ]
            )
            # Preserve completed measurements if a later configuration fails.
            row.to_csv(output, mode="a", header=not output.exists(), index=False)

        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True, help="HF model name.")
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Short name used in the CSV and plot (default: last part of --model).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["eager", "compiled"],
        default=["eager", "compiled"],
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256],
    )
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument(
        "--cache-len",
        type=int,
        default=512,
        help="StaticCache size for compiled mode (capacity, not live attention length).",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--output", type=str, default="benchmarks/forward_times.csv")

    args = parser.parse_args()
    args.label = args.label or args.model.split("/")[-1]
    main()
