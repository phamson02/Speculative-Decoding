"""Measure speculative decoding with oracle-selected draft windows."""

import argparse
import time
from collections.abc import Callable

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.cache_utils import DynamicCache

from pacer.runtime import (
    compiled_drafter_step,
    drafter_hidden_step,
)
from run_baseline_ar import autoregressive_generate
from utils import (
    STATIC_CACHE_LEN,
    compiled_forward,
    extract_last_number,
    set_cache_length,
    static_cache,
)

torch._dynamo.config.recompile_limit = 64


@torch.no_grad()
def drafter_match_table(
    drafter: PreTrainedModel,
    input_ids: list[int],
    reference: list[int],
    use_compile: bool,
) -> list[int]:
    """Return consecutive drafter-target matches at every output position."""
    device = drafter.device
    if use_compile:
        cache = static_cache(drafter, STATIC_CACHE_LEN)
        step = compiled_drafter_step(drafter)
    else:
        cache = DynamicCache()
        step = drafter_hidden_step(drafter)
    # Prefill the whole prompt; the final logits propose y[0].
    _, logits = drafter_hidden_step(drafter)(
        torch.tensor([input_ids], dtype=torch.long, device=device), cache
    )
    matches = []
    for i, token in enumerate(reference):
        matches.append(int(logits[0].argmax()) == token)
        if i + 1 < len(reference):
            _, logits = step(
                torch.tensor([[token]], dtype=torch.long, device=device), cache
            )
    match_lengths = [0] * (len(reference) + 1)
    for i in reversed(range(len(reference))):
        match_lengths[i] = match_lengths[i + 1] + 1 if matches[i] else 0
    return match_lengths


@torch.no_grad()
def oracle_generate(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    input_ids: list[int],
    reference: list[int],
    match_lengths: list[int],
    max_window: int,
    block_size: int,
    use_compile: bool = False,
    on_prefill_done: Callable[[], None] | None = None,
    static_cache_len: int = STATIC_CACHE_LEN,
) -> tuple[list[int], dict[str, float]]:
    """Speculative decoding with token-level oracle windows. Returns (y, stats)."""
    device = target.device
    seq = list(input_ids)
    prompt_len = len(seq)
    if use_compile:
        assert prompt_len + len(reference) + max_window + 1 <= static_cache_len
        drafter_cache = static_cache(drafter, static_cache_len)
        target_cache = static_cache(target, static_cache_len)
        drafter_step = compiled_drafter_step(drafter)
        target_fwd = compiled_forward(target)
    else:
        drafter_cache, target_cache = DynamicCache(), DynamicCache()
        drafter_step = drafter_hidden_step(drafter)
        target_fwd = target.forward

    # Decode-loop forward counts, excluding the prefills below.
    drafter_calls = target_calls = 0

    def drafter_forward(token_ids: list[int]) -> torch.Tensor:
        nonlocal drafter_calls
        drafter_calls += 1
        _, logits = drafter_step(
            torch.tensor([token_ids], dtype=torch.long, device=device),
            drafter_cache,
        )
        return logits[0]

    def target_forward(tokens: list[int]) -> torch.Tensor:
        """Target logits for the pending tokens, padded to the next block-size
        bucket in compiled mode exactly as in run_pacer_lite.py."""
        nonlocal target_calls
        target_calls += 1
        if use_compile:
            window = len(tokens) - 1
            bucket = -(-window // block_size) * block_size + 1
            tokens = tokens + [tokens[-1]] * (bucket - len(tokens))
        logits = target_fwd(
            input_ids=torch.tensor([tokens], dtype=torch.long, device=device),
            past_key_values=target_cache,
            use_cache=True,
        ).logits
        return logits[0]

    # Prefill leaves the last prompt token pending for both models, as in
    # run_pacer_lite.py; consuming it yields the first draft proposal.
    drafter_hidden_step(drafter)(
        torch.tensor([seq[:-1]], dtype=torch.long, device=device), drafter_cache
    )
    target(
        input_ids=torch.tensor([seq[:-1]], dtype=torch.long, device=device),
        past_key_values=target_cache,
        use_cache=True,
    )
    drafter_len = target_len = prompt_len - 1
    if on_prefill_done is not None:
        on_prefill_done()

    steps = proposed = divergences = 0
    while len(seq) - prompt_len < len(reference):
        committed_len = len(seq)
        generated = committed_len - prompt_len
        window = min(match_lengths[generated], max_window, len(reference) - generated)

        # The drafter stays in lockstep: consume the pending committed tokens,
        # then produce the drafts. The draft identities are known in advance
        # (they equal y wherever the oracle table says so), but every forward
        # and per-token argmax host sync of real decoding still runs.
        next_logits = drafter_forward(seq[drafter_len:])
        drafter_len = committed_len

        draft_tokens: list[int] = []
        while len(draft_tokens) < window:
            block_len = min(block_size, window - len(draft_tokens))
            for block_index in range(block_len):
                position = generated + len(draft_tokens)
                divergences += int(next_logits.argmax()) != reference[position]
                draft_tokens.append(reference[position])
                if block_index + 1 < block_len:
                    next_logits = drafter_forward([draft_tokens[-1]])
                    drafter_len += 1
            if len(draft_tokens) < window:
                next_logits = drafter_forward([draft_tokens[-1]])
                drafter_len += 1

        # One target forward verifies every draft plus one bonus token.
        pending = (seq + draft_tokens)[target_len:]
        logits = target_forward(pending)
        target_len += len(pending)
        target_preds = logits[: len(pending)].argmax(dim=-1).tolist()
        new_tokens = reference[generated : generated + window + 1]
        divergences += sum(
            pred != token for pred, token in zip(target_preds, new_tokens)
        )
        steps += 1
        proposed += window
        seq += new_tokens

        # Leave the last committed token pending for both models.
        drafter_len = min(drafter_len, len(seq) - 1)
        target_len = len(seq) - 1
        set_cache_length(drafter_cache, drafter_len)
        set_cache_length(target_cache, target_len)

    stats = {
        "steps": steps,
        "mean_window": proposed / max(steps, 1),
        "tokens_per_step": len(reference) / max(steps, 1),
        "divergences": divergences,
        "drafter_calls": drafter_calls,
        "target_calls": target_calls,
    }
    return seq[prompt_len:], stats


def warmup_compile(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    max_window: int,
) -> None:
    """Compile every decode shape before timed generation."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True
    )["input_ids"]
    # Phase-1 AR decode step; the second pass reaches steady CUDA-graph replay.
    for _ in range(2):
        autoregressive_generate(target, ids, -1, 8, use_compile=True)
    # A synthetic oracle table drives one generation through every drafter
    # consume shape (one and two tokens) and every bucketed target verify shape,
    # so nothing compiles inside timed generation.
    windows = sorted(
        {0, 1, 2, 2 * block_size - 1}
        | set(range(block_size, max_window + 1, block_size))
    )
    windows = [window for window in windows if window <= max_window]
    match_lengths = [0] * (sum(window + 1 for window in windows) + 1)
    position = 0
    for window in windows:
        match_lengths[position] = window
        position += window + 1
    reference = [ids[-1]] * position
    for _ in range(2):
        oracle_generate(
            drafter,
            target,
            ids,
            reference,
            match_lengths,
            max_window,
            block_size,
            use_compile=True,
        )


def generate_answer(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int,
    max_window: int,
    block_size: int,
    use_compile: bool = False,
) -> tuple[str, int, float, dict[str, float]]:
    """Chat-format the question and return (text, num_tokens, seconds, stats).
    Only the oracle decode loop is timed; the target greedy reference and the
    drafter replay that builds the oracle table are preparation."""
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True
    )["input_ids"]
    reference = autoregressive_generate(
        target,
        input_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
        use_compile=use_compile,
    )
    match_lengths = drafter_match_table(drafter, input_ids, reference, use_compile)

    start = time.perf_counter()
    output_ids, stats = oracle_generate(
        drafter,
        target,
        input_ids,
        reference,
        match_lengths,
        max_window,
        block_size,
        use_compile=use_compile,
    )
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text, len(output_ids), elapsed, stats


def run_gsm8k(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    num_prompts: int,
    max_new_tokens: int,
    max_window: int,
    block_size: int,
    use_compile: bool = False,
) -> None:
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if num_prompts > 0:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    correct = 0
    total_tokens, total_time = 0, 0.0
    total_window, total_divergences = 0.0, 0
    for i, sample in enumerate(dataset):
        answer, num_tokens, elapsed, stats = generate_answer(
            drafter,
            target,
            tokenizer,
            sample["question"],
            max_new_tokens,
            max_window,
            block_size,
            use_compile=use_compile,
        )
        gold = sample["answer"].split("####")[-1].strip().replace(",", "")
        predicted = extract_last_number(answer)
        correct += predicted == gold
        total_tokens += num_tokens
        total_time += elapsed
        total_window += stats["mean_window"]
        total_divergences += stats["divergences"]
        print(
            f"[{i + 1}/{len(dataset)}] predicted={predicted} gold={gold} "
            f"({num_tokens / elapsed:.1f} tok/s, "
            f"window {stats['mean_window']:.1f}, "
            f"tokens/step {stats['tokens_per_step']:.1f})"
        )

    print(f"\nAccuracy: {correct}/{len(dataset)} = {correct / len(dataset):.2%}")
    print(f"Throughput: {total_tokens / total_time:.1f} tok/s")
    print(f"Mean oracle window: {total_window / len(dataset):.1f}")
    print(f"Replay divergences: {total_divergences}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn = "flex_fa4" if args.compile else "sdpa"
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)  # type: ignore
    target.eval()
    drafter = AutoModelForCausalLM.from_pretrained(
        args.draft_model, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)  # type: ignore
    drafter.eval()
    assert drafter.config.vocab_size == target.config.vocab_size, (
        "Drafter and target must share the same vocabulary."
    )
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    print(
        f"Running on {device} with target {args.target_model}, "
        f"drafter {args.draft_model}, block={args.block_size}, "
        f"max_window={args.max_window}"
    )
    if args.compile:
        print("Compiling decode steps (one-time warmup, can take a few minutes)...")
        start = time.perf_counter()
        warmup_compile(
            drafter,
            target,
            tokenizer,
            args.block_size,
            args.max_window,
        )
        print(f"Compiled in {time.perf_counter() - start:.1f}s")

    if args.dataset:
        run_gsm8k(
            drafter,
            target,
            tokenizer,
            args.num_prompts,
            args.max_new_tokens,
            args.max_window,
            args.block_size,
            use_compile=args.compile,
        )
    else:
        answer, num_tokens, elapsed, stats = generate_answer(
            drafter,
            target,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            args.max_window,
            args.block_size,
            use_compile=args.compile,
        )
        print(f"User: {args.prompt}")
        print(f"Model: {answer}")
        print("\n----------------------")
        print(
            f"{num_tokens} tokens in {elapsed:.2f}s -> {num_tokens / elapsed:.1f} tok/s"
        )
        print(
            f"Mean oracle window: {stats['mean_window']:.1f} | "
            f"tokens/step: {stats['tokens_per_step']:.1f} | "
            f"divergences: {stats['divergences']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft-model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Draft model name",
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Target model name",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4,
        help="Bucket granularity for the compiled target verify shapes.",
    )
    parser.add_argument(
        "--max-window",
        type=int,
        default=32,
        help="Hard cap on drafted tokens per target verification.",
    )
    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument(
        "--prompt",
        type=str,
        default="Introduce yourself and tell me a story.",
        help="Custom input prompt.",
    )
    input_group.add_argument(
        "--dataset",
        type=str,
        choices=["gsm8k"],
        help="Dataset from which prompts are loaded.",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=20,
        help="Number of dataset prompts to run (-1 for the full dataset).",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=512, help="Maximum tokens to generate."
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the decode steps with CUDA graphs.",
    )
    args = parser.parse_args()
    main()
