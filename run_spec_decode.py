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

from utils import (
    STATIC_CACHE_LEN,
    StreamPrinter,
    compiled_forward,
    extract_last_number,
    static_cache,
)


@torch.no_grad()
def speculative_generate(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    input_ids: list[int],
    eos_token_id: int,
    max_new_tokens: int,
    gamma: int,
    on_tokens: Callable[[list[int]], None] | None = None,
    use_compile: bool = False,
    on_prefill_done: Callable[[], None] | None = None,
    on_acceptance: Callable[[int], None] | None = None,
    max_steps: int | None = None,
    static_cache_len: int = STATIC_CACHE_LEN,
) -> tuple[list[int], float]:
    """Greedy speculative decoding: the drafter proposes gamma tokens, the target
    verifies them in a single forward pass. Output is identical to greedy
    autoregressive decoding with the target model.

    Returns (generated token ids, acceptance rate)."""
    device = target.device
    seq = list(input_ids)
    prompt_len = len(input_ids)
    if use_compile:
        assert prompt_len + max_new_tokens + gamma + 1 <= static_cache_len
        drafter_cache = static_cache(drafter, static_cache_len)
        target_cache = static_cache(target, static_cache_len)
        drafter_fwd, target_fwd = compiled_forward(drafter), compiled_forward(target)
    else:
        drafter_cache, target_cache = DynamicCache(), DynamicCache()
        drafter_fwd, target_fwd = drafter.forward, target.forward
    drafts_proposed, drafts_accepted = 0, 0

    def forward(fwd, cache, tokens: list[int]):
        """Append tokens to the cache and return the logits. Positions are
        derived from the cache's internal counter."""
        return fwd(
            input_ids=torch.tensor([tokens], dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=True,
        ).logits

    # Use uncompiled prefill and leave one prompt token pending so decode starts
    # with a small input for both models.
    forward(drafter.forward, drafter_cache, seq[:-1])
    forward(target.forward, target_cache, seq[:-1])
    if on_prefill_done is not None:
        on_prefill_done()
    drafter_len = target_len = prompt_len - 1
    steps = 0

    while len(seq) - prompt_len < max_new_tokens and (
        max_steps is None or steps < max_steps
    ):
        # The drafter proposes gamma tokens autoregressively.
        draft_tokens: list[int] = []
        for _ in range(gamma):
            pending = (seq + draft_tokens)[drafter_len:]
            logits = forward(drafter_fwd, drafter_cache, pending)
            drafter_len += len(pending)
            draft_tokens.append(int(logits[0, -1].argmax()))
        drafts_proposed += gamma

        # One target forward predicts every draft plus one bonus token.
        pending = (seq + draft_tokens)[target_len:]
        logits = forward(target_fwd, target_cache, pending)
        target_len += len(pending)
        target_preds = logits[0, -gamma - 1 :].argmax(dim=-1).tolist()

        # Commit the matching draft prefix and the target correction or bonus.
        n_accepted = 0
        while (
            n_accepted < gamma and draft_tokens[n_accepted] == target_preds[n_accepted]
        ):
            n_accepted += 1
        if on_acceptance is not None:
            on_acceptance(n_accepted)
        steps += 1
        drafts_accepted += n_accepted
        new_tokens = draft_tokens[:n_accepted] + [target_preds[n_accepted]]

        # Respect the output limit and stop at the first EOS.
        new_tokens = new_tokens[: max_new_tokens - (len(seq) - prompt_len)]
        if eos_token_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(eos_token_id) + 1]
        seq += new_tokens
        if on_tokens is not None:
            on_tokens(new_tokens)
        if new_tokens[-1] == eos_token_id:
            break

        # Leave the last committed token pending for the next forward.
        drafter_len = min(drafter_len, len(seq) - 1)
        target_len = min(target_len, len(seq) - 1)
        # Rewind the caches to the last committed token
        if use_compile:
            for layer in drafter_cache.layers:
                layer.cumulative_length.fill_(drafter_len)
            for layer in target_cache.layers:
                layer.cumulative_length.fill_(target_len)
        else:
            drafter_cache.crop(drafter_len)
            target_cache.crop(target_len)

    return seq[prompt_len:], drafts_accepted / drafts_proposed


def warmup_compile(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    gamma: int,
    max_new_tokens: int,
) -> None:
    """Compile and record the decode graphs before timed generation."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True
    )["input_ids"]
    # A non-matching EOS runs the full warmup length. The second pass reaches
    # steady CUDA-graph replay.
    for _ in range(2):
        speculative_generate(
            drafter, target, ids, -1, max_new_tokens, gamma, use_compile=True
        )


def generate_answer(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int,
    gamma: int,
    stream: bool = False,
    use_compile: bool = False,
) -> tuple[str, int, float, float]:
    """Chat-format the question, generate, and return
    (text, num_tokens, seconds, acceptance_rate)."""
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True
    )["input_ids"]

    start = time.perf_counter()
    output_ids, acceptance_rate = speculative_generate(
        drafter,
        target,
        input_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
        gamma,
        on_tokens=StreamPrinter(tokenizer) if stream else None,
        use_compile=use_compile,
    )
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text, len(output_ids), elapsed, acceptance_rate


def run_gsm8k(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    num_prompts: int,
    max_new_tokens: int,
    gamma: int,
    use_compile: bool = False,
) -> None:
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if num_prompts > 0:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    correct = 0
    total_tokens, total_time, total_acceptance = 0, 0.0, 0.0
    for i, sample in enumerate(dataset):
        answer, num_tokens, elapsed, acceptance_rate = generate_answer(
            drafter,
            target,
            tokenizer,
            sample["question"],
            max_new_tokens,
            gamma,
            use_compile=use_compile,
        )
        gold = sample["answer"].split("####")[-1].strip().replace(",", "")
        predicted = extract_last_number(answer)
        correct += predicted == gold
        total_tokens += num_tokens
        total_time += elapsed
        total_acceptance += acceptance_rate
        print(
            f"[{i + 1}/{len(dataset)}] predicted={predicted} gold={gold} "
            f"({num_tokens / elapsed:.1f} tok/s, acceptance {acceptance_rate:.2f})"
        )

    print(f"\nAccuracy: {correct}/{len(dataset)} = {correct / len(dataset):.2%}")
    print(f"Throughput: {total_tokens / total_time:.1f} tok/s")
    print(f"Acceptance rate: {total_acceptance / len(dataset):.2f}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Compiled decoding uses FA4 with StaticCache; eager decoding uses SDPA with
    # DynamicCache.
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
        f"drafter {args.draft_model}, gamma={args.gamma}"
    )
    if args.compile:
        print("Compiling decode steps (one-time warmup, can take a few minutes)...")
        start = time.perf_counter()
        warmup_compile(drafter, target, tokenizer, args.gamma, args.max_new_tokens)
        print(f"Compiled in {time.perf_counter() - start:.1f}s")

    if args.dataset:
        run_gsm8k(
            drafter,
            target,
            tokenizer,
            args.num_prompts,
            args.max_new_tokens,
            args.gamma,
            use_compile=args.compile,
        )
    else:
        print(f"User: {args.prompt}")
        print("Model: ", end="")
        _, num_tokens, elapsed, acceptance_rate = generate_answer(
            drafter,
            target,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            args.gamma,
            stream=True,
            use_compile=args.compile,
        )
        print("\n\n----------------------")
        print(
            f"{num_tokens} tokens in {elapsed:.2f}s -> {num_tokens / elapsed:.1f} tok/s"
        )
        print(f"Acceptance rate: {acceptance_rate:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--gamma", type=int, default=4, help="Draft length")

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
        help="Number of dataset prompts to run (-1 for the full dataset, which gives a proper score).",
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
