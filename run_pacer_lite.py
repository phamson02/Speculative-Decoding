"""Greedy speculative decoding with Pacer blockwise pre-verification."""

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

from pacer.acceptance_model import DraftBlockAcceptanceModel
from pacer.runtime import (
    block_aligned_horizon,
    compiled_drafter_step,
    drafter_hidden_step,
    load_verifier,
    pack_verifier_input,
    run_verifier,
    verifier_input_buckets,
    verifier_static_cache,
)
from utils import (
    STATIC_CACHE_LEN,
    StreamPrinter,
    compiled_forward,
    extract_last_number,
    set_cache_length,
    static_cache,
)

# Block and bucket sweeps intentionally specialize a finite set of static shapes.
torch._dynamo.config.recompile_limit = 64


@torch.no_grad()
def pacer_generate(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    verifier: DraftBlockAcceptanceModel,
    input_ids: list[int],
    eos_token_id: int,
    max_new_tokens: int,
    block_size: int,
    threshold: float,
    rho: float,
    max_window: int,
    on_tokens: Callable[[list[int]], None] | None = None,
    use_compile: bool = False,
    on_prefill_done: Callable[[], None] | None = None,
    static_cache_len: int = STATIC_CACHE_LEN,
) -> tuple[list[int], dict[str, float]]:
    """Blockwise pre-verified greedy speculative decoding.

    Returns (generated token ids, stats)."""
    device = target.device
    seq = list(input_ids)
    prompt_len = len(seq)
    if use_compile:
        assert prompt_len + max_new_tokens + max_window + 1 <= static_cache_len
        drafter_cache = static_cache(drafter, static_cache_len)
        target_cache = static_cache(target, static_cache_len)
        verifier_cache = verifier_static_cache(verifier, static_cache_len)
        drafter_step = compiled_drafter_step(drafter)
        target_fwd = compiled_forward(target)
    else:
        drafter_cache, target_cache = DynamicCache(), DynamicCache()
        verifier_cache = DynamicCache(config=verifier.config)
        drafter_step = drafter_hidden_step(drafter)
        target_fwd = target.forward

    verifier_buckets = (
        verifier_input_buckets(max_window, block_size) if use_compile else ()
    )

    # Decode-loop forward counts, excluding the prefills below.
    drafter_calls = target_calls = verifier_calls = 0

    def drafter_forward(token_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal drafter_calls
        drafter_calls += 1
        hidden, logits = drafter_step(
            torch.tensor([token_ids], dtype=torch.long, device=device),
            drafter_cache,
        )
        # Clone hidden states out of the CUDA-graph output buffer before the
        # next replay overwrites it. Only the last position predicts a new token.
        return hidden[0].clone(), logits[0]

    def target_forward(tokens: list[int]) -> torch.Tensor:
        """Return the target logits for the pending tokens. In compiled mode
        the input is padded up to the next block-size bucket so a handful of
        CUDA graphs serve every window size; padded entries are dropped by
        the cache rewind."""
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

    # Prefill leaves the last prompt token pending for both language models.
    # Consuming that token at the start of the first cycle produces both the
    # first draft logits and its predicting-state verifier feature.
    prompt_hidden, _ = drafter_hidden_step(drafter)(
        torch.tensor([seq[:-1]], dtype=torch.long, device=device), drafter_cache
    )
    run_verifier(
        verifier,
        verifier_cache,
        prompt_hidden,
        0,
        -1,
        use_compile,
        compile_step=False,
    )
    target(
        input_ids=torch.tensor([seq[:-1]], dtype=torch.long, device=device),
        past_key_values=target_cache,
        use_cache=True,
    )
    drafter_len = verifier_len = target_len = prompt_len - 1
    pending_verifier_states: list[torch.Tensor] = []
    if on_prefill_done is not None:
        on_prefill_done()

    steps, proposed, accepted_total = 0, 0, 0
    while len(seq) - prompt_len < max_new_tokens:
        committed_len = len(seq)

        # Bring the drafter through the committed prefix. The final returned
        # hidden state produced the first draft token's logits, so it is also
        # that token's verifier feature.
        pending = seq[drafter_len:]
        pending_hidden, next_logits = drafter_forward(pending)
        drafter_len += len(pending)
        predicting_hidden = pending_hidden[-1]

        # Reinsert accepted draft states without draft-position embeddings,
        # together with the newly consumed correction or bonus token.
        uncached_states = torch.stack(
            pending_verifier_states + list(pending_hidden)
        ).unsqueeze(0)
        if verifier_len + uncached_states.shape[1] != committed_len:
            raise RuntimeError("Verifier cache and committed prefix diverged")

        # Draft block by block until the verifier predicts rejection. A draft
        # token is fed back only when another proposal is needed; the final
        # proposal remains pending, exactly as in fixed-gamma decoding.
        draft_tokens: list[int] = []
        draft_features: list[torch.Tensor] = []
        draft_token_hidden: list[torch.Tensor] = []
        t = threshold
        drafted_eos = False
        while len(draft_tokens) < max_window:
            draft_offset = len(draft_tokens)
            block_len = min(block_size, max_window - len(draft_tokens))
            for block_index in range(block_len):
                draft_id = int(next_logits.argmax())
                draft_tokens.append(draft_id)
                draft_features.append(predicting_hidden)
                if draft_id == eos_token_id:
                    drafted_eos = True
                    break
                if block_index + 1 < block_len:
                    hidden, next_logits = drafter_forward([draft_id])
                    drafter_len += 1
                    predicting_hidden = hidden[0]
                    draft_token_hidden.append(predicting_hidden)
            drafted_block_len = len(draft_tokens) - draft_offset
            block_states = torch.stack(draft_features[-drafted_block_len:]).unsqueeze(0)
            if uncached_states is not None:
                input_length = uncached_states.shape[1] + block_states.shape[1]
                padded_length = (
                    next(
                        bucket for bucket in verifier_buckets if input_length <= bucket
                    )
                    if use_compile
                    else None
                )
                verifier_input, draft_positions, draft_slice = pack_verifier_input(
                    uncached_states,
                    block_states,
                    padded_length,
                )
                logits = run_verifier(
                    verifier,
                    verifier_cache,
                    verifier_input,
                    verifier_len,
                    draft_positions,
                    use_compile,
                )[:, draft_slice]
                verifier_calls += 1
                set_cache_length(
                    verifier_cache,
                    committed_len + (0 if drafted_eos else drafted_block_len),
                )
                uncached_states = None
            else:
                if drafted_eos:
                    break
                logits = run_verifier(
                    verifier,
                    verifier_cache,
                    block_states,
                    committed_len + draft_offset,
                    draft_offset,
                    use_compile,
                )
                verifier_calls += 1
            if drafted_eos:
                break
            block_score = float(logits.sigmoid().mean())
            if block_score <= t:
                break
            t *= rho
            if len(draft_tokens) < max_window:
                hidden, next_logits = drafter_forward([draft_tokens[-1]])
                drafter_len += 1
                predicting_hidden = hidden[0]
                draft_token_hidden.append(predicting_hidden)

        # One target forward verifies every draft plus one bonus token.
        pending = (seq + draft_tokens)[target_len:]
        logits = target_forward(pending)
        target_len += len(pending)
        target_preds = logits[: len(pending)].argmax(dim=-1).tolist()

        # Commit the matching draft prefix and the target correction or bonus.
        n_accepted = 0
        while (
            n_accepted < len(draft_tokens)
            and draft_tokens[n_accepted] == target_preds[n_accepted]
        ):
            n_accepted += 1
        steps += 1
        proposed += len(draft_tokens)
        accepted_total += n_accepted
        new_tokens = draft_tokens[:n_accepted] + [target_preds[n_accepted]]

        # Respect the output limit and stop at the first EOS.
        new_tokens = new_tokens[: max_new_tokens - (len(seq) - prompt_len)]
        if eos_token_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(eos_token_id) + 1]
        seq += new_tokens
        if on_tokens is not None:
            on_tokens(new_tokens)
        if new_tokens[-1] == eos_token_id or len(seq) - prompt_len >= max_new_tokens:
            break

        # Keep the drafter and verifier only through states already computed for
        # committed tokens. The unprocessed correction/bonus (and, after a fully
        # accepted window, its final draft) stays pending for the next cycle.
        drafter_len = min(drafter_len, len(seq) - 1)
        set_cache_length(drafter_cache, drafter_len)

        pending_verifier_states = draft_token_hidden[:n_accepted]
        set_cache_length(verifier_cache, committed_len)
        verifier_len = committed_len

        # Leave the last committed token pending for the next target forward.
        target_len = len(seq) - 1
        set_cache_length(target_cache, target_len)

    stats = {
        "steps": steps,
        "acceptance_rate": accepted_total / max(proposed, 1),
        "mean_window": proposed / max(steps, 1),
        "mean_accepted": accepted_total / max(steps, 1),
        "drafter_calls": drafter_calls,
        "target_calls": target_calls,
        "verifier_calls": verifier_calls,
    }
    return seq[prompt_len:], stats


def warmup_compile(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    verifier: DraftBlockAcceptanceModel,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int,
    block_size: int,
    threshold: float,
    rho: float,
    max_window: int,
) -> None:
    """Compile and record the decode graphs before timed generation."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True
    )["input_ids"]
    # A non-matching EOS runs the full warmup length. The second pass reaches
    # steady CUDA-graph replay.
    for _ in range(2):
        pacer_generate(
            drafter,
            target,
            verifier,
            ids,
            -1,
            max_new_tokens,
            block_size,
            threshold,
            rho,
            max_window,
            use_compile=True,
        )
    # A fully accepted window leaves its final draft and bonus token pending
    # together. Capture that two-token drafter shape even if warmup did not hit
    # an all-accepted cycle, so it cannot compile inside timed generation.
    # Each shape's first CUDA-graph capture must happen at a realistic cache
    # state: capturing on a freshly reset cache bakes empty-cache state into
    # the graph and silently corrupts every later replay, so prefill first.
    drafter_fwd = compiled_drafter_step(drafter)
    drafter_cache = static_cache(drafter, STATIC_CACHE_LEN)
    two_tokens = torch.tensor([[0, 1]], device=drafter.device)
    with torch.no_grad():
        drafter_hidden_step(drafter)(
            torch.tensor([ids], dtype=torch.long, device=drafter.device),
            drafter_cache,
        )
        for _ in range(2):
            drafter_fwd(two_tokens, drafter_cache)
    # Explicitly capture every fused-input bucket and the smaller subsequent-
    # block shape, regardless of which windows the generation warmup reached.
    verifier_cache = verifier_static_cache(verifier, STATIC_CACHE_LEN)
    verifier_parameter = next(verifier.parameters())
    prefill_states = torch.zeros(
        1,
        len(ids),
        verifier.config.hidden_size,
        dtype=verifier_parameter.dtype,
        device=verifier_parameter.device,
    )
    block_states = torch.zeros(
        1,
        block_size,
        verifier.config.hidden_size,
        dtype=verifier_parameter.dtype,
        device=verifier_parameter.device,
    )
    with torch.no_grad():
        run_verifier(
            verifier,
            verifier_cache,
            prefill_states,
            0,
            -1,
            True,
            compile_step=False,
        )
        for bucket in verifier_input_buckets(max_window, block_size):
            committed_states = torch.zeros(
                1,
                bucket - block_size,
                verifier.config.hidden_size,
                dtype=verifier_parameter.dtype,
                device=verifier_parameter.device,
            )
            verifier_input, draft_positions, _ = pack_verifier_input(
                committed_states,
                block_states,
            )
            for _ in range(2):
                set_cache_length(verifier_cache, len(ids))
                run_verifier(
                    verifier,
                    verifier_cache,
                    verifier_input,
                    len(ids),
                    draft_positions,
                    True,
                )
        for _ in range(2):
            set_cache_length(verifier_cache, len(ids))
            run_verifier(
                verifier,
                verifier_cache,
                block_states,
                len(ids),
                0,
                True,
            )
    # A generation only exercises the window buckets its verifier scores
    # happen to produce; compile the remaining target verify shapes directly,
    # again only after a real prefill.
    target_fwd = compiled_forward(target)
    cache = static_cache(target, STATIC_CACHE_LEN)
    with torch.no_grad():
        target(
            input_ids=torch.tensor([ids], dtype=torch.long, device=target.device),
            past_key_values=cache,
            use_cache=True,
        )
        for window in range(block_size, max_window + 1, block_size):
            tokens = torch.tensor([list(range(window + 1))], device=target.device)
            for _ in range(2):
                set_cache_length(cache, len(ids))
                target_fwd(input_ids=tokens, past_key_values=cache, use_cache=True)


def generate_answer(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    verifier: DraftBlockAcceptanceModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int,
    block_size: int,
    threshold: float,
    rho: float,
    max_window: int,
    stream: bool = False,
    use_compile: bool = False,
) -> tuple[str, int, float, dict[str, float]]:
    """Chat-format the question, generate, and return
    (text, num_tokens, seconds, stats)."""
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True
    )["input_ids"]

    start = time.perf_counter()
    output_ids, stats = pacer_generate(
        drafter,
        target,
        verifier,
        input_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
        block_size,
        threshold,
        rho,
        max_window,
        on_tokens=StreamPrinter(tokenizer) if stream else None,
        use_compile=use_compile,
    )
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text, len(output_ids), elapsed, stats


def run_gsm8k(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    verifier: DraftBlockAcceptanceModel,
    tokenizer: PreTrainedTokenizerBase,
    num_prompts: int,
    max_new_tokens: int,
    block_size: int,
    threshold: float,
    rho: float,
    max_window: int,
    use_compile: bool = False,
) -> None:
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if num_prompts > 0:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    correct = 0
    total_tokens, total_time = 0, 0.0
    total_acceptance, total_window = 0.0, 0.0
    for i, sample in enumerate(dataset):
        answer, num_tokens, elapsed, stats = generate_answer(
            drafter,
            target,
            verifier,
            tokenizer,
            sample["question"],
            max_new_tokens,
            block_size,
            threshold,
            rho,
            max_window,
            use_compile=use_compile,
        )
        gold = sample["answer"].split("####")[-1].strip().replace(",", "")
        predicted = extract_last_number(answer)
        correct += predicted == gold
        total_tokens += num_tokens
        total_time += elapsed
        total_acceptance += stats["acceptance_rate"]
        total_window += stats["mean_window"]
        print(
            f"[{i + 1}/{len(dataset)}] predicted={predicted} gold={gold} "
            f"({num_tokens / elapsed:.1f} tok/s, "
            f"acceptance {stats['acceptance_rate']:.2f}, "
            f"window {stats['mean_window']:.1f})"
        )

    print(f"\nAccuracy: {correct}/{len(dataset)} = {correct / len(dataset):.2%}")
    print(f"Throughput: {total_tokens / total_time:.1f} tok/s")
    print(f"Acceptance rate: {total_acceptance / len(dataset):.2f}")
    print(f"Mean window size: {total_window / len(dataset):.1f}")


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

    verifier, checkpoint = load_verifier(args.verifier, drafter, attn)
    draft_horizon = block_aligned_horizon(checkpoint["max_gamma"], args.block_size)

    print(
        f"Running on {device} with target {args.target_model}, "
        f"drafter {args.draft_model}, block={args.block_size}, "
        f"t0={args.threshold}, rho={args.rho}, "
        f"max_gamma={checkpoint['max_gamma']}"
    )
    if args.compile:
        print("Compiling decode steps (one-time warmup, can take a few minutes)...")
        start = time.perf_counter()
        warmup_compile(
            drafter,
            target,
            verifier,
            tokenizer,
            args.max_new_tokens,
            args.block_size,
            args.threshold,
            args.rho,
            draft_horizon,
        )
        print(f"Compiled in {time.perf_counter() - start:.1f}s")

    if args.dataset:
        run_gsm8k(
            drafter,
            target,
            verifier,
            tokenizer,
            args.num_prompts,
            args.max_new_tokens,
            args.block_size,
            args.threshold,
            args.rho,
            draft_horizon,
            use_compile=args.compile,
        )
    else:
        print(f"User: {args.prompt}")
        print("Model: ", end="")
        _, num_tokens, elapsed, stats = generate_answer(
            drafter,
            target,
            verifier,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            args.block_size,
            args.threshold,
            args.rho,
            draft_horizon,
            stream=True,
            use_compile=args.compile,
        )
        print("\n\n----------------------")
        print(
            f"{num_tokens} tokens in {elapsed:.2f}s -> {num_tokens / elapsed:.1f} tok/s"
        )
        print(
            f"Acceptance rate: {stats['acceptance_rate']:.2f} | "
            f"mean window: {stats['mean_window']:.1f} | "
            f"mean accepted/step: {stats['mean_accepted']:.1f}"
        )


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
    parser.add_argument(
        "--verifier",
        type=str,
        default="pacer/experiments/verifiers/layer1/best.pt",
        help="Path to the trained acceptance verifier checkpoint.",
    )
    parser.add_argument(
        "--block-size", type=int, default=4, help="Draft tokens per pre-verified block"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Initial block acceptance threshold t0.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=1.01,
        help="Threshold growth factor applied after each accepted block; "
        "larger values constrain long windows.",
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
