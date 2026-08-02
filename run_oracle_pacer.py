"""Measure PACER with perfect block-selection decisions."""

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
    compiled_drafter_step,
    drafter_hidden_step,
    load_verifier,
    pack_verifier_input,
    run_verifier,
    verifier_input_buckets,
    verifier_static_cache,
)
from run_baseline_ar import autoregressive_generate
from utils import STATIC_CACHE_LEN, compiled_forward, set_cache_length, static_cache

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


def oracle_block_window(
    matching_prefix: int,
    block_size: int,
    max_window: int,
) -> int:
    """Return the proposal length selected by a perfect block policy.

    The policy continues after every fully accepted block and stops after the
    first block containing a rejection.
    """
    if matching_prefix >= max_window:
        return max_window
    return min((matching_prefix // block_size + 1) * block_size, max_window)


@torch.no_grad()
def oracle_pacer_generate(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    input_ids: list[int],
    reference: list[int],
    match_lengths: list[int],
    max_window: int,
    block_size: int,
    eos_token_id: int,
    verifier: DraftBlockAcceptanceModel | None = None,
    use_compile: bool = False,
    on_prefill_done: Callable[[], None] | None = None,
    static_cache_len: int = STATIC_CACHE_LEN,
) -> tuple[list[int], dict[str, float]]:
    """Run speculative decoding with perfect PACER block decisions.

    Draft tokens are generated normally. The oracle uses the future matching
    prefix only to decide which block is the first one containing a rejection.
    The whole terminating block is drafted and target-verified, so proposals
    after its first mismatch are computed and discarded as in normal PACER.

    When ``verifier`` is provided, its prompt prefill, history reinsertion,
    block scoring, host synchronization, and cache rewinds still execute. Its
    scores do not control the oracle decisions. Omitting it uses the identical
    oracle windows without pre-verifier overhead.
    """
    device = target.device
    seq = list(input_ids)
    prompt_len = len(seq)
    if use_compile:
        assert prompt_len + len(reference) + max_window + 1 <= static_cache_len
        drafter_cache = static_cache(drafter, static_cache_len)
        target_cache = static_cache(target, static_cache_len)
        drafter_step = compiled_drafter_step(drafter)
        target_fwd = compiled_forward(target)
        if verifier is not None:
            verifier_cache = verifier_static_cache(verifier, static_cache_len)
    else:
        drafter_cache, target_cache = DynamicCache(), DynamicCache()
        drafter_step = drafter_hidden_step(drafter)
        target_fwd = target.forward
        if verifier is not None:
            verifier_cache = DynamicCache(config=verifier.config)

    verifier_buckets = (
        verifier_input_buckets(max_window, block_size)
        if use_compile and verifier is not None
        else ()
    )

    drafter_calls = target_calls = verifier_calls = 0

    def drafter_forward(
        token_ids: list[int],
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        nonlocal drafter_calls
        drafter_calls += 1
        hidden, logits = drafter_step(
            torch.tensor([token_ids], dtype=torch.long, device=device),
            drafter_cache,
        )
        if verifier is None:
            return None, logits[0]
        return hidden[0].clone(), logits[0]

    def target_forward(tokens: list[int]) -> torch.Tensor:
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

    prompt_hidden, _ = drafter_hidden_step(drafter)(
        torch.tensor([seq[:-1]], dtype=torch.long, device=device), drafter_cache
    )
    if verifier is not None:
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

    steps = proposed = accepted_total = 0
    while len(seq) - prompt_len < len(reference):
        committed_len = len(seq)
        generated = committed_len - prompt_len
        window = oracle_block_window(match_lengths[generated], block_size, max_window)

        pending = seq[drafter_len:]
        pending_hidden, next_logits = drafter_forward(pending)
        drafter_len += len(pending)
        predicting_hidden = pending_hidden[-1] if verifier is not None else None

        if verifier is not None:
            uncached_states = torch.stack(
                pending_verifier_states + list(pending_hidden)
            ).unsqueeze(0)
            if verifier_len + uncached_states.shape[1] != committed_len:
                raise RuntimeError("Verifier history and committed prefix diverged")
        else:
            uncached_states = None

        draft_tokens: list[int] = []
        draft_features: list[torch.Tensor] = []
        draft_token_hidden: list[torch.Tensor] = []
        drafted_eos = False
        while len(draft_tokens) < window:
            draft_offset = len(draft_tokens)
            block_len = min(block_size, window - len(draft_tokens))
            for block_index in range(block_len):
                draft_id = int(next_logits.argmax())
                draft_tokens.append(draft_id)
                if verifier is not None:
                    draft_features.append(predicting_hidden)
                if draft_id == eos_token_id:
                    drafted_eos = True
                    break
                if block_index + 1 < block_len:
                    hidden, next_logits = drafter_forward([draft_id])
                    drafter_len += 1
                    if verifier is not None:
                        predicting_hidden = hidden[0]
                        draft_token_hidden.append(predicting_hidden)

            if verifier is not None:
                drafted_block_len = len(draft_tokens) - draft_offset
                block_states = torch.stack(
                    draft_features[-drafted_block_len:]
                ).unsqueeze(0)
                if uncached_states is not None:
                    input_length = uncached_states.shape[1] + block_states.shape[1]
                    padded_length = (
                        next(
                            bucket
                            for bucket in verifier_buckets
                            if input_length <= bucket
                        )
                        if use_compile
                        else None
                    )
                    verifier_input, draft_positions, draft_slice = pack_verifier_input(
                        uncached_states,
                        block_states,
                        padded_length,
                    )
                    block_logits = run_verifier(
                        verifier,
                        verifier_cache,
                        verifier_input,
                        verifier_len,
                        draft_positions,
                        use_compile,
                    )[:, draft_slice]
                    set_cache_length(
                        verifier_cache,
                        committed_len + (0 if drafted_eos else drafted_block_len),
                    )
                    uncached_states = None
                else:
                    if drafted_eos:
                        break
                    block_logits = run_verifier(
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
            if verifier is not None:
                float(block_logits.sigmoid().mean())

            if len(draft_tokens) < window:
                hidden, next_logits = drafter_forward([draft_tokens[-1]])
                drafter_len += 1
                if verifier is not None:
                    predicting_hidden = hidden[0]
                    draft_token_hidden.append(predicting_hidden)

        pending = (seq + draft_tokens)[target_len:]
        logits = target_forward(pending)
        target_len += len(pending)
        # Retain the normal verification argmax and host synchronization even
        # though the oracle already knows the accepted prefix.
        logits[: len(pending)].argmax(dim=-1).tolist()

        # The oracle table is defined against the target's separately generated
        # single-token greedy reference. Commit that reference path so BF16
        # argmax ties between batched verification and single-token decoding do
        # not change the benchmark output. The real draft and target forwards,
        # including the rejected suffix of the terminating block, still run.
        n_accepted = min(match_lengths[generated], len(draft_tokens))
        new_tokens = reference[generated : generated + n_accepted + 1]
        steps += 1
        proposed += len(draft_tokens)
        accepted_total += n_accepted
        seq += new_tokens

        drafter_len = min(drafter_len, len(seq) - 1)
        target_len = len(seq) - 1
        set_cache_length(drafter_cache, drafter_len)
        set_cache_length(target_cache, target_len)

        if verifier is not None:
            pending_verifier_states = draft_token_hidden[:n_accepted]
            set_cache_length(verifier_cache, committed_len)
            verifier_len = committed_len

    stats = {
        "steps": steps,
        "accepted": accepted_total,
        "acceptance_rate": accepted_total / max(proposed, 1),
        "mean_window": proposed / max(steps, 1),
        "mean_accepted": accepted_total / max(steps, 1),
        "tokens_per_step": len(reference) / max(steps, 1),
        "verifier_calls": verifier_calls,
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
    verifier: DraftBlockAcceptanceModel | None = None,
) -> None:
    """Compile every block-granular decode shape before timing."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello"}], add_generation_prompt=True
    )["input_ids"]
    for _ in range(2):
        autoregressive_generate(target, ids, -1, 8, use_compile=True)

    windows = list(range(block_size, max_window + 1, block_size))
    if not windows or windows[-1] != max_window:
        windows.append(max_window)
    reference = [ids[-1]] * (max_window + 1)
    for window in windows:
        match_lengths = [window - 1] * (len(reference) + 1)
        for _ in range(2):
            oracle_pacer_generate(
                drafter,
                target,
                ids,
                reference,
                match_lengths,
                max_window,
                block_size,
                -1,
                verifier=verifier,
                use_compile=True,
            )

    # A fully accepted window leaves its final draft and bonus token pending
    # together. Capture that two-token drafter shape even if the synthetic
    # oracle passes did not reach an all-accepted cycle.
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

    if verifier is not None:
        # Explicitly capture every fused-input bucket and the smaller
        # subsequent-block shape. The first verifier call must follow a real
        # prefill so the compiled cache has the same live-length contract as
        # timed generation.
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

    # Compile target verification buckets after a real prefill, resetting the
    # live cache length before each replay.
    target_fwd = compiled_forward(target)
    target_cache = static_cache(target, STATIC_CACHE_LEN)
    with torch.no_grad():
        target(
            input_ids=torch.tensor([ids], dtype=torch.long, device=target.device),
            past_key_values=target_cache,
            use_cache=True,
        )
        for window in windows:
            tokens = torch.tensor([list(range(window + 1))], device=target.device)
            for _ in range(2):
                set_cache_length(target_cache, len(ids))
                target_fwd(
                    input_ids=tokens,
                    past_key_values=target_cache,
                    use_cache=True,
                )


def generate_answer(
    drafter: PreTrainedModel,
    target: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int,
    max_window: int,
    block_size: int,
    verifier: DraftBlockAcceptanceModel | None = None,
    use_compile: bool = False,
) -> tuple[str, int, float, dict[str, float]]:
    """Generate one answer and return text, token count, time, and statistics."""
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
    output_ids, stats = oracle_pacer_generate(
        drafter,
        target,
        input_ids,
        reference,
        match_lengths,
        max_window,
        block_size,
        tokenizer.eos_token_id,
        verifier=verifier,
        use_compile=use_compile,
    )
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text, len(output_ids), elapsed, stats


def main(args: argparse.Namespace) -> None:
    """Load the model pair and run one perfect-block PACER example."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn = "flex_fa4" if args.compile else "sdpa"
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)
    target.eval()
    drafter = AutoModelForCausalLM.from_pretrained(
        args.draft_model, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)
    drafter.eval()
    if drafter.config.vocab_size != target.config.vocab_size:
        raise ValueError("Drafter and target must share the same vocabulary")
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    verifier = None
    if args.verifier:
        verifier, checkpoint = load_verifier(args.verifier, drafter, attn)
        if not 0 < args.max_window <= checkpoint["max_gamma"]:
            raise ValueError(f"--max-window must be in [1, {checkpoint['max_gamma']}]")

    overhead = "with" if verifier is not None else "without"
    print(
        f"Running perfect PACER block selection {overhead} pre-verifier "
        f"overhead, block={args.block_size}, max_window={args.max_window}"
    )
    if args.compile:
        print("Compiling decode shapes...")
        warmup_compile(
            drafter,
            target,
            tokenizer,
            args.block_size,
            args.max_window,
            verifier=verifier,
        )

    answer, num_tokens, elapsed, stats = generate_answer(
        drafter,
        target,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        args.max_window,
        args.block_size,
        verifier=verifier,
        use_compile=args.compile,
    )
    print(f"User: {args.prompt}")
    print(f"Model: {answer}")
    print(f"{num_tokens} tokens in {elapsed:.2f}s ({num_tokens / elapsed:.1f} tok/s)")
    print(
        f"Mean proposed: {stats['mean_window']:.1f} | "
        f"mean accepted: {stats['mean_accepted']:.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft-model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--target-model",
        default="Qwen/Qwen2.5-3B-Instruct",
    )
    parser.add_argument(
        "--verifier",
        help="Checkpoint used only to retain the pre-verifier overhead.",
    )
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--max-window", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt",
        default="Introduce yourself and tell me a short story.",
    )
    parser.add_argument("--compile", action="store_true")
    main(parser.parse_args())
