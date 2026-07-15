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
def autoregressive_generate(
    model: PreTrainedModel,
    input_ids: list[int],
    eos_token_id: int,
    max_new_tokens: int,
    on_token: Callable[[int], None] | None = None,
    use_compile: bool = False,
    on_prefill_done: Callable[[], None] | None = None,
) -> list[int]:
    """Greedy autoregressive decoding with KV cache. Returns generated token ids."""
    device = model.device
    if use_compile:
        assert len(input_ids) + max_new_tokens <= STATIC_CACHE_LEN
        cache = static_cache(model)
        decode_forward = compiled_forward(model)
    else:
        cache = DynamicCache()
        decode_forward = model.forward

    # Prefill uses the uncompiled model because prompt lengths vary. Its
    # attention implementation and cache type still follow use_compile.
    out = model(
        input_ids=torch.tensor([input_ids], dtype=torch.long, device=device),
        past_key_values=cache,
        use_cache=True,
    )
    if on_prefill_done is not None:
        on_prefill_done()

    generated = []
    while True:
        next_token = int(out.logits[0, -1].argmax())
        generated.append(next_token)
        if on_token is not None:
            on_token(next_token)
        if next_token == eos_token_id or len(generated) >= max_new_tokens:
            break
        out = decode_forward(
            input_ids=torch.tensor([[next_token]], dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=True,
        )
    return generated


def generate_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int,
    stream: bool = False,
    use_compile: bool = False,
) -> tuple[str, int, float]:
    """Chat-format the question, generate, and return (text, num_tokens, seconds)."""
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True
    )["input_ids"]

    start = time.perf_counter()
    output_ids = autoregressive_generate(
        model,
        input_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
        on_token=StreamPrinter(tokenizer) if stream else None,
        use_compile=use_compile,
    )
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text, len(output_ids), elapsed


def run_gsm8k(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    num_prompts: int,
    max_new_tokens: int,
    use_compile: bool = False,
) -> None:
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if num_prompts > 0:
        dataset = dataset.select(range(min(num_prompts, len(dataset))))

    correct = 0
    total_tokens, total_time = 0, 0.0
    for i, sample in enumerate(dataset):
        answer, num_tokens, elapsed = generate_answer(
            model,
            tokenizer,
            sample["question"],
            max_new_tokens,
            use_compile=use_compile,
        )
        gold = sample["answer"].split("####")[-1].strip().replace(",", "")
        predicted = extract_last_number(answer)
        correct += predicted == gold
        total_tokens += num_tokens
        total_time += elapsed
        print(
            f"[{i + 1}/{len(dataset)}] predicted={predicted} gold={gold} "
            f"({num_tokens / elapsed:.1f} tok/s)"
        )

    print(f"\nAccuracy: {correct}/{len(dataset)} = {correct / len(dataset):.2%}")
    print(f"Throughput: {total_tokens / total_time:.1f} tok/s")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn = "flex_fa4" if args.compile else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"Running on {device} with model {args.model}")
    if args.compile:
        print("Compiling decode step (one-time warmup, can take a minute)...")
        start = time.perf_counter()
        warmup_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hello"}], add_generation_prompt=True
        )["input_ids"]
        # The first run records the graph; the second reaches steady replay.
        for _ in range(2):
            autoregressive_generate(model, warmup_ids, -1, 32, use_compile=True)
        print(f"Compiled in {time.perf_counter() - start:.1f}s")

    if args.dataset:
        run_gsm8k(
            model,
            tokenizer,
            args.num_prompts,
            args.max_new_tokens,
            use_compile=args.compile,
        )
    else:
        print(f"User: {args.prompt}")
        print("Model: ", end="")
        _, num_tokens, elapsed = generate_answer(
            model,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            stream=True,
            use_compile=args.compile,
        )
        print("\n\n----------------------")
        print(
            f"{num_tokens} tokens in {elapsed:.2f}s -> {num_tokens / elapsed:.1f} tok/s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Model name"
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
        help="Number of dataset prompts to run (-1 for the full dataset, which gives a proper score).",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=512, help="Maximum tokens to generate."
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the decode step with CUDA graphs.",
    )
    args = parser.parse_args()
    main()
