import re
from collections.abc import Callable

import torch
from flash_attn.cute.interface import _flash_attn_fwd
from transformers import AttentionInterface, PreTrainedModel, PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache, StaticCache, StaticLayer

# Fixed capacity keeps cache tensor addresses and shapes stable for CUDA graphs.
STATIC_CACHE_LEN = 1024

_compiled_forwards: dict[int, Callable] = {}
_static_caches: dict[tuple[int, int], StaticCache] = {}


@torch.library.custom_op("specdec::fa4_attention_seqused", mutates_args=())
def _fa4_attention_seqused(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    seqused_k: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Run FA4 with runtime K/V lengths through a compile-compatible custom op."""
    out, _, _, _ = _flash_attn_fwd(
        query.transpose(1, 2),  # FA4 expects [batch, sequence, heads, dim].
        key.transpose(1, 2),
        value.transpose(1, 2),
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=True,
    )
    return out


@_fa4_attention_seqused.register_fake
def _fa4_attention_seqused_fake(query, key, value, seqused_k, scale):
    return query.new_empty(
        (query.shape[0], query.shape[2], query.shape[1], value.shape[-1])
    )


def flex_fa4_attention(
    module, query, key, value, attention_mask, scaling=None, **kwargs
):
    """Run FA4 over the live prefix of a fixed-capacity StaticCache."""
    cum_len = module._flex_cache.layers[module.layer_idx].cumulative_length
    seqused_k = cum_len.to(torch.int32).reshape(1)
    if query.shape[0] != 1:
        # StaticLayer tracks one shared length; FA4 requires one contiguous value
        # per batch element.
        seqused_k = seqused_k.repeat(query.shape[0])
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    return _fa4_attention_seqused(query, key, value, seqused_k, scale), None


AttentionInterface.register("flex_fa4", flex_fa4_attention)


def compiled_forward(model: PreTrainedModel) -> Callable:
    """Compile and cache one CUDA-graphed decode forward per model."""
    if id(model) not in _compiled_forwards:
        # Drafter and target forwards replay interleaved, so keep their CUDA
        # graphs independent.
        torch._inductor.config.triton.cudagraph_trees = False
        _compiled_forwards[id(model)] = torch.compile(
            model.forward, mode="reduce-overhead", fullgraph=True
        )
    return _compiled_forwards[id(model)]


def static_cache(
    model: PreTrainedModel, max_cache_len: int = STATIC_CACHE_LEN
) -> StaticCache:
    """Return the model's reusable, CUDA-graph-stable StaticCache."""
    key = (id(model), max_cache_len)
    if key not in _static_caches:
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        # Rewinding is only valid for append-only layers, not ring buffers.
        assert all(type(layer) is StaticLayer for layer in cache.layers)
        _static_caches[key] = cache
    cache = _static_caches[key]
    # Bind each attention layer to this cache's live-length metadata.
    for layer in model.model.layers:
        layer.self_attn._flex_cache = cache
    cache.reset()
    return cache


def set_cache_length(cache: StaticCache | DynamicCache, length: int) -> None:
    """Set the live length of a static or dynamic append-only cache."""
    if isinstance(cache, StaticCache):
        for layer in cache.layers:
            layer.cumulative_length.fill_(length)
    elif isinstance(cache, DynamicCache):
        cache.crop(length)


def stop_token(tokenizer: PreTrainedTokenizerBase, token: str | None) -> int:
    """Resolve the token id generation should stop at. Raw completion prompts
    such as the HumanEval stubs end with <|endoftext|>, while chat-formatted
    prompts end with the tokenizer's own eos token; stopping on the wrong one
    lets generation run to the token budget through the model's repetition
    loop. Passing an empty token falls back to the tokenizer's eos token."""
    if not token:
        return tokenizer.eos_token_id
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None:
        raise ValueError(f"{token!r} is not a token of this tokenizer")
    return token_id


def extract_last_number(text: str) -> str | None:
    """Extract the last number in a text, used to score gsm8k answers."""
    numbers = re.findall(r"-?\d+\.?\d*", text.replace(",", ""))
    return numbers[-1] if numbers else None


class StreamPrinter:
    """Prints tokens to stdout as they are committed by a generation loop,
    holding back output that ends mid-way through a multi-byte character."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.printed = 0

    def __call__(self, token_ids: int | list[int]) -> None:
        self.ids.extend([token_ids] if isinstance(token_ids, int) else token_ids)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if not text.endswith("�"):
            print(text[self.printed :], end="", flush=True)
            self.printed = len(text)
