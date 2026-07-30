"""Runtime helpers shared by the Pacer decoding scripts."""

from collections.abc import Callable
from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, StaticCache

from pacer.acceptance_model import DraftBlockAcceptanceModel

_compiled_drafter_steps: dict[int, Callable] = {}
_compiled_verifier_steps: dict[int, Callable] = {}
_verifier_caches: dict[tuple[int, int], StaticCache] = {}


def block_aligned_horizon(max_gamma: int, block_size: int) -> int:
    """Largest whole-block draft horizon supported by a verifier checkpoint."""
    if max_gamma < 1 or block_size < 1:
        raise ValueError("max_gamma and block_size must be positive")
    horizon = max_gamma // block_size * block_size
    if horizon == 0:
        raise ValueError(
            f"block size {block_size} exceeds checkpoint max_gamma {max_gamma}"
        )
    return horizon


def drafter_hidden_step(drafter: PreTrainedModel) -> Callable:
    """Return a drafter forward that exposes hidden states and token logits."""

    def step(
        input_ids: torch.Tensor, cache: Cache
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = drafter.model(
            input_ids=input_ids, past_key_values=cache, use_cache=True
        )
        hidden = output.last_hidden_state
        return hidden, drafter.lm_head(hidden[:, -1])

    return step


def compiled_drafter_step(drafter: PreTrainedModel) -> Callable:
    """Compile and cache one CUDA-graphed drafter step per model."""
    if id(drafter) not in _compiled_drafter_steps:
        torch._inductor.config.triton.cudagraph_trees = False
        _compiled_drafter_steps[id(drafter)] = torch.compile(
            drafter_hidden_step(drafter), mode="reduce-overhead", fullgraph=True
        )
    return _compiled_drafter_steps[id(drafter)]


def verifier_step(verifier: DraftBlockAcceptanceModel) -> Callable:
    """Return the fixed-position verifier forward used with StaticCache."""

    def step(
        hidden: torch.Tensor,
        draft_positions: torch.Tensor,
        position_ids: torch.Tensor,
        cache: StaticCache,
    ) -> torch.Tensor:
        is_draft = (draft_positions >= 0).unsqueeze(-1)
        block_input = (
            hidden
            + verifier.draft_position_embeddings(draft_positions.clamp_min(0))
            * is_draft
        )
        # FA4 applies causal masking internally. The empty tensor prevents the
        # generic verifier forward from constructing a dense StaticCache mask.
        attention_mask = (
            hidden.new_empty(0)
            if verifier.config._attn_implementation == "flex_fa4"
            else None
        )
        logits, _ = verifier(
            block_input,
            past_key_values=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return logits

    return step


def compiled_verifier_step(verifier: DraftBlockAcceptanceModel) -> Callable:
    """Compile and cache one CUDA-graphed verifier step per model."""
    if id(verifier) not in _compiled_verifier_steps:
        torch._inductor.config.triton.cudagraph_trees = False
        _compiled_verifier_steps[id(verifier)] = torch.compile(
            verifier_step(verifier), mode="reduce-overhead", fullgraph=True
        )
    return _compiled_verifier_steps[id(verifier)]


def verifier_static_cache(
    verifier: DraftBlockAcceptanceModel, max_cache_len: int
) -> StaticCache:
    """Return the verifier's reusable CUDA-graph-stable cache."""
    key = (id(verifier), max_cache_len)
    if key not in _verifier_caches:
        _verifier_caches[key] = StaticCache(
            config=verifier.config, max_cache_len=max_cache_len
        )
    cache = _verifier_caches[key]
    for decoder_layer in verifier.decoder_layers:
        decoder_layer.self_attn._flex_cache = cache
    cache.reset()
    return cache


def run_verifier(
    verifier: DraftBlockAcceptanceModel,
    cache: Cache,
    states: torch.Tensor,
    live_length: int,
    draft_offset: int,
    use_compile: bool,
    compile_step: bool = True,
) -> torch.Tensor:
    """Append states to the verifier cache and return acceptance logits."""
    if not use_compile:
        if draft_offset >= 0:
            logits, _ = verifier.forward_block(
                states,
                past_key_values=cache,
                draft_position_offset=draft_offset,
            )
        else:
            logits, _ = verifier(states, past_key_values=cache)
        return logits

    length = states.shape[1]
    if draft_offset >= 0:
        draft_positions = torch.arange(
            draft_offset, draft_offset + length, device=states.device
        )
    else:
        draft_positions = torch.full(
            (length,), -1, dtype=torch.long, device=states.device
        )
    position_ids = torch.arange(live_length, live_length + length, device=states.device)
    step = compiled_verifier_step(verifier) if compile_step else verifier_step(verifier)
    return step(
        states,
        draft_positions.unsqueeze(0),
        position_ids.unsqueeze(0),
        cache,
    )


def load_verifier(
    path: str,
    drafter: PreTrainedModel,
    attn_implementation: str,
) -> tuple[DraftBlockAcceptanceModel, dict[str, Any]]:
    """Load a verifier checkpoint around its draft-model decoder layers."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    num_layers = checkpoint.get("num_layers", 1)
    verifier = DraftBlockAcceptanceModel(
        drafter,
        max_gamma=checkpoint["max_gamma"],
        draft_layer=checkpoint["draft_layer"],
        num_layers=num_layers,
    ).float()
    model_state = checkpoint["model"]
    if num_layers == 1 and any(key.startswith("decoder_layer.") for key in model_state):
        model_state = {
            key.replace("decoder_layer.", "decoder_layers.0.", 1): value
            for key, value in model_state.items()
        }
    verifier.load_state_dict(model_state)
    verifier.config._attn_implementation = attn_implementation
    verifier.requires_grad_(False)
    return verifier.to(drafter.device, torch.bfloat16).eval(), checkpoint
