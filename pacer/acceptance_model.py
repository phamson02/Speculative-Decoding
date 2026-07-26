"""Acceptance verifier built from the draft model's final decoder layers."""

import copy

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM,
    Qwen2RotaryEmbedding,
)


AttentionMask = torch.Tensor | BlockMask | None


class DraftBlockAcceptanceModel(nn.Module):
    def __init__(
        self,
        draft_model: Qwen2ForCausalLM,
        max_gamma: int = 50,
        draft_layer: int = -1,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if max_gamma < 1:
            raise ValueError("max_gamma must be positive")
        num_draft_layers = len(draft_model.model.layers)
        if not -num_draft_layers <= draft_layer < num_draft_layers:
            raise ValueError(f"draft_layer {draft_layer} is out of range")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")

        self.max_gamma = max_gamma
        self.draft_layer = draft_layer % num_draft_layers
        first_draft_layer = self.draft_layer - num_layers + 1
        if first_draft_layer < 0:
            raise ValueError(
                f"Cannot select {num_layers} layers ending at draft layer "
                f"{self.draft_layer}"
            )
        self.draft_layers = list(range(first_draft_layer, self.draft_layer + 1))
        self.gradient_checkpointing = False

        self.config = copy.deepcopy(draft_model.config)
        self.config.num_hidden_layers = num_layers
        self.config.layer_types = ["full_attention"] * num_layers
        self.config._attn_implementation = "flex_attention"

        self.decoder_layers = nn.ModuleList(
            copy.deepcopy(draft_model.model.layers[index])
            for index in self.draft_layers
        )
        for layer_index, layer in enumerate(self.decoder_layers):
            layer.self_attn.layer_idx = layer_index
            layer.self_attn.config = self.config
        reference_parameter = next(self.decoder_layers[0].parameters())
        self.rotary_emb = Qwen2RotaryEmbedding(
            self.config, device=reference_parameter.device
        )
        self.norm = copy.deepcopy(draft_model.model.norm)

        hidden_size = self.config.hidden_size
        factory_kwargs = {
            "device": reference_parameter.device,
            "dtype": reference_parameter.dtype,
        }
        self.draft_position_embeddings = nn.Embedding(
            max_gamma, hidden_size, **factory_kwargs
        )
        self.acceptance_head = nn.Linear(hidden_size, 1, **factory_kwargs)
        nn.init.normal_(
            self.draft_position_embeddings.weight,
            mean=0.0,
            std=self.config.initializer_range,
        )
        nn.init.normal_(
            self.acceptance_head.weight,
            mean=0.0,
            std=self.config.initializer_range,
        )
        nn.init.zeros_(self.acceptance_head.bias)

    @property
    def num_layers(self) -> int:
        return len(self.decoder_layers)

    def gradient_checkpointing_enable(self) -> None:
        """Checkpoint decoder layers to reduce activation memory while training."""
        self.gradient_checkpointing = True

    def forward(
        self,
        block_input: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: AttentionMask = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, Cache | None]:
        if block_input.ndim != 3:
            raise ValueError("block_input must have shape [batch, tokens, hidden_size]")
        if block_input.shape[-1] != self.config.hidden_size:
            raise ValueError(
                f"Expected hidden size {self.config.hidden_size}, "
                f"got {block_input.shape[-1]}"
            )
        batch_size, block_length, _ = block_input.shape
        if past_key_values is None and use_cache:
            past_key_values = DynamicCache(config=self.config)
        if position_ids is None:
            past_length = (
                past_key_values.get_seq_length(0) if past_key_values is not None else 0
            )
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + block_length,
                    device=block_input.device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
        if attention_mask is None:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=block_input,
                attention_mask=None,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
        position_embeddings = self.rotary_emb(block_input, position_ids)
        hidden_states = block_input
        for decoder_layer in self.decoder_layers:
            if self.gradient_checkpointing and self.training:
                hidden_states = checkpoint(
                    lambda states, layer=decoder_layer: layer(
                        states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=None,
                        use_cache=False,
                        position_embeddings=position_embeddings,
                    ),
                    hidden_states,
                    use_reentrant=False,
                )
            else:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                )
        acceptance_logits = self.acceptance_head(self.norm(hidden_states)).squeeze(-1)
        return acceptance_logits, past_key_values

    def forward_packed(
        self,
        hidden_states: torch.Tensor,
        draft_positions: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: BlockMask,
    ) -> torch.Tensor:
        if hidden_states.shape[:2] != draft_positions.shape:
            raise ValueError(
                "draft_positions must match the first two input dimensions"
            )
        if hidden_states.shape[:2] != position_ids.shape:
            raise ValueError("position_ids must match the first two input dimensions")
        if draft_positions.dtype != torch.long:
            raise ValueError("draft_positions must use torch.long")
        if (draft_positions < -1).any():
            raise ValueError("Non-draft positions must be encoded as -1")
        is_draft = draft_positions >= 0
        if not is_draft.any():
            raise ValueError("A packed input must contain at least one draft token")
        if draft_positions[is_draft].max() >= self.max_gamma:
            raise ValueError("A draft position exceeds max_gamma")
        position_additions = self.draft_position_embeddings(
            draft_positions.clamp_min(0)
        ) * is_draft.unsqueeze(-1)
        logits, _ = self(
            hidden_states + position_additions,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        return logits

    def forward_block(
        self,
        draft_hidden_states: torch.Tensor,
        past_key_values: Cache | None = None,
        draft_position_offset: int = 0,
    ) -> tuple[torch.Tensor, Cache | None]:
        if draft_hidden_states.ndim != 3:
            raise ValueError(
                "draft_hidden_states must have shape [batch, tokens, hidden_size]"
            )
        block_length = draft_hidden_states.shape[1]
        if block_length < 1:
            raise ValueError("draft_hidden_states must contain at least one token")
        if draft_position_offset < 0:
            raise ValueError("draft_position_offset must be non-negative")
        if draft_position_offset + block_length > self.max_gamma:
            raise ValueError(
                f"Draft positions end at {draft_position_offset + block_length}, "
                f"exceeding max_gamma {self.max_gamma}"
            )
        draft_positions = torch.arange(
            draft_position_offset,
            draft_position_offset + block_length,
            device=draft_hidden_states.device,
        )
        block_input = draft_hidden_states + self.draft_position_embeddings(
            draft_positions
        )
        return self(block_input, past_key_values=past_key_values)

    def score_block(
        self,
        draft_hidden_states: torch.Tensor,
        past_key_values: Cache | None = None,
        draft_position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, Cache | None]:
        acceptance_logits, past_key_values = self.forward_block(
            draft_hidden_states,
            past_key_values=past_key_values,
            draft_position_offset=draft_position_offset,
        )
        acceptance_probabilities = acceptance_logits.sigmoid()
        block_score = acceptance_probabilities.mean(dim=-1)
        return acceptance_probabilities, block_score, past_key_values
