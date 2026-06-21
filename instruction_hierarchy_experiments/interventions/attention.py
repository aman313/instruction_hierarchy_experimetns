"""Post-softmax attention interventions for Qwen3 eager attention.

The implementation registers a Transformers attention interface and activates it
only inside :func:`attention_intervention`. Outside that context the registered
kernel is numerically the ordinary eager implementation.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Literal

import torch
from torch import nn

Redistribution = Literal["proportional", "uniform"]


@dataclass
class AttentionIntervention:
    target_mask: torch.Tensor  # (batch, padded_prompt_width), bool
    selected_heads: dict[int, tuple[int, ...]]
    factor: float
    prompt_width: int
    max_decode_steps: int = 32
    redistribution: Redistribution = "proportional"


_ACTIVE: ContextVar[AttentionIntervention | None] = ContextVar(
    "qwen3_attention_intervention",
    default=None,
)
_INTERFACE_NAME = "ih_postsoftmax_intervention"
_REGISTERED = False


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, n_kv_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)
    )


def _edit_attention_weights(
    weights: torch.Tensor,
    *,
    target_mask: torch.Tensor,
    selected_head_indices: tuple[int, ...],
    factor: float,
    allowed_keys: torch.Tensor | None,
    redistribution: Redistribution,
) -> torch.Tensor:
    """Edit selected head rows while preserving row sums.

    ``weights`` has shape ``(B,H,Q,K)`` and ``target_mask`` has shape ``(B,K)``.
    """
    if not selected_head_indices or factor == 1.0 or not target_mask.any():
        return weights

    batch, n_heads, q_len, key_len = weights.shape
    head_mask = torch.zeros(n_heads, dtype=torch.bool, device=weights.device)
    head_mask[list(selected_head_indices)] = True
    edit = (
        head_mask.view(1, n_heads, 1, 1)
        & target_mask.view(batch, 1, 1, key_len)
    ).expand(batch, n_heads, q_len, key_len)

    scaled = torch.where(edit, weights * factor, weights)
    if redistribution == "proportional" or factor != 0.0:
        return scaled / scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Uniform knockout control: redistribute removed target mass uniformly over
    # non-target keys that are legal under the causal/padding mask.
    removed = torch.where(edit, weights, torch.zeros_like(weights)).sum(
        dim=-1,
        keepdim=True,
    )
    if allowed_keys is None:
        allowed = torch.ones(
            (batch, 1, q_len, key_len),
            dtype=torch.bool,
            device=weights.device,
        )
    else:
        allowed = allowed_keys.to(device=weights.device, dtype=torch.bool)
        if allowed.shape[1] == 1:
            allowed = allowed.expand(batch, n_heads, q_len, key_len)
    destinations = allowed & ~target_mask.view(batch, 1, 1, key_len)
    destinations = destinations & head_mask.view(1, n_heads, 1, 1)
    count = destinations.sum(dim=-1, keepdim=True).clamp_min(1)
    return scaled + destinations.to(weights.dtype) * (removed / count)


def _intervention_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    weights = nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=module.training)

    intervention = _ACTIVE.get()
    layer_idx = int(getattr(module, "layer_idx", -1))
    selected = () if intervention is None else intervention.selected_heads.get(layer_idx, ())
    if intervention is not None and selected:
        key_len = weights.shape[-1]
        decode_step = key_len - intervention.prompt_width - 1
        if weights.shape[-2] == 1 and 0 <= decode_step < intervention.max_decode_steps:
            target = torch.zeros(
                (weights.shape[0], key_len),
                dtype=torch.bool,
                device=weights.device,
            )
            width = min(intervention.prompt_width, key_len)
            target[:, :width] = intervention.target_mask[:, :width].to(weights.device)
            allowed = None
            if attention_mask is not None:
                # Additive masks are zero on legal keys and large-negative on
                # padding/future keys. Select the final q rows used here.
                allowed = attention_mask[..., -weights.shape[-2] :, :] == 0
            weights = _edit_attention_weights(
                weights,
                target_mask=target,
                selected_head_indices=selected,
                factor=intervention.factor,
                allowed_keys=allowed,
                redistribution=intervention.redistribution,
            )

    output = torch.matmul(weights, value_states)
    output = output.transpose(1, 2).contiguous()
    return output, weights


def register_attention_interface() -> str:
    global _REGISTERED
    if not _REGISTERED:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register(_INTERFACE_NAME, _intervention_attention_forward)
        # A custom attention kernel also needs the eager causal-mask factory.
        # Without this registration Transformers treats prefill differently and
        # the nominal no-intervention arm is not equivalent to eager attention.
        ALL_MASK_ATTENTION_FUNCTIONS.register(_INTERFACE_NAME, eager_mask)
        _REGISTERED = True
    return _INTERFACE_NAME


@contextmanager
def attention_intervention(config: AttentionIntervention | None) -> Iterator[None]:
    token = _ACTIVE.set(config)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
