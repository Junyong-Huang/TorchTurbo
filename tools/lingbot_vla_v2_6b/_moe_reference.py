"""Independent token-MoE reference for the LingBot-VLA-V2 action expert.

The math is transcribed from the official ``Qwen2TokenMoeBlock`` in
``lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py`` at official commit
``be969b8fd117fb70550c5d4bf4bc328211b5b1b6``:

* router logits are computed in fp32 and sigmoid (or softmax) activated;
* ``e_score_correction_bias`` is added for top-k selection only;
* the selected weights are gathered from the unbiased scores, normalized and
  scaled by ``routed_scaling_factor``;
* both dispatch formulations are provided: the grouped per-expert dispatch
  that matches the official fused kernel, and the official eager all-experts
  formulation;
* the shared expert is added to every token.

The helper reads tensors from a TorchTurbo block but does not import the
TorchTurbo MoE implementation, so the tools compare two code paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class MoEReferenceWeights:
    """Tensors needed by the reference computation."""

    gate: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    shared_gate_proj: torch.Tensor
    shared_up_proj: torch.Tensor
    shared_down_proj: torch.Tensor
    correction_bias: torch.Tensor
    shared_expert_gate: torch.Tensor | None = None


def reference_weights_from_block(block: nn.Module) -> MoEReferenceWeights:
    """Read the reference tensors from a token-MoE block."""
    shared_expert_gate = None
    if block.shared_expert_gate is not None:
        shared_expert_gate = block.shared_expert_gate.weight
    return MoEReferenceWeights(
        gate=block.gate.weight,
        gate_proj=block.experts.gate_proj,
        up_proj=block.experts.up_proj,
        down_proj=block.experts.down_proj,
        shared_gate_proj=block.shared_expert.gate_proj.weight,
        shared_up_proj=block.shared_expert.up_proj.weight,
        shared_down_proj=block.shared_expert.down_proj.weight,
        correction_bias=block.e_score_correction_bias,
        shared_expert_gate=shared_expert_gate,
    )


def reference_router(
    hidden_states: torch.Tensor,
    weights: MoEReferenceWeights,
    *,
    top_k: int,
    activation: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference top-k router.

    Args:
        hidden_states: Input shaped ``[batch, seq, hidden]``.
        weights: Reference tensors.
        top_k: Experts selected per token.
        activation: ``sigmoid`` or ``softmax``.
        norm_topk_prob: Whether selected weights are renormalized.
        routed_scaling_factor: Scale applied after normalization.

    Returns:
        ``(routing_weights, selected_experts, router_logits)``.
    """
    hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    router_logits = F.linear(hidden_flat.float(), weights.gate.float())
    if activation == "sigmoid":
        routing_scores = router_logits.sigmoid()
    elif activation == "softmax":
        routing_scores = F.softmax(router_logits, dim=1, dtype=torch.float)
    else:
        raise ValueError(f"Unsupported router activation {activation!r}")

    scores_for_choice = routing_scores + weights.correction_bias.unsqueeze(0)
    _, selected_experts = torch.topk(scores_for_choice, top_k, dim=-1)
    routing_weights = routing_scores.gather(1, selected_experts)
    if norm_topk_prob:
        routing_weights = routing_weights / (
            routing_weights.sum(dim=-1, keepdim=True) + 1e-20
        )
    routing_weights = routing_weights * routed_scaling_factor
    routing_weights = routing_weights.to(hidden_states.dtype)
    return routing_weights, selected_experts, router_logits


def _reference_shared_expert(
    hidden_flat: torch.Tensor,
    weights: MoEReferenceWeights,
    use_shared_expert_gate: bool,
) -> torch.Tensor:
    """Reference shared-expert computation."""
    shared_gate = F.linear(hidden_flat, weights.shared_gate_proj)
    shared_up = F.linear(hidden_flat, weights.shared_up_proj)
    shared_output = F.linear(F.silu(shared_gate) * shared_up, weights.shared_down_proj)
    if use_shared_expert_gate:
        shared_output = (
            torch.sigmoid(F.linear(hidden_flat, weights.shared_expert_gate))
            * shared_output
        )
    return shared_output


def reference_moe_forward_grouped(
    hidden_states: torch.Tensor,
    weights: MoEReferenceWeights,
    *,
    top_k: int,
    num_experts: int,
    activation: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    use_shared_expert_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference token-MoE forward with grouped expert dispatch.

    Args:
        hidden_states: Input shaped ``[batch, seq, hidden]``.
        weights: Reference tensors.
        top_k: Experts selected per token.
        num_experts: Routed expert count.
        activation: ``sigmoid`` or ``softmax``.
        norm_topk_prob: Whether selected weights are renormalized.
        routed_scaling_factor: Scale applied after normalization.
        use_shared_expert_gate: Whether the shared expert gets a sigmoid gate.

    Returns:
        ``(output, router_logits)`` with the output shaped like the input.
    """
    batch_size, sequence_length, hidden_size = hidden_states.shape
    hidden_flat = hidden_states.reshape(-1, hidden_size)
    routing_weights, selected_experts, router_logits = reference_router(
        hidden_states,
        weights,
        top_k=top_k,
        activation=activation,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
    )

    final_hidden_states = torch.zeros_like(hidden_flat)
    for expert_idx in range(num_experts):
        token_indices, slot_indices = (selected_experts == expert_idx).nonzero(
            as_tuple=True
        )
        if token_indices.numel() == 0:
            continue
        expert_input = hidden_flat[token_indices]
        gate = F.linear(expert_input, weights.gate_proj[expert_idx])
        up = F.linear(expert_input, weights.up_proj[expert_idx])
        expert_output = F.linear(F.silu(gate) * up, weights.down_proj[expert_idx])
        expert_weights = routing_weights[token_indices, slot_indices].unsqueeze(-1)
        final_hidden_states = final_hidden_states.index_add(
            0, token_indices, expert_output * expert_weights
        )

    output = final_hidden_states + _reference_shared_expert(
        hidden_flat, weights, use_shared_expert_gate
    )
    return (
        output.reshape(batch_size, sequence_length, hidden_size),
        router_logits,
    )


def reference_moe_forward_eager(
    hidden_states: torch.Tensor,
    weights: MoEReferenceWeights,
    *,
    top_k: int,
    num_experts: int,
    activation: str,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    use_shared_expert_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference token-MoE forward using the official eager path.

    Every expert runs on every token, then the one-hot expert mask combines
    the outputs with the routed weights. This is a different formulation from
    the grouped dispatch, so comparing both paths catches dispatch mistakes.
    """
    batch_size, sequence_length, hidden_size = hidden_states.shape
    hidden_flat = hidden_states.reshape(-1, hidden_size)
    routing_weights, selected_experts, router_logits = reference_router(
        hidden_states,
        weights,
        top_k=top_k,
        activation=activation,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
    )

    expert_outputs = []
    for expert_idx in range(num_experts):
        gate = F.linear(hidden_flat, weights.gate_proj[expert_idx])
        up = F.linear(hidden_flat, weights.up_proj[expert_idx])
        expert_outputs.append(
            F.linear(F.silu(gate) * up, weights.down_proj[expert_idx])
        )
    stacked_outputs = torch.stack(expert_outputs, dim=0)
    expert_mask = F.one_hot(selected_experts, num_classes=num_experts).float()
    combined_weights = (
        expert_mask * routing_weights.unsqueeze(-1).float()
    ).sum(dim=1).to(hidden_states.dtype)
    final_hidden_states = torch.einsum(
        "ebd,be->bd", stacked_outputs, combined_weights
    )
    output = final_hidden_states + _reference_shared_expert(
        hidden_flat, weights, use_shared_expert_gate
    )
    return (
        output.reshape(batch_size, sequence_length, hidden_size),
        router_logits,
    )
