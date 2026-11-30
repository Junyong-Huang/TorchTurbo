"""Token-level MoE block for the LingBot-VLA-V2 action expert.

Each action-expert layer whose index appears in ``config.moe_layers`` replaces
its dense MLP with :class:`LingbotTokenMoe`. The block mirrors the official
``Qwen2TokenMoeBlock`` in
``lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py`` (official commit
``be969b8fd117fb70550c5d4bf4bc328211b5b1b6``):

* the router gate is a bias-free ``nn.Linear`` shaped ``[num_experts, hidden]``;
* router logits are computed in fp32, then sigmoid (or softmax) activated;
* ``e_score_correction_bias`` participates in top-k selection only;
* the routed weights are gathered from the unbiased scores, normalized
  (``norm_topk_prob=True``) and multiplied by ``routed_scaling_factor``;
* the 32 routed experts are stored as fused 3D tensors so the module tree keeps
  the checkpoint names ``mlp.experts.{gate,up,down}_proj``;
* the shared expert always runs and optionally applies a sigmoid gate.

The checkpoint config requests ``moe_implementation="fused"``, but the fused
group-GEMM kernel is a GPU-only path (L3/L4). On CPU the block resolves the
backend to ``eager`` and computes the routed experts with the reference
grouped dispatch; on a GPU the fused request is kept and the kernel placeholder
fails loudly until the L3/L4 kernel lands. :func:`resolve_moe_backend` owns that
policy. :class:`ExpertParallelLayout` reserves the expert-dimension shard
interface for a future EP>1 plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .configuration_lingbot_vla_v2_6b import LingbotVLAV2Config

MOE_BACKEND_EAGER = "eager"
MOE_BACKEND_FUSED = "fused"
SUPPORTED_MOE_BACKENDS = (MOE_BACKEND_EAGER, MOE_BACKEND_FUSED)

# The fused expert tensors are stacked on the expert dimension, so an EP>1
# plan shards dim 0 for all three projections.
EXPERT_PARALLEL_SHARD_DIMS: dict[str, int] = {
    "gate_proj": 0,
    "up_proj": 0,
    "down_proj": 0,
}


def resolve_moe_backend(requested: str, device: torch.device) -> str:
    """Resolve the expert backend for ``device``.

    The fused group-GEMM kernel only exists for the CUDA GPU L3/L4 path. A
    non-CUDA device has no kernel, so a fused request falls back to the eager
    reference implementation instead of failing or running a fake fused path.

    Args:
        requested: ``eager`` or ``fused`` from the checkpoint config.
        device: Device the block will run on.

    Returns:
        The backend that computes the routed experts.

    Raises:
        ValueError: If ``requested`` is not a supported backend.
    """
    if requested not in SUPPORTED_MOE_BACKENDS:
        raise ValueError(
            f"moe_implementation must be one of {SUPPORTED_MOE_BACKENDS}, "
            f"got {requested!r}"
        )
    if requested == MOE_BACKEND_FUSED and device.type != "cuda":
        return MOE_BACKEND_EAGER
    return requested


@dataclass(frozen=True)
class ExpertParallelLayout:
    """Expert placement for the fused routed-expert tensors.

    Only EP=1 is built by this adapter. The layout records the split contract
    so a GPU EP>1 plan can shard ``experts.gate_proj/up_proj/down_proj`` on the
    expert dimension without changing the module tree.

    Args:
        num_experts: Total routed expert count.
        ep_size: Expert-parallel world size.
        ep_rank: Expert-parallel rank.

    Raises:
        NotImplementedError: If ``ep_size`` is greater than one.
        ValueError: If the expert count is not positive.
    """

    num_experts: int
    ep_size: int = 1
    ep_rank: int = 0

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError(
                f"num_experts must be positive, got {self.num_experts}"
            )
        if self.ep_size != 1 or self.ep_rank != 0:
            raise NotImplementedError(
                "Expert parallel > 1 is reserved for the GPU L3/L4 path; "
                "the first SFT adaptation runs with EP=1."
            )

    @property
    def num_local_experts(self) -> int:
        """Routed experts held by this rank."""
        return self.num_experts // self.ep_size

    @property
    def local_expert_indices(self) -> tuple[int, ...]:
        """Global indices of the experts held by this rank."""
        start = self.ep_rank * self.num_local_experts
        return tuple(range(start, start + self.num_local_experts))


class FusedRoutedExperts(nn.Module):
    """Fused storage for the routed experts.

    The checkpoint stores one tensor per projection instead of one MLP per
    expert, and each tensor keeps the fused layout:
    ``gate_proj``/``up_proj`` are ``[num_experts, intermediate, hidden]`` and
    ``down_proj`` is ``[num_experts, hidden, intermediate]``.

    Args:
        num_experts: Routed expert count.
        hidden_size: Action-expert hidden width.
        intermediate_size: Routed expert FFN width.
        initializer_range: Standard deviation of the normal initialization.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.initializer_range = initializer_range
        self.gate_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_size, hidden_size)
        )
        self.up_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_size, hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize every projection with the checkpoint normal law."""
        nn.init.normal_(self.gate_proj, mean=0.0, std=self.initializer_range)
        nn.init.normal_(self.up_proj, mean=0.0, std=self.initializer_range)
        nn.init.normal_(self.down_proj, mean=0.0, std=self.initializer_range)

    def expert_mlp(self, expert_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run one routed expert on ``hidden_states``.

        Args:
            expert_idx: Global routed expert index.
            hidden_states: Tokens assigned to the expert, ``[tokens, hidden]``.

        Returns:
            Expert output shaped ``[tokens, hidden]``.
        """
        # The official token config leaves hidden_act at the Qwen2 default,
        # so every routed and shared expert uses SwiGLU.
        gate = F.linear(hidden_states, self.gate_proj[expert_idx])
        up = F.linear(hidden_states, self.up_proj[expert_idx])
        return F.linear(F.silu(gate) * up, self.down_proj[expert_idx])


class SharedExpertMLP(nn.Module):
    """SwiGLU shared expert applied to every token."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        return self.down_proj(F.silu(gate) * up)


class LingbotTokenMoe(nn.Module):
    """Token-level MoE block for one action-expert layer.

    Args:
        config: Merged VLA config holding the token-MoE fields.
        layer_idx: Action-expert layer index this block belongs to.
        expert_parallel_size: Expert-parallel world size; only 1 is built.
        expert_parallel_rank: Expert-parallel rank; only 0 is built.

    Attributes:
        num_experts: Routed expert count.
        top_k: Experts selected per token.
        norm_topk_prob: Whether the selected weights are renormalized.
        routed_scaling_factor: Scale applied after normalization.
        router_activation: ``sigmoid`` or ``softmax``.
        use_shared_expert_gate: Whether the shared expert gets a sigmoid gate.
        expert_parallel: The EP layout reserved for a future EP>1 plan.
    """

    def __init__(
        self,
        config: LingbotVLAV2Config,
        layer_idx: int | None = None,
        *,
        expert_parallel_size: int = 1,
        expert_parallel_rank: int = 0,
    ) -> None:
        super().__init__()
        if config.router_activation not in ("sigmoid", "softmax"):
            raise ValueError(
                "router_activation must be 'sigmoid' or 'softmax', got "
                f"{config.router_activation!r}"
            )
        if config.moe_implementation not in SUPPORTED_MOE_BACKENDS:
            raise ValueError(
                "moe_implementation must be one of "
                f"{SUPPORTED_MOE_BACKENDS}, got {config.moe_implementation!r}"
            )
        if not 1 <= config.moe_top_k <= config.num_experts:
            raise ValueError(
                f"top_k must be in [1, num_experts], got {config.moe_top_k} with "
                f"{config.num_experts} experts"
            )

        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.expert_hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.moe_top_k
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.router_activation = config.router_activation
        self.use_shared_expert_gate = config.use_shared_expert_gate
        self.moe_implementation = config.moe_implementation
        self.expert_parallel = ExpertParallelLayout(
            num_experts=self.num_experts,
            ep_size=expert_parallel_size,
            ep_rank=expert_parallel_rank,
        )

        initializer_range = float(config.text_config.initializer_range)

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = FusedRoutedExperts(
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size=config.token_moe_intermediate_size,
            initializer_range=initializer_range,
        )
        self.shared_expert = SharedExpertMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.token_shared_intermediate_size,
        )
        self.shared_expert_gate = (
            nn.Linear(self.hidden_size, 1, bias=False)
            if self.use_shared_expert_gate
            else None
        )

        # Selection bias from the loss-free balancing rule. The official run
        # config sets bias_update_speed=0, so the checkpoint value is used
        # as-is and no update is applied here.
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.num_experts, dtype=torch.float32),
        )

    @property
    def num_local_experts(self) -> int:
        """Routed experts held by this rank."""
        return self.expert_parallel.num_local_experts

    @property
    def local_expert_indices(self) -> tuple[int, ...]:
        """Global indices of the routed experts held by this rank."""
        return self.expert_parallel.local_expert_indices

    def backend_for(self, device: torch.device) -> str:
        """Return the expert backend this block resolves to on ``device``.

        Args:
            device: Device the block will run on.

        Returns:
            ``eager`` on CPU (the fused request falls back) or the requested
            backend on a CUDA device.
        """
        return resolve_moe_backend(self.moe_implementation, device)

    def shard_experts(self, ep_size: int, ep_rank: int) -> ExpertParallelLayout:
        """Reserve the expert-dimension shard interface.

        Args:
            ep_size: Expert-parallel world size.
            ep_rank: Expert-parallel rank.

        Returns:
            The EP layout for this block.

        Raises:
            NotImplementedError: If ``ep_size`` is greater than one.
        """
        if ep_size == 1 and ep_rank == 0:
            self.expert_parallel = ExpertParallelLayout(
                num_experts=self.num_experts,
                ep_size=ep_size,
                ep_rank=ep_rank,
            )
            return self.expert_parallel
        raise NotImplementedError(
            "EP>1 expert sharding is reserved for the GPU L3/L4 path; "
            "the fused experts are stored on dim "
            f"{EXPERT_PARALLEL_SHARD_DIMS['gate_proj']}."
        )

    def route(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the top-k experts for every token.

        Args:
            hidden_states: Block input shaped ``[batch, seq, hidden]``.

        Returns:
            A tuple of ``(routing_weights, selected_experts, router_logits)``
            with shapes ``[tokens, top_k]``, ``[tokens, top_k]`` and
            ``[tokens, num_experts]``. The weights already include the
            normalization and ``routed_scaling_factor``.
        """
        hidden_flat = hidden_states.reshape(-1, self.hidden_size)
        # Router logits stay in fp32: bf16 gate logits can flip top-k on
        # near-equal scores.
        with torch.amp.autocast(device_type=hidden_flat.device.type, enabled=False):
            router_logits = F.linear(hidden_flat.float(), self.gate.weight.float())

        if self.router_activation == "sigmoid":
            routing_scores = router_logits.sigmoid()
        else:
            routing_scores = F.softmax(router_logits, dim=1, dtype=torch.float)

        scores_for_choice = routing_scores + self.e_score_correction_bias.unsqueeze(0)
        _, selected_experts = torch.topk(scores_for_choice, self.top_k, dim=-1)
        routing_weights = routing_scores.gather(1, selected_experts)
        if self.norm_topk_prob:
            routing_weights = routing_weights / (
                routing_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
        if self.routed_scaling_factor != 1.0:
            routing_weights = routing_weights * self.routed_scaling_factor
        routing_weights = routing_weights.to(hidden_states.dtype)
        return routing_weights, selected_experts, router_logits

    def _reference_expert_forward(
        self,
        hidden_flat: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the routed experts with the reference implementation.

        Tokens are grouped per expert, the expert runs once per group, and the
        weighted outputs are accumulated back. This is the CPU fallback for
        the fused group-GEMM kernel.

        Args:
            hidden_flat: Tokens shaped ``[tokens, hidden]``.
            routing_weights: Top-k weights ``[tokens, top_k]``.
            selected_experts: Top-k expert indices ``[tokens, top_k]``.

        Returns:
            Routed output shaped ``[tokens, hidden]``.
        """
        final_hidden_states = torch.zeros_like(hidden_flat)
        for expert_idx in range(self.num_experts):
            token_indices, slot_indices = (selected_experts == expert_idx).nonzero(
                as_tuple=True
            )
            if token_indices.numel() == 0:
                continue
            expert_input = hidden_flat[token_indices]
            expert_output = self.experts.expert_mlp(expert_idx, expert_input)
            expert_weights = routing_weights[token_indices, slot_indices].unsqueeze(-1)
            final_hidden_states = final_hidden_states.index_add(
                0, token_indices, expert_output * expert_weights
            )
        return final_hidden_states

    def _fused_expert_forward(
        self,
        hidden_flat: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> torch.Tensor:
        """Placeholder for the GPU fused group-GEMM path.

        Raises:
            NotImplementedError: Always; the fused kernel is reserved for the
                GPU L3/L4 adaptation.
        """
        raise NotImplementedError(
            "The fused token-MoE group-GEMM kernel is reserved for the GPU "
            "L3/L4 path; CPU runs the eager reference fallback."
        )

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the token-MoE block.

        Args:
            hidden_states: Block input shaped ``[batch, seq, hidden]``.

        Returns:
            A tuple of the block output shaped ``[batch, seq, hidden]`` and
            the fp32 router logits shaped ``[tokens, num_experts]``.
        """
        batch_size, sequence_length, hidden_size = hidden_states.shape
        routing_weights, selected_experts, router_logits = self.route(hidden_states)
        hidden_flat = hidden_states.reshape(-1, hidden_size)

        if self.backend_for(hidden_states.device) == MOE_BACKEND_FUSED:
            final_hidden_states = self._fused_expert_forward(
                hidden_flat, routing_weights, selected_experts
            )
        else:
            final_hidden_states = self._reference_expert_forward(
                hidden_flat, routing_weights, selected_experts
            )
        shared_output = self.shared_expert(hidden_flat)
        if self.shared_expert_gate is not None:
            shared_output = torch.sigmoid(
                self.shared_expert_gate(hidden_flat)
            ) * shared_output
        final_hidden_states = final_hidden_states + shared_output
        return (
            final_hidden_states.reshape(batch_size, sequence_length, hidden_size),
            router_logits,
        )


def is_token_moe_layer(config: LingbotVLAV2Config, layer_idx: int) -> bool:
    """Return whether an action-expert layer uses token-level MoE."""
    return layer_idx in config.moe_layers


def build_action_expert_mlp(
    config: LingbotVLAV2Config, layer_idx: int
) -> LingbotTokenMoe:
    """Build the MLP of action-expert layer ``layer_idx``.

    This is the replacement seam used by the action-expert stack: every layer
    listed in ``config.moe_layers`` gets a :class:`LingbotTokenMoe` block
    instead of the dense MLP.

    Args:
        config: Merged VLA config.
        layer_idx: Action-expert layer index.

    Returns:
        The token-MoE block for the layer.

    Raises:
        ValueError: If the layer is not a token-MoE layer.
    """
    if not is_token_moe_layer(config, layer_idx):
        raise ValueError(
            f"action-expert layer {layer_idx} is not a token-MoE layer; "
            f"moe_layers={config.moe_layers}."
        )
    return LingbotTokenMoe(config, layer_idx=layer_idx)


__all__ = [
    "EXPERT_PARALLEL_SHARD_DIMS",
    "ExpertParallelLayout",
    "FusedRoutedExperts",
    "LingbotTokenMoe",
    "MOE_BACKEND_EAGER",
    "MOE_BACKEND_FUSED",
    "SUPPORTED_MOE_BACKENDS",
    "SharedExpertMLP",
    "build_action_expert_mlp",
    "is_token_moe_layer",
    "resolve_moe_backend",
]
