"""Random-initialized tiny checkpoint with the LingBot-VLA-V2 key layout.

The public checkpoint is 25.5 GB of fp32 weights, so the CPU acceptance path
never downloads it. This helper builds the same key names and tensor ranks
with small widths: a Qwen3-VL backbone, a truncated token-MoE action expert
and the flow-matching action projections. The weight map and the conversion
script use it to exercise the full mapping end to end.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

DEFAULT_LAYERS = 2
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_EXPERTS = 32
DEFAULT_MOE_TOP_K = 4
DEFAULT_MAX_ACTION_DIM = 55
DEFAULT_MAX_STATE_DIM = 55
DEFAULT_INIT_SCALE = 0.02

BACKBONE_PREFIX = "model.qwenvl_with_expert.qwenvl.model"
ACTION_EXPERT_PREFIX = "model.qwenvl_with_expert.qwen_expert.model"


@dataclass(frozen=True)
class TinyCheckpointDims:
    """Widths of the random checkpoint.

    Args:
        layers: Text-backbone and action-expert layer count.
        hidden_size: Backbone and action-expert hidden width. Must be even
            and divisible by four so the GQA and vision widths stay integral.
        num_experts: Fused routed-expert count.
        moe_top_k: Routed experts per token; recorded in the metadata only.
        max_action_dim: Checkpoint action projection width.
        max_state_dim: Checkpoint state projection width.
        seed: Random seed.

    Raises:
        ValueError: If the widths cannot produce integral projections.
    """

    layers: int = DEFAULT_LAYERS
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    num_experts: int = DEFAULT_NUM_EXPERTS
    moe_top_k: int = DEFAULT_MOE_TOP_K
    max_action_dim: int = DEFAULT_MAX_ACTION_DIM
    max_state_dim: int = DEFAULT_MAX_STATE_DIM
    seed: int = 0

    def __post_init__(self) -> None:
        if self.layers < 1:
            raise ValueError(f"layers must be positive, got {self.layers}")
        if self.hidden_size < 8 or self.hidden_size % 4 != 0:
            raise ValueError(
                "hidden_size must be at least 8 and divisible by 4, got "
                f"{self.hidden_size}"
            )
        if self.num_experts < 1:
            raise ValueError(
                f"num_experts must be positive, got {self.num_experts}"
            )
        if not 1 <= self.moe_top_k <= self.num_experts:
            raise ValueError(
                f"moe_top_k must be in [1, {self.num_experts}], got "
                f"{self.moe_top_k}"
            )
        if self.max_action_dim < 1 or self.max_state_dim < 1:
            raise ValueError("max_action_dim and max_state_dim must be positive")


def _vision_hidden_size(hidden_size: int) -> int:
    """Return the tiny vision-tower width for a backbone width."""
    return hidden_size // 2


def _expert_ffn_size(hidden_size: int) -> int:
    """Return the tiny routed/shared expert FFN width."""
    return max(8, hidden_size // 2)


def build_tiny_checkpoint(
    dims: TinyCheckpointDims | None = None,
) -> dict[str, torch.Tensor]:
    """Build a random checkpoint that follows the real module tree.

    Args:
        dims: Tiny widths. Defaults to two layers of width 64.

    Returns:
        A state dict whose names match the public checkpoint sections:
        backbone text and vision tensors, truncated action-expert layers with
        fused routed experts, and the action-head projections.
    """
    dims = dims or TinyCheckpointDims()
    hidden_size = dims.hidden_size
    head_dim = hidden_size // 4
    kv_width = hidden_size // 2
    ffn_size = 2 * hidden_size
    vision_hidden = _vision_hidden_size(hidden_size)
    merger_hidden = vision_hidden * 4
    expert_ffn = _expert_ffn_size(hidden_size)
    vocab_size = 128

    generator = torch.Generator().manual_seed(dims.seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * (
            DEFAULT_INIT_SCALE
        )

    state: dict[str, torch.Tensor] = {}

    # Qwen3-VL text backbone. The checkpoint stores no attention or MLP biases
    # on the text stack.
    text = f"{BACKBONE_PREFIX}.language_model"
    state[f"{text}.embed_tokens.weight"] = rand(vocab_size, hidden_size)
    for layer in range(dims.layers):
        prefix = f"{text}.layers.{layer}"
        state[f"{prefix}.self_attn.q_proj.weight"] = rand(hidden_size, hidden_size)
        state[f"{prefix}.self_attn.k_proj.weight"] = rand(kv_width, hidden_size)
        state[f"{prefix}.self_attn.v_proj.weight"] = rand(kv_width, hidden_size)
        state[f"{prefix}.self_attn.o_proj.weight"] = rand(hidden_size, hidden_size)
        state[f"{prefix}.self_attn.q_norm.weight"] = rand(head_dim)
        state[f"{prefix}.self_attn.k_norm.weight"] = rand(head_dim)
        state[f"{prefix}.input_layernorm.weight"] = rand(hidden_size)
        state[f"{prefix}.post_attention_layernorm.weight"] = rand(hidden_size)
        state[f"{prefix}.mlp.gate_proj.weight"] = rand(ffn_size, hidden_size)
        state[f"{prefix}.mlp.up_proj.weight"] = rand(ffn_size, hidden_size)
        state[f"{prefix}.mlp.down_proj.weight"] = rand(hidden_size, ffn_size)
    state[f"{text}.norm.weight"] = rand(hidden_size)

    # Qwen3-VL vision tower: patch embedding, one block, merger and one
    # deepstack merger.
    vision = f"{BACKBONE_PREFIX}.visual"
    state[f"{vision}.patch_embed.proj.weight"] = rand(
        vision_hidden, 3, 2, 16, 16
    )
    state[f"{vision}.patch_embed.proj.bias"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.norm1.weight"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.norm1.bias"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.norm2.weight"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.norm2.bias"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.attn.qkv.weight"] = rand(
        3 * vision_hidden, vision_hidden
    )
    state[f"{vision}.blocks.0.attn.qkv.bias"] = rand(3 * vision_hidden)
    state[f"{vision}.blocks.0.attn.proj.weight"] = rand(
        vision_hidden, vision_hidden
    )
    state[f"{vision}.blocks.0.attn.proj.bias"] = rand(vision_hidden)
    state[f"{vision}.blocks.0.mlp.linear_fc1.weight"] = rand(
        2 * vision_hidden, vision_hidden
    )
    state[f"{vision}.blocks.0.mlp.linear_fc1.bias"] = rand(2 * vision_hidden)
    state[f"{vision}.blocks.0.mlp.linear_fc2.weight"] = rand(
        vision_hidden, 2 * vision_hidden
    )
    state[f"{vision}.blocks.0.mlp.linear_fc2.bias"] = rand(vision_hidden)

    mergers = (
        ("merger", vision_hidden),
        ("deepstack_merger_list.0", merger_hidden),
    )
    for name, norm_width in mergers:
        prefix = f"{vision}.{name}"
        state[f"{prefix}.norm.weight"] = rand(norm_width)
        state[f"{prefix}.norm.bias"] = rand(norm_width)
        state[f"{prefix}.linear_fc1.weight"] = rand(
            merger_hidden, merger_hidden
        )
        state[f"{prefix}.linear_fc1.bias"] = rand(merger_hidden)
        state[f"{prefix}.linear_fc2.weight"] = rand(hidden_size, merger_hidden)
        state[f"{prefix}.linear_fc2.bias"] = rand(hidden_size)

    # Token-MoE action expert. The attention projections carry biases, the
    # routed experts are fused 3D tensors, and each layer has the checkpoint's
    # AdaNorm gamma/beta pairs.
    for layer in range(dims.layers):
        prefix = f"{ACTION_EXPERT_PREFIX}.layers.{layer}"
        state[f"{prefix}.self_attn.q_proj.weight"] = rand(
            hidden_size, hidden_size
        )
        state[f"{prefix}.self_attn.q_proj.bias"] = rand(hidden_size)
        state[f"{prefix}.self_attn.k_proj.weight"] = rand(kv_width, hidden_size)
        state[f"{prefix}.self_attn.k_proj.bias"] = rand(kv_width)
        state[f"{prefix}.self_attn.v_proj.weight"] = rand(kv_width, hidden_size)
        state[f"{prefix}.self_attn.v_proj.bias"] = rand(kv_width)
        state[f"{prefix}.self_attn.o_proj.weight"] = rand(
            hidden_size, hidden_size
        )
        state[f"{prefix}.input_layernorm.weight"] = rand(hidden_size)
        state[f"{prefix}.input_layernorm.gamma.weight"] = rand(
            hidden_size, hidden_size
        )
        state[f"{prefix}.input_layernorm.beta.bias"] = rand(hidden_size)
        state[f"{prefix}.post_attention_layernorm.weight"] = rand(hidden_size)
        state[f"{prefix}.post_attention_layernorm.gamma.weight"] = rand(
            hidden_size, hidden_size
        )
        state[f"{prefix}.post_attention_layernorm.gamma.bias"] = rand(
            hidden_size
        )

        mlp = f"{prefix}.mlp"
        state[f"{mlp}.gate.weight"] = rand(dims.num_experts, hidden_size)
        state[f"{mlp}.experts.gate_proj"] = rand(
            dims.num_experts, expert_ffn, hidden_size
        )
        state[f"{mlp}.experts.up_proj"] = rand(
            dims.num_experts, expert_ffn, hidden_size
        )
        state[f"{mlp}.experts.down_proj"] = rand(
            dims.num_experts, hidden_size, expert_ffn
        )
        state[f"{mlp}.shared_expert.gate_proj.weight"] = rand(
            expert_ffn, hidden_size
        )
        state[f"{mlp}.shared_expert.up_proj.weight"] = rand(
            expert_ffn, hidden_size
        )
        state[f"{mlp}.shared_expert.down_proj.weight"] = rand(
            hidden_size, expert_ffn
        )
        state[f"{mlp}.e_score_correction_bias"] = rand(dims.num_experts)

    state[f"{ACTION_EXPERT_PREFIX}.norm.weight"] = rand(hidden_size)

    # Flow-matching action head projections. ``action_time_mlp_in`` consumes
    # the concatenated action and time embeddings.
    state["model.state_proj.weight"] = rand(hidden_size, dims.max_state_dim)
    state["model.state_proj.bias"] = rand(hidden_size)
    state["model.action_in_proj.weight"] = rand(hidden_size, dims.max_action_dim)
    state["model.action_in_proj.bias"] = rand(hidden_size)
    state["model.action_out_proj.weight"] = rand(dims.max_action_dim, hidden_size)
    state["model.action_out_proj.bias"] = rand(dims.max_action_dim)
    state["model.action_time_mlp_in.weight"] = rand(hidden_size, 2 * hidden_size)
    state["model.action_time_mlp_in.bias"] = rand(hidden_size)
    state["model.action_time_mlp_out.weight"] = rand(hidden_size, hidden_size)
    state["model.action_time_mlp_out.bias"] = rand(hidden_size)

    return state


def describe_tiny_checkpoint(dims: TinyCheckpointDims) -> dict[str, object]:
    """Return the metadata recorded next to a generated checkpoint."""
    return {
        "kind": "random-init-lingbot-vla-v2-6b",
        "layers": dims.layers,
        "hidden_size": dims.hidden_size,
        "num_experts": dims.num_experts,
        "moe_top_k": dims.moe_top_k,
        "expert_ffn_size": _expert_ffn_size(dims.hidden_size),
        "vision_hidden_size": _vision_hidden_size(dims.hidden_size),
        "max_action_dim": dims.max_action_dim,
        "max_state_dim": dims.max_state_dim,
        "seed": dims.seed,
        "dtype": "float32",
    }


__all__ = [
    "TinyCheckpointDims",
    "build_tiny_checkpoint",
    "describe_tiny_checkpoint",
]
