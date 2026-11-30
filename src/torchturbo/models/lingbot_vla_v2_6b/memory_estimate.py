"""Planning estimates for the LingBot-VLA-V2 6B parameter and memory budget.

The estimates are analytic: they count the parameters of the checkpoint module
tree from the merged config, without instantiating the 28 GB checkpoint. The
backbone and vision formulas are cross-checked against the real modules in
``tests/models/test_lingbot_vla_v2_6b_memory_estimate.py``.

Counted components:

``embeddings``
    Tied Qwen3-VL input embedding; the checkpoint has no ``lm_head``.
``backbone_text``
    The 36 dense Qwen3-VL text layers and the final norm.
``vision_tower``
    Patch embedding, position embedding and the vision transformer blocks.
``vision_projector``
    Merger and deepstack mergers.
``action_expert``
    The 36-layer token-MoE action expert (attention, two AdaLN norms, router,
    fused routed experts, shared expert, final norm).
``action_head``
    The flow-matching projections (``state_proj`` and ``action_*``).

The memory estimate is a planning bound, not a measurement. Activations cover
the tensors a training step must keep for the backward pass; vocabulary logits
are excluded because the first SFT version only backpropagates the flow
matching loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GIB = 1024**3

DTYPE_BYTES: dict[str, int] = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
}

# The CPU acceptance path only constructs the optimizer, so it keeps no state.
CPU_SMOKE_OPTIMIZER_BYTES_PER_PARAMETER = 0
# FP32 AdamW keeps two moments per parameter. The GPU reference uses muon, but
# AdamW is a conservative upper bound for the optimizer footprint.
GPU_REFERENCE_OPTIMIZER_BYTES_PER_PARAMETER = 8


@dataclass(frozen=True)
class ParameterBreakdown:
    """Active training parameters grouped by checkpoint component."""

    embeddings: int
    backbone_text: int
    vision_tower: int
    vision_projector: int
    action_expert: int
    action_head: int

    @property
    def total(self) -> int:
        """Total active parameter count."""
        return (
            self.embeddings
            + self.backbone_text
            + self.vision_tower
            + self.vision_projector
            + self.action_expert
            + self.action_head
        )

    def to_dict(self) -> dict[str, int]:
        """Return the breakdown plus the total as a dictionary."""
        return {**asdict(self), "total": self.total}


@dataclass(frozen=True)
class ActivationBreakdown:
    """Activation bytes kept for one training step's backward pass."""

    backbone_text: int
    action_expert: int
    vision_tower: int
    action_head: int

    @property
    def total(self) -> int:
        """Total activation bytes."""
        return (
            self.backbone_text
            + self.action_expert
            + self.vision_tower
            + self.action_head
        )

    def to_dict(self) -> dict[str, int]:
        """Return the breakdown plus the total as a dictionary."""
        return {**asdict(self), "total": self.total}


@dataclass(frozen=True)
class TrainingMemoryEstimate:
    """Resolved memory estimate for one training topology.

    Attributes:
        parameters: Parameter breakdown.
        activations: Activation breakdown.
        dtype_bytes: Bytes per parameter and activation element.
        optimizer_bytes_per_parameter: Optimizer state bytes per parameter.
        activation_checkpointing: Whether activations are recomputed.
        fsdp2_shard_degree: Parameter shard group size; 1 disables sharding.
    """

    parameters: ParameterBreakdown
    activations: ActivationBreakdown
    dtype_bytes: int
    optimizer_bytes_per_parameter: int
    activation_checkpointing: bool
    fsdp2_shard_degree: int

    @property
    def parameter_bytes(self) -> int:
        """Sharded bytes for the parameters."""
        return self.parameters.total * self.dtype_bytes // self.fsdp2_shard_degree

    @property
    def gradient_bytes(self) -> int:
        """Sharded bytes for the gradients."""
        return self.parameters.total * self.dtype_bytes // self.fsdp2_shard_degree

    @property
    def optimizer_bytes(self) -> int:
        """Sharded bytes for the optimizer state."""
        return (
            self.parameters.total
            * self.optimizer_bytes_per_parameter
            // self.fsdp2_shard_degree
        )

    @property
    def activation_bytes(self) -> int:
        """Unsharded activation bytes; activations are not FSDP2 sharded."""
        return self.activations.total

    @property
    def total_bytes(self) -> int:
        """Total bytes of one training step."""
        return (
            self.parameter_bytes
            + self.gradient_bytes
            + self.optimizer_bytes
            + self.activation_bytes
        )

    @property
    def total_gib(self) -> float:
        """Total memory in GiB."""
        return self.total_bytes / GIB

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the estimate."""
        return {
            "parameters": self.parameters.to_dict(),
            "activations": {
                name: value / GIB
                for name, value in self.activations.to_dict().items()
            },
            "dtype_bytes": self.dtype_bytes,
            "optimizer_bytes_per_parameter": self.optimizer_bytes_per_parameter,
            "activation_checkpointing": self.activation_checkpointing,
            "fsdp2_shard_degree": self.fsdp2_shard_degree,
            "parameter_gib": self.parameter_bytes / GIB,
            "gradient_gib": self.gradient_bytes / GIB,
            "optimizer_gib": self.optimizer_bytes / GIB,
            "activation_gib": self.activation_bytes / GIB,
            "total_gib": self.total_gib,
        }


def dtype_bytes(dtype: str) -> int:
    """Return the element size of a supported dtype name.

    Args:
        dtype: One of ``float32``, ``bfloat16`` or ``float16``.

    Returns:
        Bytes per element.

    Raises:
        ValueError: If the dtype is not supported.
    """
    try:
        return DTYPE_BYTES[dtype]
    except KeyError:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPE_BYTES)}."
        ) from None


def estimate_parameters(
    config: Any,
    *,
    num_layers: int,
    num_expert_layers: int,
    num_vision_layers: int,
) -> ParameterBreakdown:
    """Count the active training parameters of the configured module tree.

    Args:
        config: Merged :class:`LingbotVLAV2Config`.
        num_layers: Backbone text layer count.
        num_expert_layers: Action-expert layer count.
        num_vision_layers: Vision transformer block count.

    Returns:
        The parameter breakdown.

    Raises:
        ValueError: If a layer count is outside the configured range.
    """
    text = config.text_config
    vision = config.vision_config
    if not 1 <= num_layers <= text.num_hidden_layers:
        raise ValueError(
            f"num_layers must be in [1, {text.num_hidden_layers}], got "
            f"{num_layers}."
        )
    if not 1 <= num_expert_layers <= config.num_action_expert_layers:
        raise ValueError(
            "num_expert_layers must be in "
            f"[1, {config.num_action_expert_layers}], got {num_expert_layers}."
        )
    if not 1 <= num_vision_layers <= vision.depth:
        raise ValueError(
            f"num_vision_layers must be in [1, {vision.depth}], got "
            f"{num_vision_layers}."
        )

    embeddings = text.vocab_size * text.hidden_size
    backbone_text = (
        num_layers * _text_layer_parameters(text) + text.hidden_size
    )
    vision_tower = (
        _vision_patch_parameters(vision)
        + vision.num_position_embeddings * vision.hidden_size
        + num_vision_layers * _vision_block_parameters(vision)
    )
    return ParameterBreakdown(
        embeddings=embeddings,
        backbone_text=backbone_text,
        vision_tower=vision_tower,
        vision_projector=_vision_projector_parameters(vision),
        action_expert=(
            num_expert_layers * _expert_layer_parameters(config)
            + config.expert_hidden_size
        ),
        action_head=_action_head_parameters(config),
    )


def estimate_activations(
    config: Any,
    *,
    seq_len: int,
    num_layers: int,
    num_expert_layers: int,
    num_vision_layers: int,
    batch_size: int,
    dtype: str,
    activation_checkpointing: bool,
) -> ActivationBreakdown:
    """Estimate the activation bytes kept for the backward pass.

    The action expert runs over the suffix tokens (one state token plus the
    action chunk), while the backbone runs over the packed 2048-token row.
    Without activation checkpointing every layer keeps its intermediates; with
    it only the layer inputs are stored plus one recompute workspace.

    Args:
        config: Merged :class:`LingbotVLAV2Config`.
        seq_len: Packed backbone sequence length.
        num_layers: Backbone text layer count.
        num_expert_layers: Action-expert layer count.
        num_vision_layers: Vision transformer block count.
        batch_size: Micro-batch size.
        dtype: Activation dtype name.
        activation_checkpointing: Whether layers are recomputed.

    Returns:
        The activation breakdown.
    """
    text = config.text_config
    vision = config.vision_config
    element_bytes = dtype_bytes(dtype)
    suffix_len = 1 + config.chunk_size

    text_layer = _text_layer_activation_elements(
        seq_len=seq_len,
        text=text,
        batch_size=batch_size,
    ) * element_bytes
    expert_layer = _expert_layer_activation_elements(
        suffix_len=suffix_len,
        config=config,
        batch_size=batch_size,
    ) * element_bytes

    patches = _vision_patches(config.image_size, vision)
    vision_layer = (
        _vision_layer_activation_elements(
            patches=patches,
            vision=vision,
            batch_size=batch_size,
        )
        * element_bytes
    )
    if activation_checkpointing:
        # Keep only the stack inputs and one recompute workspace, which is
        # shared by the backbone and the action expert.
        text_activations = (
            num_layers * batch_size * seq_len * text.hidden_size * element_bytes
            + max(text_layer, expert_layer)
        )
        expert_activations = (
            num_expert_layers
            * batch_size
            * suffix_len
            * config.expert_hidden_size
            * element_bytes
        )
        vision_activations = (
            num_vision_layers
            * batch_size
            * patches
            * vision.hidden_size
            * element_bytes
            + vision_layer
        )
    else:
        text_activations = num_layers * text_layer
        expert_activations = num_expert_layers * expert_layer
        vision_activations = num_vision_layers * vision_layer

    return ActivationBreakdown(
        backbone_text=text_activations,
        action_expert=expert_activations,
        vision_tower=vision_activations,
        action_head=_action_head_activation_elements(
            config=config,
            suffix_len=suffix_len,
            batch_size=batch_size,
        )
        * element_bytes,
    )


def estimate_training_memory(
    config: Any,
    *,
    seq_len: int,
    num_layers: int,
    num_expert_layers: int,
    num_vision_layers: int,
    batch_size: int = 1,
    dtype: str = "float32",
    activation_checkpointing: bool = False,
    fsdp2_shard_degree: int = 1,
    optimizer_bytes_per_parameter: int = CPU_SMOKE_OPTIMIZER_BYTES_PER_PARAMETER,
) -> TrainingMemoryEstimate:
    """Estimate the full training-step memory for one topology.

    Args:
        config: Merged :class:`LingbotVLAV2Config`.
        seq_len: Packed backbone sequence length.
        num_layers: Backbone text layer count.
        num_expert_layers: Action-expert layer count.
        num_vision_layers: Vision transformer block count.
        batch_size: Micro-batch size.
        dtype: Parameter and activation dtype name.
        activation_checkpointing: Whether layers are recomputed.
        fsdp2_shard_degree: Parameter shard group size.
        optimizer_bytes_per_parameter: Optimizer state bytes per parameter.

    Returns:
        The resolved memory estimate.
    """
    if fsdp2_shard_degree < 1:
        raise ValueError(
            f"fsdp2_shard_degree must be positive, got {fsdp2_shard_degree}."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if optimizer_bytes_per_parameter < 0:
        raise ValueError(
            "optimizer_bytes_per_parameter must be non-negative, got "
            f"{optimizer_bytes_per_parameter}."
        )

    return TrainingMemoryEstimate(
        parameters=estimate_parameters(
            config,
            num_layers=num_layers,
            num_expert_layers=num_expert_layers,
            num_vision_layers=num_vision_layers,
        ),
        activations=estimate_activations(
            config,
            seq_len=seq_len,
            num_layers=num_layers,
            num_expert_layers=num_expert_layers,
            num_vision_layers=num_vision_layers,
            batch_size=batch_size,
            dtype=dtype,
            activation_checkpointing=activation_checkpointing,
        ),
        dtype_bytes=dtype_bytes(dtype),
        optimizer_bytes_per_parameter=optimizer_bytes_per_parameter,
        activation_checkpointing=activation_checkpointing,
        fsdp2_shard_degree=fsdp2_shard_degree,
    )


def _text_layer_parameters(text: Any) -> int:
    hidden = text.hidden_size
    query_out = text.num_attention_heads * text.head_dim
    key_value_out = text.num_key_value_heads * text.head_dim
    attention = hidden * query_out + 2 * hidden * key_value_out
    attention += query_out * hidden
    if text.attention_bias:
        attention += query_out + 2 * key_value_out + hidden
    mlp = 3 * hidden * text.intermediate_size
    # Input/post attention RMSNorm plus the query/key RMSNorm.
    norms = 2 * hidden + 2 * text.head_dim
    return attention + mlp + norms


def _vision_patch_parameters(vision: Any) -> int:
    patch_width = (
        vision.in_channels
        * vision.temporal_patch_size
        * vision.patch_size
        * vision.patch_size
    )
    return vision.hidden_size * patch_width + vision.hidden_size


def _vision_block_parameters(vision: Any) -> int:
    hidden = vision.hidden_size
    intermediate = vision.intermediate_size
    attention = 3 * hidden * hidden + 3 * hidden
    attention += hidden * hidden + hidden
    mlp = hidden * intermediate + intermediate
    mlp += intermediate * hidden + hidden
    norms = 4 * hidden
    return attention + mlp + norms


def _vision_projector_parameters(vision: Any) -> int:
    merged_width = vision.hidden_size * vision.spatial_merge_size**2
    merger = 2 * vision.hidden_size
    merger += merged_width * merged_width + merged_width
    merger += vision.out_hidden_size * merged_width + vision.out_hidden_size
    # Each deepstack merger normalizes the merged width and projects back to
    # the backbone hidden size.
    deepstack = 2 * merged_width
    deepstack += merged_width * merged_width + merged_width
    deepstack += vision.out_hidden_size * merged_width + vision.out_hidden_size
    return merger + len(vision.deepstack_visual_indexes) * deepstack


def _expert_layer_parameters(config: Any) -> int:
    hidden = config.expert_hidden_size
    text = config.text_config
    query_out = text.num_attention_heads * text.head_dim
    key_value_out = text.num_key_value_heads * text.head_dim
    attention = hidden * query_out + query_out
    attention += 2 * (hidden * key_value_out + key_value_out)
    attention += query_out * hidden

    # AdaLN time modulation: three hidden x hidden gates and four scalar
    # vectors (input weight, input beta bias, post weight, post gamma bias).
    norms = 3 * hidden * hidden + 4 * hidden

    moe = config.num_experts * hidden
    moe += 3 * config.num_experts * config.token_moe_intermediate_size * hidden
    moe += 3 * config.token_shared_intermediate_size * hidden
    if config.use_shared_expert_gate:
        moe += hidden + 1
    return attention + norms + moe


def _action_head_parameters(config: Any) -> int:
    hidden = config.expert_hidden_size
    state = config.max_state_dim
    action = config.max_action_dim
    return (
        hidden * state
        + hidden
        + hidden * action
        + hidden
        + action * hidden
        + action
        + hidden * 2 * hidden
        + hidden
        + hidden * hidden
        + hidden
    )


def _text_layer_activation_elements(
    *,
    seq_len: int,
    text: Any,
    batch_size: int,
) -> int:
    # Attention scores, residual-stream copies and the MLP gate/up tensors.
    attention = batch_size * text.num_attention_heads * seq_len * seq_len
    hidden_states = batch_size * seq_len * text.hidden_size * 4
    mlp = batch_size * seq_len * text.intermediate_size * 2
    return attention + hidden_states + mlp


def _expert_layer_activation_elements(
    *,
    suffix_len: int,
    config: Any,
    batch_size: int,
) -> int:
    hidden = config.expert_hidden_size
    attention = batch_size * config.text_config.num_attention_heads * suffix_len**2
    hidden_states = batch_size * suffix_len * hidden * 4
    routed = (
        batch_size
        * suffix_len
        * config.moe_top_k
        * config.token_moe_intermediate_size
        * 2
    )
    shared = batch_size * suffix_len * config.token_shared_intermediate_size * 2
    router = batch_size * suffix_len * config.num_experts * 2
    return attention + hidden_states + routed + shared + router


def _vision_patches(image_size: int, vision: Any) -> int:
    grid = image_size // vision.patch_size
    return grid * grid


def _vision_layer_activation_elements(
    *,
    patches: int,
    vision: Any,
    batch_size: int,
) -> int:
    hidden_states = batch_size * patches * vision.hidden_size * 4
    attention = batch_size * vision.num_heads * patches * patches
    return hidden_states + attention


def _action_head_activation_elements(
    *,
    config: Any,
    suffix_len: int,
    batch_size: int,
) -> int:
    suffix = batch_size * suffix_len * config.expert_hidden_size * 4
    velocity = batch_size * config.chunk_size * config.max_action_dim * 2
    time_mlp = batch_size * suffix_len * config.expert_hidden_size * 2
    return suffix + velocity + time_mlp


def format_gib(num_bytes: int) -> str:
    """Format a byte count as GiB with two decimals.

    Args:
        num_bytes: Byte count.

    Returns:
        The formatted string.
    """
    return f"{num_bytes / GIB:.2f}"


__all__ = [
    "ActivationBreakdown",
    "CPU_SMOKE_OPTIMIZER_BYTES_PER_PARAMETER",
    "DTYPE_BYTES",
    "GIB",
    "GPU_REFERENCE_OPTIMIZER_BYTES_PER_PARAMETER",
    "ParameterBreakdown",
    "TrainingMemoryEstimate",
    "dtype_bytes",
    "estimate_activations",
    "estimate_parameters",
    "estimate_training_memory",
    "format_gib",
]
