"""Default parallelism policy for LingBot-VLA-V2 6B.

The VLA workload is short-sequence: ``max_seq_len=2048`` and
``tokenizer_max_length=75``. Sequence parallelism pays a per-layer collective
that a 2048-token batch cannot amortize, so Ulysses and context parallelism
stay disabled at every verified level (see
``docs/runs/lingbot_vla_v2_6b/short_sequence_sp.md``).

The GPU reference topology shards the model 16 ways with FSDP2, keeps bf16
weights and gradients, enables gradient checkpointing and ``torch.compile``.
The CPU acceptance path is a single fp32 process with compile disabled and
FSDP2 not engaged; both presets go through :func:`build_parallel_policy` so a
tool or a test cannot drift from the engine default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ...parallel import FSDPParallelPlan, FSDPPlanSpec
from .contract import BACKBONE_TEXT, EXPERT, VISION_TOWER

# Sequence-length envelope from the official training stack. The tokenizer
# length is pinned by the adaptation brief; the official YAML stores 72, and
# both values are far below the threshold where sequence parallelism wins.
MAX_SEQ_LEN = 2048
TOKENIZER_MAX_LENGTH = 75

# Below this token count the Ulysses all-to-all and CP halo exchanges cost
# more than the activation memory they save. The checkpoint is 6.3B params
# with a 2048-token ceiling, so no verified level reaches it.
SEQUENCE_PARALLEL_MIN_TOKENS = 8192

DEFAULT_EP_SIZE = 1

# GPU cluster reference from the requirement: FSDP2 shard degree 16, bf16,
# gradient checkpointing and torch.compile. The CPU smoke preset below is the
# documented downgrade of these values.
GPU_REFERENCE_FSDP2_SHARD_DEGREE = 16
GPU_REFERENCE_DTYPE = "bfloat16"
GPU_REFERENCE_ACTIVATION_CHECKPOINTING = True
GPU_REFERENCE_USE_COMPILE = True

CPU_SMOKE_FSDP2_SHARD_DEGREE = 1
CPU_SMOKE_DTYPE = "float32"
CPU_SMOKE_ACTIVATION_CHECKPOINTING = False
CPU_SMOKE_USE_COMPILE = False
CPU_SMOKE_WORLD_SIZE = 1

# Placement reserved for the token-MoE action expert. The fused expert tensors
# are split on the expert axis over the expert mesh dimension once EP > 1
# lands; the default plan does not install it because the first adaptation
# keeps EP=1.
FUSED_EXPERT_EP_PATTERN = f"{EXPERT}.layers.*.mlp.experts"


@dataclass(frozen=True)
class ParallelPolicy:
    """Resolved training topology and precision policy for one run.

    Attributes:
        name: Preset name, ``cpu-smoke`` or ``gpu-reference``.
        world_size: Number of training processes.
        fsdp2_shard_degree: Parameter shard group size; 1 means FSDP2 off.
        ep_size: Expert-parallel size; the first adaptation fixes it at 1.
        sp_size: Sequence-parallel size; fixed at 1 by the short workload.
        dtype: Activation and parameter dtype of the preset.
        activation_checkpointing: Whether layer activations are recomputed.
        use_compile: Whether the training step is compiled.
    """

    name: str
    world_size: int
    fsdp2_shard_degree: int
    ep_size: int
    sp_size: int
    dtype: str
    activation_checkpointing: bool
    use_compile: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the policy."""
        return asdict(self)


def sequence_parallel_is_applicable(seq_len: int) -> bool:
    """Return whether a sequence length justifies Ulysses or context parallelism.

    Args:
        seq_len: Number of tokens per sequence, including media tokens.

    Returns:
        True when the sequence is long enough for activation memory to
        dominate the collective cost.
    """
    return seq_len >= SEQUENCE_PARALLEL_MIN_TOKENS


def build_parallel_policy(
    world_size: int,
    ep_size: int = DEFAULT_EP_SIZE,
) -> ParallelPolicy:
    """Resolve the preset for a world size.

    A single process runs the CPU smoke preset: fp32, no FSDP2, no compile and
    no activation checkpointing. Any larger world size is treated as the GPU
    reference, which shards up to 16 ways and enables the bf16 training path.

    Args:
        world_size: Number of training processes.
        ep_size: Expert-parallel size. Must divide the world size.

    Returns:
        The resolved policy.

    Raises:
        ValueError: If ``world_size`` is not positive or ``ep_size`` does not
            divide it.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if ep_size < 1 or world_size % ep_size:
        raise ValueError(
            f"ep_size must be a positive divisor of world_size, got ep_size="
            f"{ep_size} and world_size={world_size}."
        )

    if world_size == CPU_SMOKE_WORLD_SIZE:
        return ParallelPolicy(
            name="cpu-smoke",
            world_size=world_size,
            fsdp2_shard_degree=CPU_SMOKE_FSDP2_SHARD_DEGREE,
            ep_size=ep_size,
            sp_size=1,
            dtype=CPU_SMOKE_DTYPE,
            activation_checkpointing=CPU_SMOKE_ACTIVATION_CHECKPOINTING,
            use_compile=CPU_SMOKE_USE_COMPILE,
        )

    return ParallelPolicy(
        name="gpu-reference",
        world_size=world_size,
        fsdp2_shard_degree=min(world_size, GPU_REFERENCE_FSDP2_SHARD_DEGREE),
        ep_size=ep_size,
        sp_size=1,
        dtype=GPU_REFERENCE_DTYPE,
        activation_checkpointing=GPU_REFERENCE_ACTIVATION_CHECKPOINTING,
        use_compile=GPU_REFERENCE_USE_COMPILE,
    )


def get_parallel_plan(
    *,
    ep_size: int = DEFAULT_EP_SIZE,
    sp_size: int = 1,
    activation_checkpoint: bool = True,
) -> FSDPParallelPlan:
    """Build the FSDP2 plan for the checkpoint module tree.

    Args:
        ep_size: Expert-parallel size; only 1 is supported until the fused
            expert split is implemented.
        sp_size: Sequence-parallel size; only 1 is supported for this
            short-sequence workload.
        activation_checkpoint: Whether to recompute layer activations.

    Returns:
        The plan keyed by checkpoint module path.

    Raises:
        ValueError: If ``ep_size`` or ``sp_size`` is not 1.
    """
    if ep_size != DEFAULT_EP_SIZE:
        raise ValueError(
            "LingBot-VLA-V2 keeps EP=1 for the first adaptation; the fused "
            f"expert split is reserved, got ep_size={ep_size}."
        )
    if sp_size != 1:
        raise ValueError(
            "LingBot-VLA-V2 uses max_seq_len=2048, so Ulysses/CP is not "
            f"enabled; got sp_size={sp_size}."
        )

    return FSDPParallelPlan(
        plan={
            f"{BACKBONE_TEXT}.layers.*": FSDPPlanSpec(
                activation_checkpoint=activation_checkpoint,
            ),
            f"{VISION_TOWER}.blocks.*": FSDPPlanSpec(
                activation_checkpoint=activation_checkpoint,
            ),
            # The action expert is the 36-layer token-MoE stack. It is built by
            # the custom-MoE task; the pattern applies as soon as the modules
            # exist.
            f"{EXPERT}.layers.*": FSDPPlanSpec(
                activation_checkpoint=activation_checkpoint,
            ),
            VISION_TOWER: FSDPPlanSpec(standalone_world_shard=True),
            f"{BACKBONE_TEXT}.embed_tokens": FSDPPlanSpec(
                standalone_world_shard=True,
            ),
        },
        sp_size=1,
        ep_size=1,
    )


__all__ = [
    "CPU_SMOKE_DTYPE",
    "CPU_SMOKE_FSDP2_SHARD_DEGREE",
    "CPU_SMOKE_WORLD_SIZE",
    "DEFAULT_EP_SIZE",
    "FUSED_EXPERT_EP_PATTERN",
    "GPU_REFERENCE_ACTIVATION_CHECKPOINTING",
    "GPU_REFERENCE_DTYPE",
    "GPU_REFERENCE_FSDP2_SHARD_DEGREE",
    "GPU_REFERENCE_USE_COMPILE",
    "MAX_SEQ_LEN",
    "ParallelPolicy",
    "SEQUENCE_PARALLEL_MIN_TOKENS",
    "TOKENIZER_MAX_LENGTH",
    "build_parallel_policy",
    "get_parallel_plan",
    "sequence_parallel_is_applicable",
]
