#!/usr/bin/env python3
"""Check the LingBot-VLA-V2 CPU memory budget.

The tool estimates the active parameters of the backbone, the token-MoE action
expert and the flow-matching action head, then adds the training-step
activations for a truncated CPU subset. The CPU preset is a single fp32
process with FSDP2 and activation checkpointing disabled; ``--device cuda``
resolves the GPU reference preset (bf16, FSDP2 shard degree 16, gradient
checkpointing) and reports per-rank bytes.

Only the local config fixtures are read; the 28 GB checkpoint is never
downloaded. Vocab logits are excluded from the activation estimate because the
first SFT version only backpropagates the flow-matching loss.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.memory_estimate import (  # noqa: E402
    CPU_SMOKE_OPTIMIZER_BYTES_PER_PARAMETER,
    GPU_REFERENCE_OPTIMIZER_BYTES_PER_PARAMETER,
    TrainingMemoryEstimate,
    estimate_training_memory,
    format_gib,
)
from torchturbo.models.lingbot_vla_v2_6b.parallel_plan import (  # noqa: E402
    CPU_SMOKE_DTYPE,
    CPU_SMOKE_FSDP2_SHARD_DEGREE,
    GPU_REFERENCE_ACTIVATION_CHECKPOINTING,
    GPU_REFERENCE_DTYPE,
    GPU_REFERENCE_FSDP2_SHARD_DEGREE,
    MAX_SEQ_LEN,
)

# The CPU acceptance path truncates the vision tower to one block, matching
# the other CPU smoke tools.
DEFAULT_VISION_LAYERS = 1
# Expected active parameter count of the full checkpoint module tree. The
# checkpoint file itself is larger because it also stores the deleted expert
# embedding.
MIN_FULL_PARAMETERS = 6_000_000_000
MAX_FULL_PARAMETERS = 6_500_000_000


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate LingBot-VLA-V2 training memory."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the checkpoint config.json or its directory.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        required=True,
        help="Packed training sequence length.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Truncated backbone and action-expert layer count.",
    )
    parser.add_argument(
        "--vision-layers",
        type=int,
        default=None,
        help=(
            "Vision block count; defaults to one block on cpu and to the full "
            "depth on cuda."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Preset device; cuda resolves the GPU reference topology.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Micro-batch size of the activation estimate.",
    )
    parser.add_argument(
        "--budget-gb",
        type=float,
        default=16.0,
        help="Memory budget in GiB.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert the estimate instead of only printing it.",
    )
    return parser.parse_args(argv)


def _preset(device: str) -> dict[str, object]:
    if device == "cpu":
        return {
            "name": "cpu-smoke",
            "dtype": CPU_SMOKE_DTYPE,
            "fsdp2_shard_degree": CPU_SMOKE_FSDP2_SHARD_DEGREE,
            "activation_checkpointing": False,
            "optimizer_bytes_per_parameter": (
                CPU_SMOKE_OPTIMIZER_BYTES_PER_PARAMETER
            ),
        }
    return {
        "name": "gpu-reference",
        "dtype": GPU_REFERENCE_DTYPE,
        "fsdp2_shard_degree": GPU_REFERENCE_FSDP2_SHARD_DEGREE,
        "activation_checkpointing": GPU_REFERENCE_ACTIVATION_CHECKPOINTING,
        "optimizer_bytes_per_parameter": (
            GPU_REFERENCE_OPTIMIZER_BYTES_PER_PARAMETER
        ),
    }


def _estimate(
    config,
    *,
    seq_len: int,
    num_layers: int,
    num_expert_layers: int,
    num_vision_layers: int,
    batch_size: int,
    preset: dict[str, object],
) -> TrainingMemoryEstimate:
    return estimate_training_memory(
        config,
        seq_len=seq_len,
        num_layers=num_layers,
        num_expert_layers=num_expert_layers,
        num_vision_layers=num_vision_layers,
        batch_size=batch_size,
        dtype=str(preset["dtype"]),
        activation_checkpointing=bool(preset["activation_checkpointing"]),
        fsdp2_shard_degree=int(preset["fsdp2_shard_degree"]),
        optimizer_bytes_per_parameter=int(preset["optimizer_bytes_per_parameter"]),
    )


def _run_checks(
    *,
    estimate: TrainingMemoryEstimate,
    full_estimate: TrainingMemoryEstimate,
    seq_len: int,
    layers: int,
    vision_layers: int,
    full_layers: int,
    full_vision_layers: int,
    batch_size: int,
    device: str,
    budget_gb: float,
) -> list[str]:
    """Return the failed check messages; an empty list means pass."""
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    check(seq_len == MAX_SEQ_LEN, f"--seq-len must be {MAX_SEQ_LEN}, got {seq_len}")
    check(budget_gb > 0, f"--budget-gb must be positive, got {budget_gb}")
    check(batch_size >= 1, f"--batch-size must be positive, got {batch_size}")
    check(layers >= 1, f"--layers must be positive, got {layers}")
    check(vision_layers >= 1, f"--vision-layers must be positive, got {vision_layers}")

    parameters = estimate.parameters
    for name in (
        "embeddings",
        "backbone_text",
        "vision_tower",
        "vision_projector",
        "action_expert",
        "action_head",
    ):
        check(
            getattr(parameters, name) > 0,
            f"parameter component {name!r} must be counted",
        )

    full = full_estimate.parameters
    check(
        full.backbone_text > 3_000_000_000,
        f"full backbone parameters look too small: {full.backbone_text}",
    )
    check(
        full.action_expert > 1_500_000_000,
        f"full action-expert parameters look too small: {full.action_expert}",
    )
    check(
        full.vision_tower > 300_000_000,
        f"full vision parameters look too small: {full.vision_tower}",
    )
    check(
        full.action_head > 1_000_000,
        f"full action-head parameters look too small: {full.action_head}",
    )
    check(
        MIN_FULL_PARAMETERS <= full.total <= MAX_FULL_PARAMETERS,
        "full checkpoint parameter count is outside the expected "
        f"[{MIN_FULL_PARAMETERS}, {MAX_FULL_PARAMETERS}] band: {full.total}",
    )
    if layers < full_layers or vision_layers < full_vision_layers:
        check(
            parameters.total < full.total,
            "truncated parameter count must be smaller than the full count",
        )

    check(estimate.activations.total > 0, "activation estimate must be positive")
    check(
        estimate.activations.backbone_text > 0,
        "backbone activation estimate must be positive",
    )

    if device == "cpu":
        check(
            estimate.dtype_bytes == 4,
            f"CPU preset must use fp32 (4 bytes), got {estimate.dtype_bytes}",
        )
        check(
            estimate.fsdp2_shard_degree == 1,
            "CPU preset must not shard with FSDP2, got "
            f"{estimate.fsdp2_shard_degree}",
        )
        check(
            estimate.optimizer_bytes_per_parameter == 0,
            "CPU preset only constructs the optimizer and keeps no state",
        )
        check(
            not estimate.activation_checkpointing,
            "CPU preset runs without activation checkpointing",
        )
    else:
        check(
            estimate.dtype_bytes == 2,
            f"GPU reference must use bf16 (2 bytes), got {estimate.dtype_bytes}",
        )
        check(
            estimate.fsdp2_shard_degree == GPU_REFERENCE_FSDP2_SHARD_DEGREE,
            "GPU reference must shard 16 ways, got "
            f"{estimate.fsdp2_shard_degree}",
        )
        check(
            estimate.optimizer_bytes_per_parameter > 0,
            "GPU reference keeps AdamW state",
        )
        check(
            estimate.activation_checkpointing,
            "GPU reference enables gradient checkpointing",
        )

    budget_bytes = int(budget_gb * 1024**3)
    check(
        estimate.total_bytes <= budget_bytes,
        f"estimate {format_gib(estimate.total_bytes)} GiB exceeds the "
        f"{budget_gb:.2f} GiB budget",
    )
    return failures


def main(argv: list[str] | None = None) -> int:
    """Run the memory estimate and return a process exit code."""
    args = _parse_args(argv)
    if args.seq_len < 1:
        raise SystemExit(f"FAIL: --seq-len must be positive, got {args.seq_len}")

    full_config = load_vla_config(
        args.config,
        dtype=CPU_SMOKE_DTYPE,
        attn_implementation="eager",
    )
    num_layers = (
        full_config.text_config.num_hidden_layers
        if args.layers is None
        else args.layers
    )
    num_vision_layers = (
        DEFAULT_VISION_LAYERS
        if args.device == "cpu"
        else full_config.vision_config.depth
    )
    if args.vision_layers is not None:
        num_vision_layers = args.vision_layers
    if num_vision_layers > full_config.vision_config.depth:
        raise SystemExit(
            "FAIL: --vision-layers exceeds the vision depth "
            f"{full_config.vision_config.depth}"
        )
    if num_layers > full_config.text_config.num_hidden_layers:
        raise SystemExit(
            "FAIL: --layers exceeds the backbone depth "
            f"{full_config.text_config.num_hidden_layers}"
        )

    config = load_vla_config(
        args.config,
        num_layers=num_layers,
        num_vision_layers=num_vision_layers,
        dtype=CPU_SMOKE_DTYPE,
        attn_implementation="eager",
    )
    preset = _preset(args.device)
    estimate = _estimate(
        config,
        seq_len=args.seq_len,
        num_layers=num_layers,
        num_expert_layers=num_layers,
        num_vision_layers=num_vision_layers,
        batch_size=args.batch_size,
        preset=preset,
    )
    full_estimate = _estimate(
        full_config,
        seq_len=args.seq_len,
        num_layers=full_config.text_config.num_hidden_layers,
        num_expert_layers=full_config.num_action_expert_layers,
        num_vision_layers=full_config.vision_config.depth,
        batch_size=args.batch_size,
        preset=preset,
    )

    parameters = estimate.parameters
    activations = estimate.activations
    print(f"config={Path(args.config)}")
    print(
        f"seq_len={args.seq_len} device={args.device} batch_size={args.batch_size} "
        f"layers={num_layers} expert_layers={num_layers} "
        f"vision_layers={num_vision_layers}"
    )
    print(
        f"preset={preset['name']} dtype={estimate.dtype_bytes}B/param "
        f"fsdp2_shard_degree={estimate.fsdp2_shard_degree} "
        f"activation_checkpointing={estimate.activation_checkpointing} "
        f"optimizer_state={estimate.optimizer_bytes_per_parameter}B/param"
    )
    print(
        "params: "
        f"embeddings={parameters.embeddings / 1e6:.1f}M "
        f"backbone={parameters.backbone_text / 1e6:.1f}M "
        f"vision={parameters.vision_tower / 1e6:.1f}M "
        f"projector={parameters.vision_projector / 1e6:.1f}M "
        f"action_expert={parameters.action_expert / 1e6:.1f}M "
        f"action_head={parameters.action_head / 1e6:.1f}M"
    )
    print(
        f"active_params={parameters.total} "
        f"full_checkpoint_params={full_estimate.parameters.total}"
    )
    print(
        "memory_gib: "
        f"params={format_gib(estimate.parameter_bytes)} "
        f"grads={format_gib(estimate.gradient_bytes)} "
        f"optimizer={format_gib(estimate.optimizer_bytes)} "
        f"activations={format_gib(estimate.activation_bytes)} "
        f"total={format_gib(estimate.total_bytes)}"
    )
    print(
        "activations_gib: "
        f"backbone={format_gib(activations.backbone_text)} "
        f"action_expert={format_gib(activations.action_expert)} "
        f"vision={format_gib(activations.vision_tower)} "
        f"action_head={format_gib(activations.action_head)}"
    )
    budget_bytes = int(args.budget_gb * 1024**3)
    print(
        f"budget_gib={args.budget_gb:.2f} "
        f"headroom_gib={format_gib(max(budget_bytes - estimate.total_bytes, 0))}"
    )

    if not args.check:
        print("estimate resolved; rerun with --check to enforce the budget")
        return 0

    failures = _run_checks(
        estimate=estimate,
        full_estimate=full_estimate,
        seq_len=args.seq_len,
        layers=num_layers,
        vision_layers=num_vision_layers,
        full_layers=full_config.text_config.num_hidden_layers,
        full_vision_layers=full_config.vision_config.depth,
        batch_size=args.batch_size,
        device=args.device,
        budget_gb=args.budget_gb,
    )
    if failures:
        for message in failures:
            print(f"FAIL: {message}")
        return 1

    print(
        f"PASS: {args.device} training estimate fits the "
        f"{args.budget_gb:.2f} GiB budget"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
