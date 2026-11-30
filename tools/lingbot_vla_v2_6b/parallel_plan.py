#!/usr/bin/env python3
"""Resolve and check the LingBot-VLA-V2 parallel policy.

The workload is a 2048-token VLA batch, so the tool asserts that sequence
parallelism (Ulysses/CP) stays off, expert parallelism stays at 1, and the GPU
reference topology is FSDP2 shard degree 16 with bf16, gradient checkpointing
and ``torch.compile``. A single process resolves the CPU smoke preset: fp32,
no FSDP2 and no compile.

The tool reads only the local config fixtures; the 28 GB checkpoint is never
downloaded. ``--layers`` truncates the backbone and the action expert so the
checks run on the same 2-layer subset as the CPU acceptance path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.engine.utils import match_fqn  # noqa: E402
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.contract import (  # noqa: E402
    BACKBONE_TEXT,
    EXPERT,
    VISION_TOWER,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (  # noqa: E402
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.parallel_plan import (  # noqa: E402
    CPU_SMOKE_DTYPE,
    CPU_SMOKE_FSDP2_SHARD_DEGREE,
    CPU_SMOKE_WORLD_SIZE,
    DEFAULT_EP_SIZE,
    FUSED_EXPERT_EP_PATTERN,
    GPU_REFERENCE_ACTIVATION_CHECKPOINTING,
    GPU_REFERENCE_DTYPE,
    GPU_REFERENCE_FSDP2_SHARD_DEGREE,
    GPU_REFERENCE_USE_COMPILE,
    MAX_SEQ_LEN,
    SEQUENCE_PARALLEL_MIN_TOKENS,
    TOKENIZER_MAX_LENGTH,
    build_parallel_policy,
    sequence_parallel_is_applicable,
)

VISION_LAYERS = 1
EXPECTED_POLICY_FIELDS = (
    "name",
    "world_size",
    "fsdp2_shard_degree",
    "ep_size",
    "sp_size",
    "dtype",
    "activation_checkpointing",
    "use_compile",
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve the LingBot-VLA-V2 FSDP2 parallel policy."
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
        help="Training sequence length, including media tokens.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=2,
        help="Truncated backbone and action-expert layer count.",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Number of training processes.",
    )
    parser.add_argument(
        "--ep",
        type=int,
        default=DEFAULT_EP_SIZE,
        help="Expert-parallel size.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert the policy instead of only printing it.",
    )
    return parser.parse_args(argv)


def _synthetic_module_fqns(layers: int, vision_layers: int) -> tuple[str, ...]:
    """Return the checkpoint module names the plan patterns must resolve to."""
    fqns = [
        VISION_TOWER,
        f"{BACKBONE_TEXT}.embed_tokens",
    ]
    for index in range(layers):
        fqns.append(f"{BACKBONE_TEXT}.layers.{index}")
        fqns.append(f"{EXPERT}.layers.{index}")
    for index in range(vision_layers):
        fqns.append(f"{VISION_TOWER}.blocks.{index}")
    return tuple(fqns)


def _run_checks(
    *,
    config,
    seq_len: int,
    layers: int,
    world_size: int,
    ep_size: int,
    policy,
    plan,
) -> list[str]:
    """Return the list of failed check messages; an empty list means pass."""
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    if seq_len != MAX_SEQ_LEN:
        failures.append(
            f"--seq-len must be {MAX_SEQ_LEN} for this checkpoint, got {seq_len}"
        )
    if config.text_config.num_hidden_layers != layers:
        failures.append(
            "config truncation does not match --layers: "
            f"{config.text_config.num_hidden_layers} != {layers}"
        )
    if config.vision_config.depth != VISION_LAYERS:
        failures.append(
            "config vision truncation does not match the CPU preset: "
            f"{config.vision_config.depth} != {VISION_LAYERS}"
        )

    check(
        not sequence_parallel_is_applicable(seq_len),
        f"seq_len {seq_len} is >= {SEQUENCE_PARALLEL_MIN_TOKENS}; Ulysses/CP "
        "would need a separate long-sequence plan",
    )
    check(policy.sp_size == 1, f"policy.sp_size must be 1, got {policy.sp_size}")
    check(
        plan.sp_size == 1,
        f"parallel plan sp_size must be 1, got {plan.sp_size}",
    )
    check(
        TOKENIZER_MAX_LENGTH < SEQUENCE_PARALLEL_MIN_TOKENS,
        "tokenizer_max_length must stay below the SP threshold",
    )
    check(
        policy.ep_size == ep_size == 1,
        f"EP must stay at 1 for the first adaptation, got policy={policy.ep_size} "
        f"and cli={ep_size}",
    )
    check(plan.ep_size == 1, f"parallel plan ep_size must be 1, got {plan.ep_size}")

    cpu_policy = build_parallel_policy(CPU_SMOKE_WORLD_SIZE)
    check(
        cpu_policy.dtype == CPU_SMOKE_DTYPE,
        f"CPU preset dtype must be {CPU_SMOKE_DTYPE}, got {cpu_policy.dtype}",
    )
    check(
        cpu_policy.fsdp2_shard_degree == CPU_SMOKE_FSDP2_SHARD_DEGREE,
        "CPU preset must not shard with FSDP2, got shard degree "
        f"{cpu_policy.fsdp2_shard_degree}",
    )
    check(
        not cpu_policy.use_compile,
        "CPU preset must disable torch.compile",
    )

    gpu_policy = build_parallel_policy(GPU_REFERENCE_FSDP2_SHARD_DEGREE)
    check(
        gpu_policy.fsdp2_shard_degree == GPU_REFERENCE_FSDP2_SHARD_DEGREE,
        "GPU reference must shard 16 ways, got "
        f"{gpu_policy.fsdp2_shard_degree}",
    )
    check(
        gpu_policy.dtype == GPU_REFERENCE_DTYPE,
        f"GPU reference dtype must be {GPU_REFERENCE_DTYPE}, got "
        f"{gpu_policy.dtype}",
    )
    check(
        gpu_policy.activation_checkpointing
        is GPU_REFERENCE_ACTIVATION_CHECKPOINTING,
        "GPU reference must enable gradient checkpointing",
    )
    check(
        gpu_policy.use_compile is GPU_REFERENCE_USE_COMPILE,
        "GPU reference must enable torch.compile",
    )

    if world_size == CPU_SMOKE_WORLD_SIZE:
        check(
            policy.dtype == CPU_SMOKE_DTYPE,
            f"single-process policy dtype must be {CPU_SMOKE_DTYPE}, got "
            f"{policy.dtype}",
        )

    module_fqns = _synthetic_module_fqns(layers, VISION_LAYERS)
    for pattern in plan.plan:
        check(
            any(match_fqn(pattern, fqn) for fqn in module_fqns),
            f"parallel plan pattern {pattern!r} matches no checkpoint module",
        )

    backbone_pattern = f"{BACKBONE_TEXT}.layers.*"
    expert_pattern = f"{EXPERT}.layers.*"
    check(
        backbone_pattern in plan.plan
        and plan.plan[backbone_pattern].activation_checkpoint,
        "backbone text layers must request activation checkpointing",
    )
    check(
        expert_pattern in plan.plan
        and plan.plan[expert_pattern].activation_checkpoint,
        "action-expert layers must request activation checkpointing",
    )
    check(
        FUSED_EXPERT_EP_PATTERN not in plan.plan,
        "the fused expert EP split must stay reserved while EP=1",
    )

    check(
        set(policy.to_dict()) == set(EXPECTED_POLICY_FIELDS),
        "policy fields drifted from the documented schema",
    )
    return failures


def _model_plan():
    """Return the plan the engine resolves for the registered model class."""
    return TurboLingbotVLAV2ForConditionalGeneration.get_default_parallel_plan()


def main(argv: list[str] | None = None) -> int:
    """Run the policy check and return a process exit code."""
    args = _parse_args(argv)
    if args.world_size < 1:
        raise SystemExit(f"FAIL: --world-size must be positive, got {args.world_size}")
    if args.ep < 1:
        raise SystemExit(f"FAIL: --ep must be positive, got {args.ep}")

    config = load_vla_config(
        args.config,
        num_layers=args.layers,
        num_vision_layers=VISION_LAYERS,
        dtype=CPU_SMOKE_DTYPE,
        attn_implementation="eager",
    )
    policy = build_parallel_policy(args.world_size, args.ep)
    plan = _model_plan()

    print(f"config={Path(args.config)}")
    print(
        f"seq_len={args.seq_len} tokenizer_max_length={TOKENIZER_MAX_LENGTH} "
        f"layers={args.layers} vision_layers={VISION_LAYERS}"
    )
    print(f"preset={policy.name} world_size={policy.world_size} ep={policy.ep_size}")
    print(f"sp_size={plan.sp_size} ulysses_cp=disabled")
    print(
        f"dtype={policy.dtype} fsdp2_shard_degree={policy.fsdp2_shard_degree} "
        f"activation_checkpointing={policy.activation_checkpointing} "
        f"use_compile={policy.use_compile}"
    )
    print(
        "gpu_reference: "
        f"fsdp2_shard_degree={GPU_REFERENCE_FSDP2_SHARD_DEGREE} "
        f"dtype={GPU_REFERENCE_DTYPE} "
        f"activation_checkpointing={GPU_REFERENCE_ACTIVATION_CHECKPOINTING} "
        f"use_compile={GPU_REFERENCE_USE_COMPILE}"
    )
    for pattern, spec in plan.plan.items():
        print(
            f"plan: {pattern} activation_checkpoint={spec.activation_checkpoint} "
            f"standalone_world_shard={spec.standalone_world_shard}"
        )

    if not args.check:
        print("plan resolved; rerun with --check to enforce the policy")
        return 0

    failures = _run_checks(
        config=config,
        seq_len=args.seq_len,
        layers=args.layers,
        world_size=args.world_size,
        ep_size=args.ep,
        policy=policy,
        plan=plan,
    )
    if failures:
        for message in failures:
            print(f"FAIL: {message}")
        return 1

    print("PASS: short-sequence policy keeps Ulysses/CP off with EP=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
