#!/usr/bin/env python3
"""Step-time benchmark for the LingBot-VLA-V2 6B GPU topology.

The benchmark builds the model from the local checkpoint config (random
weights, the 28 GB checkpoint is never downloaded), shards the transformer
layers with FSDP2, and times full training steps on a synthetic 2048-token
VLA batch. Precision, activation checkpointing, ``torch.compile`` and the
shard degree come from ``configs/perf/lingbot_vla_v2_6b_gpu.yaml`` and can be
overridden on the command line by the search driver.

Scope notes:

* Only the transformer layers are FSDP2 units. The tied input/output
  embedding and the flow-matching projections stay replicated: sharding a
  tied embedding would expose a sharded parameter to the vocabulary matmul
  outside the FSDP unit's forward hook.
* The token-MoE action expert stack is not instantiated by the adapter yet,
  so the measured step covers the Qwen3-VL backbone and the flow-matching
  action head. The report records that limit.
* Sequence parallelism is not applicable at 2048 tokens and expert
  parallelism stays at 1 for the first adaptation.

The script runs under ``torchrun`` on one node with one process per rank.
A shard degree below the world size builds a hybrid sharded data parallel
``(replicate, shard)`` mesh, so a search over shard degrees runs on the same
number of devices:

    torchrun --nproc_per_node=16 tools/lingbot_vla_v2_6b/bench.py \
        --report reports/perf/lingbot_vla_v2_6b.json ...

After the timed steps the harness runs a short ``torch.profiler`` window
and reports the collective share of device time, the achieved TFLOP/s and the
MFU. Profiling is on by default; ``--no-profile`` skips it. The chrome trace of
rank 0 is written next to the report.

``--dry-run`` resolves and validates the run on a laptop CPU without building
the model, which is how the shell entry point checks its flags.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import socket
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor

# The dry run prints machine-readable JSON on stdout. The package
# auto-discovery warning for unrelated models would corrupt it, so
# logging is muted before torchturbo is imported.
logging.disable(logging.WARNING)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    LingbotVLAV2Config,
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (  # noqa: E402
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.perf_config import (  # noqa: E402
    PerfPlan,
    load_perf_plan,
)
from torchturbo.models.lingbot_vla_v2_6b.perf_metrics import (  # noqa: E402
    OVERLAP_NOTE,
    compute_mfu,
    lookup_peak_tflops,
    summarize_device_times,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_loss import (  # noqa: E402
    LingbotVLAV2SFTLoss,
)

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
DEFAULT_LEARNING_RATE = 1e-4
REPORT_SCHEMA_VERSION = 1


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark one LingBot-VLA-V2 GPU training topology."
    )
    parser.add_argument(
        "--topology-config",
        default="configs/perf/lingbot_vla_v2_6b_gpu.yaml",
        help="Path to the GPU performance profile YAML.",
    )
    parser.add_argument(
        "--report", required=True, help="Path of the JSON benchmark report."
    )
    parser.add_argument(
        "--seq-len", type=int, default=None, help="Tokens per sample."
    )
    parser.add_argument(
        "--fsdp-shard",
        type=int,
        default=None,
        help="FSDP2 shard degree; also the number of launched processes.",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="Number of processes. Defaults to the shard degree.",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPES),
        default=None,
        help="Training dtype. Defaults to the profile value.",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Recompute layer activations. Off unless this flag is set.",
    )
    parser.add_argument(
        "--use-compile",
        action="store_true",
        help="Compile the training step. Off unless this flag is set.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Truncate the backbone text stack; defaults to the profile.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Samples per step."
    )
    parser.add_argument(
        "--warmup-steps", type=int, default=None, help="Unmeasured warmup steps."
    )
    parser.add_argument(
        "--measure-steps", type=int, default=None, help="Measured steps."
    )
    parser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Profile a short window after the timed steps (default: on).",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=2,
        help="Steps captured by the profiler window.",
    )
    parser.add_argument(
        "--trace",
        default=None,
        help="Chrome trace path. Defaults to <report stem>.trace.json.",
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Dense bf16 peak per device in TFLOPS; overrides the device table.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device. The GPU profile expects cuda.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Weight/batch seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and validate the run without building the model.",
    )
    return parser.parse_args(argv)


def _fail(message: str, code: int = 2) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return code


def _apply_cli_overrides(
    plan: PerfPlan, args: argparse.Namespace
) -> PerfPlan:
    """Overlay the CLI switches on the loaded profile.

    Args:
        plan: Profile read from ``--topology-config``.
        args: Parsed command-line arguments.

    Returns:
        A plan whose single-run topology and workload reflect the flags.

    Raises:
        ValueError: If the overridden plan is invalid.
    """
    dtype = args.dtype or plan.workload.dtype
    fsdp_shard = args.fsdp_shard or plan.topology.fsdp2_shard_degree
    world_size = args.world_size or fsdp_shard
    seq_len = (
        args.seq_len if args.seq_len is not None else plan.workload.seq_len
    )
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else plan.model.batch_size
    )
    num_layers = (
        args.layers if args.layers is not None else plan.model.num_layers
    )

    overridden = replace(
        plan,
        model=replace(plan.model, batch_size=batch_size, num_layers=num_layers),
        workload=replace(
            plan.workload,
            seq_len=seq_len,
            dtype=dtype,
            activation_checkpointing=args.grad_checkpoint,
            use_compile=args.use_compile,
        ),
        topology=replace(
            plan.topology,
            world_size=world_size,
            fsdp2_shard_degree=fsdp_shard,
            ep_size=1,
            sp_size=1,
        ),
    )
    overridden.validate_workload_topology()
    return overridden


def _resolve_steps(
    args: argparse.Namespace, plan: PerfPlan
) -> tuple[int, int]:
    warmup_steps = 3 if args.warmup_steps is None else args.warmup_steps
    measure_steps = 10 if args.measure_steps is None else args.measure_steps
    if warmup_steps < 0:
        raise ValueError(f"warmup steps must be non-negative, got {warmup_steps}")
    if measure_steps < 1:
        raise ValueError(f"measure steps must be positive, got {measure_steps}")
    if args.profile and args.profile_steps < 1:
        raise ValueError(
            f"profile steps must be positive, got {args.profile_steps}"
        )
    if args.peak_tflops is not None and args.peak_tflops <= 0:
        raise ValueError(
            f"peak TFLOPS must be positive, got {args.peak_tflops}"
        )
    return warmup_steps, measure_steps


def _resolve_device(name: str) -> torch.device:
    """Resolve the requested device, rejecting an unavailable CUDA target."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA is not available; the GPU benchmark needs a CUDA device "
                "(pass --device cpu only for a reduced local run)"
            )
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolution_payload(
    plan: PerfPlan,
    *,
    warmup_steps: int,
    measure_steps: int,
    profile: bool,
    profile_steps: int,
    peak_tflops: float | None,
    report: str,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "status": "dry-run",
        "model": asdict(plan.model),
        "workload": asdict(plan.workload),
        "topology": asdict(plan.topology),
        "benchmark": {
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
        },
        "profiling": {
            "enabled": profile,
            "steps": profile_steps,
        },
        "peak_tflops": peak_tflops,
        "device": device.type,
        "nproc_per_node": plan.topology.world_size,
        "report": report,
    }


def build_model_config(
    plan: PerfPlan, device: torch.device
) -> LingbotVLAV2Config:
    """Load the checkpoint config with the workload precision and attention.

    Args:
        plan: Resolved benchmark plan.
        device: Training device; CPU keeps eager attention because the fused
            kernels are CUDA-only.

    Returns:
        The VLA config; weights are not loaded.

    Raises:
        FileNotFoundError: If the checkpoint config is missing.
    """
    config = load_vla_config(
        _REPO_ROOT / plan.model.config_path,
        num_layers=plan.model.num_layers,
        dtype=plan.workload.dtype,
        attn_implementation="eager" if device.type == "cpu" else "sdpa",
    )
    # action_dim only slices the flow-matching loss; the checkpoint projection
    # width is max_action_dim and stays untouched.
    config.action_dim = plan.model.action_dim
    return config


def _fill_random_weights(model: torch.nn.Module, seed: int) -> None:
    """Fill the materialized parameters with small deterministic values."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.02, 0.02)


def _build_optimizers(
    model: torch.nn.Module, learning_rate: float
) -> list[torch.optim.Optimizer]:
    """Build one AdamW optimizer per parameter placement.

    FSDP2 replaces the block parameters with DTensor shards while the
    replicated embedding and action head stay plain tensors. A single
    optimizer would mix both placements inside one foreach kernel, so each
    placement gets its own optimizer; the measured step runs all of them.

    Args:
        model: Materialized, optionally sharded model.
        learning_rate: AdamW learning rate.

    Returns:
        The non-empty optimizers over the model parameters.
    """
    sharded = [
        parameter
        for parameter in model.parameters()
        if isinstance(parameter, DTensor)
    ]
    replicated = [
        parameter
        for parameter in model.parameters()
        if not isinstance(parameter, DTensor)
    ]
    optimizers: list[torch.optim.Optimizer] = []
    for parameters in (sharded, replicated):
        if parameters:
            optimizers.append(
                torch.optim.AdamW(
                    parameters,
                    lr=learning_rate,
                    betas=(0.9, 0.95),
                    weight_decay=0.0,
                )
            )
    return optimizers


def _shard_transformer_layers(
    model: torch.nn.Module,
    mesh: DeviceMesh,
    dtype: torch.dtype,
) -> None:
    """Shard the text and vision transformer blocks with FSDP2.

    The embedding and the action head stay replicated. The input embedding is
    tied to the vocabulary matmul in the adapter forward, and sharding it
    would hand a sharded parameter to a matmul that runs outside the FSDP
    unit's forward hook.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)
    backbone = model.model.qwenvl_with_expert.qwenvl.model
    blocks = [
        *backbone.language_model.layers,
        *backbone.visual.blocks,
    ]
    for block in blocks:
        fully_shard(
            block,
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=True,
        )


def build_model(
    config: LingbotVLAV2Config,
    device: torch.device,
    dtype: torch.dtype,
    *,
    grad_checkpoint: bool,
    mesh: DeviceMesh | None,
    seed: int = 0,
) -> torch.nn.Module:
    """Build the measured model without loading checkpoint weights.

    Args:
        config: VLA config.
        device: Device to materialize the model on.
        dtype: Parameter dtype.
        grad_checkpoint: Whether to enable HF gradient checkpointing.
        mesh: FSDP2 mesh, or None for a single process.
        seed: Weight initialization seed.

    Returns:
        The materialized model in training mode.
    """
    with torch.device("meta"):
        model = TurboLingbotVLAV2ForConditionalGeneration(config)
    model = model.to_empty(device=device)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    _fill_random_weights(model, seed)
    if grad_checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if mesh is not None:
        _shard_transformer_layers(model, mesh, dtype)
    model.train()
    return model


def _build_batch(
    config: LingbotVLAV2Config,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build one synthetic VLA batch shaped like an SFT step."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    vocab_size = config.text_config.vocab_size
    input_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len),
        generator=generator,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids)
    state = torch.randn(
        batch_size,
        config.max_state_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    actions = torch.randn(
        batch_size,
        config.chunk_size,
        config.max_action_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    actions_mask = torch.ones(
        batch_size,
        config.chunk_size,
        config.max_action_dim,
        device=device,
        dtype=torch.bool,
    )
    noise = torch.randn(
        actions.shape,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    time = torch.full(
        (batch_size,),
        0.5,
        device=device,
        dtype=dtype,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": input_ids.clone(),
        "state": state,
        "actions": actions,
        "actions_mask": actions_mask,
        "noise": noise,
        "time": time,
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_timings(samples_ms: list[float]) -> dict[str, int | float]:
    """Summarize step-time samples in milliseconds.

    Args:
        samples_ms: Measured step times.

    Returns:
        Count, mean, median, p90, min, max and sample standard deviation.

    Raises:
        ValueError: If the sample list is empty.
    """
    if not samples_ms:
        raise ValueError("at least one timing sample is required")
    ordered = sorted(samples_ms)
    p90_index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return {
        "count": len(ordered),
        "mean_ms": fmean(ordered),
        "median_ms": median(ordered),
        "p90_ms": ordered[p90_index],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "stddev_ms": stdev(ordered) if len(ordered) > 1 else 0.0,
    }


def _training_step(
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    loss_fn: LingbotVLAV2SFTLoss,
    batch: dict[str, torch.Tensor],
) -> float:
    """Run one full training step and return the detached loss."""
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    result = loss_fn(
        outputs.logits,
        batch["labels"],
        batch["state"],
        batch["actions"],
        batch["actions_mask"],
        noise=batch["noise"],
        time=batch["time"],
    )
    result["loss"].backward()
    for optimizer in optimizers:
        optimizer.step()
    return float(result["loss"].detach())


def benchmark_steps(
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    loss_fn: LingbotVLAV2SFTLoss,
    config: LingbotVLAV2Config,
    *,
    batch_size: int,
    seq_len: int,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    distributed: bool = False,
) -> dict[str, Any]:
    """Run warmup and measured training steps and collect step times.

    The timing covers zero-grad, forward, the combined language plus
    flow-matching loss, backward and the optimizer step.

    Args:
        model: Materialized (optionally sharded and compiled) model.
        optimizers: Optimizers over the model parameters, one per placement.
        loss_fn: Combined SFT loss over the model's action head.
        config: VLA config used to shape the synthetic batch.
        batch_size: Samples per step.
        seq_len: Tokens per sample.
        warmup_steps: Unmeasured steps; the first step absorbs compilation.
        measure_steps: Measured steps.
        device: Training device.
        dtype: Batch dtype.
        seed: Batch seed.
        distributed: Whether to reduce the step time across ranks.

    Returns:
        Timing samples, summaries, throughput and the loss endpoints.
    """
    batch = _build_batch(
        config,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        dtype=dtype,
        seed=seed,
    )

    losses: list[float] = []
    local_ms: list[float] = []
    cluster_ms: list[float] = []
    warmup_started = time.perf_counter()
    warmup_seconds = 0.0
    for step in range(warmup_steps + measure_steps):
        if step == warmup_steps:
            warmup_seconds = time.perf_counter() - warmup_started
        _synchronize(device)
        started = time.perf_counter()
        loss_value = _training_step(model, optimizers, loss_fn, batch)
        _synchronize(device)
        step_local_ms = (time.perf_counter() - started) * 1000.0
        step_cluster_ms = None
        if distributed:
            tensor = torch.tensor([step_local_ms], device=device)
            dist.all_reduce(
                tensor, op=dist.ReduceOp.MAX
            )
            step_cluster_ms = float(tensor.item())
        if step >= warmup_steps:
            losses.append(loss_value)
            local_ms.append(step_local_ms)
            if step_cluster_ms is not None:
                cluster_ms.append(step_cluster_ms)

    step_time = summarize_timings(
        cluster_ms if distributed else local_ms
    )
    total_ms = sum(cluster_ms if distributed else local_ms)
    tokens = batch_size * seq_len * measure_steps
    return {
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "warmup_seconds": warmup_seconds,
        "step_time_ms": step_time,
        "local_step_time_ms": summarize_timings(local_ms),
        "cluster_step_time_ms": (
            summarize_timings(cluster_ms) if cluster_ms else None
        ),
        "step_time_samples_ms": local_ms,
        "tokens_per_second": tokens / (total_ms / 1000.0),
        "loss": {
            "first": losses[0],
            "last": losses[-1],
            "finite": all(math.isfinite(value) for value in losses),
        },
    }


def default_trace_path(report_path: str) -> str:
    """Return the chrome trace path that sits next to the report."""
    path = Path(report_path)
    return str(path.with_name(f"{path.stem}.trace.json"))


def profile_steps(
    model: torch.nn.Module,
    optimizers: list[torch.optim.Optimizer],
    loss_fn: LingbotVLAV2SFTLoss,
    config: LingbotVLAV2Config,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    rank: int,
    trace_path: str,
) -> dict[str, Any]:
    """Profile a short steady-state window and summarize device time.

    Every rank runs the profiled steps so collectives stay in sync; only rank 0
    exports the chrome trace and derives the summary.

    Args:
        model: Warm model.
        optimizers: Optimizers over the model parameters.
        loss_fn: Combined SFT loss.
        config: VLA config for the synthetic batch.
        batch_size: Samples per step.
        seq_len: Tokens per sample.
        steps: Profiled steps.
        device: Training device.
        dtype: Batch dtype.
        seed: Batch seed.
        rank: Global rank.
        trace_path: Chrome trace destination for rank 0.

    Returns:
        The profiler summary, or the enabled flag on non-zero ranks.

    Raises:
        ValueError: If ``steps`` is not positive.
    """
    if steps < 1:
        raise ValueError(f"profile steps must be positive, got {steps}")
    from torch.profiler import ProfilerActivity, profile

    batch = _build_batch(
        config,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        dtype=dtype,
        seed=seed,
    )
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
    ) as profiler:
        for _ in range(steps):
            _training_step(model, optimizers, loss_fn, batch)

    if rank != 0:
        return {"enabled": True, "steps": steps}

    entries = [
        (event.key, float(event.self_device_time_total))
        for event in profiler.key_averages()
    ]
    summary = summarize_device_times(entries, steps=steps)
    destination = Path(trace_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(destination))
    return {
        "enabled": True,
        "steps": steps,
        "trace": str(destination),
        "overlap": OVERLAP_NOTE,
        **summary,
    }


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or "cpu"


def _environment(
    device: torch.device, *, rank: int, world_size: int
) -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device.type,
        "device_name": _device_name(device),
        "rank": rank,
        "world_size": world_size,
    }


def build_report(
    plan: PerfPlan,
    *,
    benchmark: dict[str, Any],
    environment: dict[str, Any],
    mfu: dict[str, Any],
    profiling: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the JSON benchmark report."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "model": asdict(plan.model),
        "workload": asdict(plan.workload),
        "topology": asdict(plan.topology),
        "benchmark": {
            "warmup_steps": benchmark["warmup_steps"],
            "measure_steps": benchmark["measure_steps"],
            "warmup_seconds": benchmark["warmup_seconds"],
        },
        "environment": environment,
        "steps": {
            "step_time_ms": benchmark["step_time_ms"],
            "local_step_time_ms": benchmark["local_step_time_ms"],
            "cluster_step_time_ms": benchmark["cluster_step_time_ms"],
            "step_time_samples_ms": benchmark["step_time_samples_ms"],
            "tokens_per_second": benchmark["tokens_per_second"],
        },
        "loss": benchmark["loss"],
        "mfu": mfu,
        "profiling": profiling,
        "scope": {
            "action_expert": "not instantiated; backbone plus action head only",
            "fsdp2_units": "transformer layers; embedding and action head replicated",
            "sequence_parallel": "disabled for the 2048-token workload",
            "expert_parallel": "disabled for the first adaptation",
        },
    }


def write_report(path: str | Path, report: dict[str, Any]) -> Path:
    """Write the report atomically, creating parent directories.

    Args:
        path: Destination JSON path.
        report: Report payload.

    Returns:
        The resolved destination path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def _init_distributed(
    expected_world_size: int, shard_degree: int
) -> tuple[int, int, DeviceMesh]:
    """Initialize NCCL and build the FSDP2 mesh.

    A shard degree equal to the world size needs a 1-D mesh. A smaller shard
    degree builds a 2-D ``(replicate, shard)`` mesh so every candidate of the
    search runs on the same number of devices; FSDP2 then shards on the shard
    dimension and all-reduces gradients across the replicate dimension.
    """
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != expected_world_size:
        raise ValueError(
            f"torchrun launched {world_size} processes, but the plan resolves "
            f"world_size={expected_world_size}"
        )
    torch.cuda.set_device(local_rank)
    replicas = world_size // shard_degree
    if replicas == 1:
        mesh = init_device_mesh("cuda", (world_size,))
    else:
        mesh = init_device_mesh(
            "cuda",
            (replicas, shard_degree),
            mesh_dim_names=("replicate", "shard"),
        )
    return rank, local_rank, mesh


def _print_summary(report: dict[str, Any], report_path: str) -> None:
    steps = report["steps"]["step_time_ms"]
    topology = report["topology"]
    workload = report["workload"]
    print(
        "bench:"
        f" fsdp2_shard_degree={topology['fsdp2_shard_degree']}"
        f" world_size={topology['world_size']}"
        f" seq_len={workload['seq_len']}"
        f" dtype={workload['dtype']}"
        f" grad_checkpoint={int(workload['activation_checkpointing'])}"
        f" compile={int(workload['use_compile'])}"
    )
    print(
        "bench:"
        f" step_time_ms median={steps['median_ms']:.3f}"
        f" p90={steps['p90_ms']:.3f}"
        f" tokens_per_second={report['steps']['tokens_per_second']:.1f}"
        f" loss_first={report['loss']['first']:.6f}"
        f" loss_last={report['loss']['last']:.6f}"
    )
    mfu = report["mfu"]
    if mfu["mfu"] is not None:
        print(
            "bench:"
            f" achieved_tflops_per_device={mfu['achieved_tflops_per_device']:.2f}"
            f" peak_tflops_per_device={mfu['peak_tflops_per_device']:.2f}"
            f" mfu={mfu['mfu']:.4f}"
        )
    profiling = report["profiling"]
    if profiling.get("enabled") and "collective_share" in profiling:
        print(
            "bench:"
            f" collective_share={profiling['collective_share']:.4f}"
            f" collective_ms_per_step="
            f"{profiling['collective_time_ms_per_step']:.3f}"
        )
    print(f"report: {report_path}")


def _run(args: argparse.Namespace) -> int:
    try:
        plan = load_perf_plan(args.topology_config)
        plan = _apply_cli_overrides(plan, args)
        warmup_steps, measure_steps = _resolve_steps(args, plan)
    except (FileNotFoundError, ValueError) as error:
        return _fail(str(error))

    device = torch.device("cpu")
    if not args.dry_run:
        try:
            device = _resolve_device(args.device)
        except ValueError as error:
            return _fail(str(error))

    if args.dry_run:
        print(
            json.dumps(
                _resolution_payload(
                    plan,
                    warmup_steps=warmup_steps,
                    measure_steps=measure_steps,
                    profile=args.profile,
                    profile_steps=args.profile_steps,
                    peak_tflops=args.peak_tflops,
                    report=args.report,
                    device=device,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    distributed = plan.topology.world_size > 1
    if distributed and device.type != "cuda":
        return _fail(
            "a multi-process benchmark needs CUDA; pass --fsdp-shard 1 "
            "--device cpu for a single-process reduced run"
        )

    mesh = None
    rank = 0
    if distributed:
        rank, _local_rank, mesh = _init_distributed(
            plan.topology.world_size,
            plan.topology.fsdp2_shard_degree,
        )

    setup_started = time.perf_counter()
    config = build_model_config(plan, device)
    dtype = DTYPES[plan.workload.dtype]
    model = build_model(
        config,
        device,
        dtype,
        grad_checkpoint=plan.workload.activation_checkpointing,
        mesh=mesh,
        seed=args.seed,
    )
    optimizers = _build_optimizers(model, DEFAULT_LEARNING_RATE)
    # The loss holds the replicated action head directly; build it before the
    # compile wrapper so the measured step does not traverse the wrapper.
    loss_fn = LingbotVLAV2SFTLoss(model.model.action_head)
    if plan.workload.use_compile:
        model = torch.compile(model)
    setup_seconds = time.perf_counter() - setup_started

    benchmark = benchmark_steps(
        model,
        optimizers,
        loss_fn,
        config,
        batch_size=plan.model.batch_size,
        seq_len=plan.workload.seq_len,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        device=device,
        dtype=dtype,
        seed=args.seed,
        distributed=distributed,
    )
    benchmark["setup_seconds"] = setup_seconds

    if args.profile:
        trace_path = args.trace or default_trace_path(args.report)
        profiling = profile_steps(
            model,
            optimizers,
            loss_fn,
            config,
            batch_size=plan.model.batch_size,
            seq_len=plan.workload.seq_len,
            steps=args.profile_steps,
            device=device,
            dtype=dtype,
            seed=args.seed + 1,
            rank=rank,
            trace_path=trace_path,
        )
    else:
        profiling = {"enabled": False}

    parameters = sum(parameter.numel() for parameter in model.parameters())
    if args.peak_tflops is not None:
        peak_tflops, peak_source = args.peak_tflops, "override"
    else:
        peak_tflops, peak_source = lookup_peak_tflops(_device_name(device))
    mfu = compute_mfu(
        parameters,
        plan.model.batch_size * plan.workload.seq_len,
        benchmark["step_time_ms"]["median_ms"],
        peak_tflops,
        peak_source=peak_source,
    )

    report = build_report(
        plan,
        benchmark=benchmark,
        environment=_environment(
            device, rank=rank, world_size=plan.topology.world_size
        ),
        mfu=mfu,
        profiling=profiling,
    )
    report["benchmark"]["setup_seconds"] = setup_seconds

    if rank == 0:
        destination = write_report(args.report, report)
        _print_summary(report, str(destination))

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and return the process exit code."""
    return _run(_parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
