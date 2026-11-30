"""Performance metrics for the LingBot-VLA-V2 GPU benchmark.

The benchmark reports a step-time baseline, a model-FLOPs utilization (MFU)
number and a profiler-derived split between collective and compute device
time. This module keeps the arithmetic away from the benchmark harness so it
can be checked on a laptop CPU.

MFU uses the dense-equivalent ``6 * N * T`` model-FLOPs estimate: six FLOPs
per parameter per token for a forward plus a backward pass, with ``N`` the
measured parameter count and ``T`` the tokens in one step. It ignores the
attention score/value terms and treats every device as computing the full
model, which matches FSDP2 (parameters are all-gathered, each rank computes
its local data). A gradient-checkpointed run recomputes one extra forward
pass, so the true hardware utilization is up to about 1.33x higher than the
reported MFU.

Peak dense bf16 Tensor Core throughput is looked up from the device name.
The table is a convenience for the usual cluster parts; pass an explicit peak
when the device is missing or when a vendor spec differs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

# Dense bf16 Tensor Core TFLOPS, no sparsity. Vendor specification sheets.
DEVICE_PEAK_TFLOPS: dict[str, float] = {
    "b200": 2250.0,
    "h200": 989.4,
    "h100": 989.4,
    "h800": 989.4,
    "a100": 312.0,
    "a800": 312.0,
    "l40s": 362.05,
    "l40": 181.05,
    "rtx4090": 165.2,
    "a10g": 125.0,
}

# Matched in order against the lower-cased device name. More specific names
# come first so "l40s" wins over "l40".
_DEVICE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("b200", "b200"),
    ("h200", "h200"),
    ("h100", "h100"),
    ("h800", "h800"),
    ("a100", "a100"),
    ("a800", "a800"),
    ("l40s", "l40s"),
    ("l40", "l40"),
    ("4090", "rtx4090"),
    ("a10g", "a10g"),
)

_COLLECTIVE_TOKENS = (
    "nccl",
    "all_gather",
    "allgather",
    "all_reduce",
    "allreduce",
    "reduce_scatter",
    "reducescatter",
    "alltoall",
    "all_to_all",
)

MFU_APPROXIMATION = (
    "6*N*T dense-equivalent model FLOPs per device; ignores attention "
    "score/value terms and counts gradient-checkpoint recompute as zero"
)

OVERLAP_NOTE = (
    "FSDP2 prefetches the next unit's all-gather while the current unit "
    "computes and overlaps the reduce-scatter with the backward pass; the "
    "collective share is the sum of NCCL kernel time over profiled steps, not "
    "the serialized communication time"
)


def lookup_peak_tflops(device_name: str) -> tuple[float | None, str]:
    """Look up dense bf16 peak throughput for a device name.

    Args:
        device_name: Result of ``torch.cuda.get_device_name`` or similar.

    Returns:
        The peak TFLOPS and a source label. The value is ``None`` and the
        label ``"unknown"`` when no table entry matches.
    """
    normalized = device_name.lower()
    for pattern, label in _DEVICE_PATTERNS:
        if pattern in normalized:
            return DEVICE_PEAK_TFLOPS[label], f"device-table:{label}"
    return None, "unknown"


def estimate_training_flops(parameters: int, tokens: int) -> float:
    """Return the dense-equivalent training FLOPs for one step.

    Args:
        parameters: Measured parameter count.
        tokens: Tokens processed in the step (batch times sequence length).

    Returns:
        ``6 * parameters * tokens`` FLOPs.

    Raises:
        ValueError: If a count is not positive.
    """
    if parameters < 1:
        raise ValueError(f"parameters must be positive, got {parameters}")
    if tokens < 1:
        raise ValueError(f"tokens must be positive, got {tokens}")
    return 6.0 * parameters * tokens


def compute_mfu(
    parameters: int,
    tokens_per_step: int,
    step_time_ms: float,
    peak_tflops: float | None,
    *,
    peak_source: str,
) -> dict[str, Any]:
    """Compute the per-device achieved TFLOPS and model-FLOPs utilization.

    Args:
        parameters: Measured parameter count.
        tokens_per_step: Tokens processed in one step.
        step_time_ms: Cluster step time in milliseconds.
        peak_tflops: Dense bf16 peak per device, or None when unknown.
        peak_source: Where the peak value came from.

    Returns:
        The FLOPs estimate, achieved TFLOPS and MFU. ``mfu`` is None when the
        peak is unknown.

    Raises:
        ValueError: If a count or the step time is not positive.
    """
    if step_time_ms <= 0:
        raise ValueError(f"step_time_ms must be positive, got {step_time_ms}")
    if peak_tflops is not None and peak_tflops <= 0:
        raise ValueError(
            f"peak_tflops must be positive, got {peak_tflops}"
        )
    flops_per_step = estimate_training_flops(parameters, tokens_per_step)
    achieved_tflops = flops_per_step / (step_time_ms / 1000.0) / 1e12
    return {
        "parameters": parameters,
        "tokens_per_step": tokens_per_step,
        "flops_per_step": flops_per_step,
        "step_time_ms": step_time_ms,
        "achieved_tflops_per_device": achieved_tflops,
        "peak_tflops_per_device": peak_tflops,
        "peak_source": peak_source,
        "mfu": (
            achieved_tflops / peak_tflops
            if peak_tflops is not None
            else None
        ),
        "approximation": MFU_APPROXIMATION,
    }


def _is_collective(name: str) -> bool:
    normalized = name.lower()
    return any(token in normalized for token in _COLLECTIVE_TOKENS)


def summarize_device_times(
    entries: Iterable[tuple[str, float]], *, steps: int
) -> dict[str, Any]:
    """Summarize profiler device times per step.

    Args:
        entries: ``(kernel name, self device time in microseconds)`` pairs.
        steps: Number of profiled steps the times cover.

    Returns:
        Device and collective time per step, the collective share and the
        five heaviest kernels.

    Raises:
        ValueError: If ``steps`` is not positive.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    materialized = [(name, float(microseconds)) for name, microseconds in entries]
    total_us = sum(microseconds for _, microseconds in materialized)
    collective_us = sum(
        microseconds
        for name, microseconds in materialized
        if _is_collective(name)
    )
    heaviest = sorted(materialized, key=lambda entry: (-entry[1], entry[0]))[:5]
    return {
        "device_time_ms_per_step": total_us / 1000.0 / steps,
        "collective_time_ms_per_step": collective_us / 1000.0 / steps,
        "collective_share": collective_us / total_us if total_us else 0.0,
        "top_kernels": [
            {
                "name": name,
                "device_time_ms_per_step": microseconds / 1000.0 / steps,
                "share": microseconds / total_us if total_us else 0.0,
            }
            for name, microseconds in heaviest
        ],
    }


__all__ = [
    "DEVICE_PEAK_TFLOPS",
    "MFU_APPROXIMATION",
    "OVERLAP_NOTE",
    "compute_mfu",
    "estimate_training_flops",
    "lookup_peak_tflops",
    "summarize_device_times",
]
