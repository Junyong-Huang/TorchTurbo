"""Tests for the LingBot-VLA-V2 performance metric helpers.

The arithmetic is checked on synthetic values: no GPU or profiler is needed.
"""

from __future__ import annotations

import pytest

from torchturbo.models.lingbot_vla_v2_6b.perf_metrics import (
    compute_mfu,
    estimate_training_flops,
    lookup_peak_tflops,
    summarize_device_times,
)


def test_training_flops_is_six_per_parameter_per_token():
    assert estimate_training_flops(1_000_000_000, 2048) == 6.0 * 1e9 * 2048

    with pytest.raises(ValueError, match="parameters"):
        estimate_training_flops(0, 2048)
    with pytest.raises(ValueError, match="tokens"):
        estimate_training_flops(1, 0)


def test_peak_lookup_matches_known_devices():
    assert lookup_peak_tflops("NVIDIA H100 80GB HBM3") == (
        989.4,
        "device-table:h100",
    )
    value, source = lookup_peak_tflops("NVIDIA A100-SXM4-80GB")
    assert value == 312.0
    assert source == "device-table:a100"
    # "l40s" is matched before "l40", so the more specific part wins.
    assert lookup_peak_tflops("NVIDIA L40S")[0] == 362.05
    assert lookup_peak_tflops("Some Unknown Accelerator") == (None, "unknown")


def test_mfu_uses_six_nt_and_reports_an_unknown_peak():
    parameters = 4_400_000_000
    tokens = 2048
    expected_tflops = 6.0 * parameters * tokens / 1e12

    mfu = compute_mfu(
        parameters, tokens, 1000.0, 989.4, peak_source="override"
    )

    assert mfu["flops_per_step"] == 6.0 * parameters * tokens
    assert mfu["achieved_tflops_per_device"] == pytest.approx(expected_tflops)
    assert mfu["mfu"] == pytest.approx(expected_tflops / 989.4)
    assert mfu["peak_source"] == "override"
    assert "6*N*T" in mfu["approximation"]

    unknown = compute_mfu(
        parameters, tokens, 1000.0, None, peak_source="unknown"
    )
    assert unknown["mfu"] is None

    with pytest.raises(ValueError, match="step_time_ms"):
        compute_mfu(parameters, tokens, 0.0, 989.4, peak_source="override")
    with pytest.raises(ValueError, match="peak_tflops"):
        compute_mfu(parameters, tokens, 1.0, 0.0, peak_source="override")


def test_device_time_summary_splits_collectives_from_compute():
    summary = summarize_device_times(
        [
            ("ampere_sgemm_128x64", 600.0),
            ("nccl:all_gather", 300.0),
            ("nccl:reduce_scatter", 100.0),
        ],
        steps=2,
    )

    assert summary["device_time_ms_per_step"] == pytest.approx(0.5)
    assert summary["collective_time_ms_per_step"] == pytest.approx(0.2)
    assert summary["collective_share"] == pytest.approx(0.4)
    assert summary["top_kernels"][0]["name"] == "ampere_sgemm_128x64"
    assert summary["top_kernels"][0]["share"] == pytest.approx(0.6)
    assert summary["top_kernels"][1]["name"] == "nccl:all_gather"


def test_device_time_summary_handles_an_empty_profile():
    summary = summarize_device_times([], steps=1)

    assert summary["device_time_ms_per_step"] == 0.0
    assert summary["collective_share"] == 0.0
    assert summary["top_kernels"] == []

    with pytest.raises(ValueError, match="steps"):
        summarize_device_times([("kernel", 1.0)], steps=0)
