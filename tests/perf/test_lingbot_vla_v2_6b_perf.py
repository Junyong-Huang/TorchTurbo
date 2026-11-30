"""Tests for the LingBot-VLA-V2 GPU performance profile and benchmark.

The tests pin the GPU reference topology and the parallel-degree search grid,
check that the profile stays aligned with the L3 acceptance command, exercise
the CPU-safe resolution paths of the shell entry point, and run the real step
loop on the truncated CPU profile. Building and timing the full 6B model is
left to the GPU cluster.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.perf_config import (
    BASELINE_REPORT_PATH,
    SEARCH_REPORT_DIR,
    load_perf_plan,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_config import load_sft_config
from torchturbo.models.lingbot_vla_v2_6b.sft_loss import LingbotVLAV2SFTLoss

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = REPO_ROOT / "configs/perf/lingbot_vla_v2_6b_gpu.yaml"
SMOKE_CONFIG_PATH = REPO_ROOT / "configs/sft/lingbot_vla_v2_6b_smoke.yaml"
BENCH_SCRIPT = REPO_ROOT / "tools/lingbot_vla_v2_6b/bench.py"
PERF_SEARCH_SCRIPT = REPO_ROOT / "tools/lingbot_vla_v2_6b/perf_search.py"
SHELL_SCRIPT = REPO_ROOT / "scripts/bench/lingbot_vla_v2_6b.sh"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("lingbot_bench", BENCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


@pytest.fixture(scope="module")
def plan():
    return load_perf_plan(PROFILE_PATH)


def _run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHON": sys.executable}
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        **kwargs,
    )


def test_gpu_profile_pins_the_reference_topology(plan):
    assert plan.workload.seq_len == 2048
    assert plan.workload.dtype == "bfloat16"
    assert plan.workload.activation_checkpointing
    assert plan.workload.use_compile
    assert plan.topology.world_size == 16
    assert plan.topology.fsdp2_shard_degree == 16
    assert plan.topology.sp_size == 1
    assert plan.topology.ep_size == 1
    assert plan.baseline_candidate().name == "fsdp2-shard-16-ckpt-compile"


def test_search_grid_is_the_cartesian_product_with_the_baseline(plan):
    candidates = plan.search_candidates()

    assert len(candidates) == 5 * 2 * 2
    assert {candidate.fsdp2_shard_degree for candidate in candidates} == {
        1,
        2,
        4,
        8,
        16,
    }
    assert plan.baseline_candidate() in candidates
    assert candidates == tuple(
        sorted(
            candidates,
            key=lambda candidate: (
                candidate.fsdp2_shard_degree,
                candidate.activation_checkpointing,
                candidate.use_compile,
            ),
        )
    )


def test_profile_rejects_sequence_parallel_at_2048_tokens(plan):
    broken = dataclasses.replace(
        plan,
        topology=dataclasses.replace(plan.topology, sp_size=2),
    )

    with pytest.raises(ValueError, match="SP=1"):
        broken.validate_workload_topology()


def test_profile_rejects_a_row_beyond_the_short_sequence_envelope(plan):
    broken = dataclasses.replace(
        plan, workload=dataclasses.replace(plan.workload, seq_len=4096)
    )

    with pytest.raises(ValueError, match="seq_len"):
        broken.validate_workload_topology()


def test_profile_rejects_a_shard_degree_that_does_not_divide_the_world(plan):
    broken = dataclasses.replace(
        plan,
        topology=dataclasses.replace(
            plan.topology, world_size=10, fsdp2_shard_degree=4
        ),
    )

    with pytest.raises(ValueError, match="divide"):
        broken.validate_workload_topology()


def test_profile_requires_the_search_to_run_on_the_baseline_world_size(plan):
    broken = dataclasses.replace(
        plan,
        search=dataclasses.replace(plan.search, world_size=32),
    )

    with pytest.raises(ValueError, match="world_size"):
        broken.validate()


def test_profile_requires_the_baseline_in_the_search_grid(plan):
    broken = dataclasses.replace(
        plan,
        search=dataclasses.replace(plan.search, shard_degrees=(1, 2, 4, 8)),
    )

    with pytest.raises(ValueError, match="baseline"):
        broken.validate()


def test_model_config_applies_the_profile_action_dim(plan):
    config = bench.build_model_config(plan, torch.device("cpu"))

    assert config.action_dim == plan.model.action_dim
    assert config.max_action_dim == 55
    assert config.text_config.num_hidden_layers == 36


def test_baseline_command_is_the_l3_acceptance_command(plan):
    command = plan.bench_command(plan.baseline_candidate(), BASELINE_REPORT_PATH)

    assert command == (
        "bash scripts/bench/lingbot_vla_v2_6b.sh --fsdp-shard 16 --bf16"
        " --grad-checkpoint --use-compile --seq-len 2048"
        f" --report {BASELINE_REPORT_PATH}"
    )


def test_perf_search_check_emits_a_machine_readable_plan():
    result = _run(
        [
            sys.executable,
            str(PERF_SEARCH_SCRIPT),
            "--config",
            str(PROFILE_PATH),
            "--check",
            "--json",
            "--emit-commands",
        ]
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["check_passed"] is True
    assert payload["baseline"]["name"] == "fsdp2-shard-16-ckpt-compile"
    assert payload["baseline"]["fsdp2_shard_degree"] == 16
    assert len(payload["candidates"]) == 20
    assert len(payload["commands"]) == 20
    assert payload["baseline_command"] == (
        "bash scripts/bench/lingbot_vla_v2_6b.sh --fsdp-shard 16 --bf16"
        " --grad-checkpoint --use-compile --seq-len 2048"
        f" --report {BASELINE_REPORT_PATH}"
    )
    search_reports = [
        command for command in payload["commands"]
        if SEARCH_REPORT_DIR in command
    ]
    assert len(search_reports) == 20


def test_perf_search_reports_an_invalid_profile(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("model: {}\n", encoding="utf-8")
    result = _run(
        [sys.executable, str(PERF_SEARCH_SCRIPT), "--config", str(broken)]
    )

    assert result.returncode == 1
    assert "FAIL: invalid performance profile" in result.stdout


def test_shell_script_dry_run_resolves_the_acceptance_flags():
    result = _run(
        [
            "bash",
            str(SHELL_SCRIPT),
            "--fsdp-shard",
            "16",
            "--bf16",
            "--grad-checkpoint",
            "--use-compile",
            "--seq-len",
            "2048",
            "--report",
            BASELINE_REPORT_PATH,
            "--dry-run",
        ]
    )

    assert result.returncode == 0, result.stderr
    assert '"fsdp2_shard_degree": 16' in result.stdout
    assert '"seq_len": 2048' in result.stdout
    assert '"use_compile": true' in result.stdout
    assert "torchrun command:" in result.stdout
    assert "--nproc_per_node 16" in result.stdout


def test_shell_script_rejects_a_row_beyond_the_short_sequence_envelope():
    result = _run(
        [
            "bash",
            str(SHELL_SCRIPT),
            "--fsdp-shard",
            "16",
            "--bf16",
            "--seq-len",
            "4096",
            "--report",
            BASELINE_REPORT_PATH,
            "--dry-run",
        ]
    )

    assert result.returncode == 2
    assert "seq_len" in result.stderr


def test_shell_script_rejects_a_world_size_that_is_not_a_multiple():
    result = _run(
        [
            "bash",
            str(SHELL_SCRIPT),
            "--fsdp-shard",
            "16",
            "--world-size",
            "24",
            "--seq-len",
            "2048",
            "--report",
            BASELINE_REPORT_PATH,
            "--dry-run",
        ]
    )

    assert result.returncode == 2
    assert "multiple" in result.stderr


def test_search_keeps_the_world_size_fixed_across_shard_degrees(plan):
    by_shard = {
        candidate.fsdp2_shard_degree: candidate
        for candidate in plan.search_candidates()
        if candidate.activation_checkpointing and candidate.use_compile
    }
    command = plan.bench_command(
        by_shard[8], f"{SEARCH_REPORT_DIR}/fsdp2-shard-8-ckpt-compile.json"
    )

    assert "--fsdp-shard 8 --world-size 16" in command
    baseline = plan.bench_command(
        by_shard[16], f"{SEARCH_REPORT_DIR}/fsdp2-shard-16-ckpt-compile.json"
    )
    assert "--world-size" not in baseline


def test_bench_dry_run_resolves_a_search_candidate(tmp_path):
    report = tmp_path / "candidate.json"
    result = _run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--topology-config",
            str(PROFILE_PATH),
            "--report",
            str(report),
            "--seq-len",
            "2048",
            "--fsdp-shard",
            "8",
            "--dtype",
            "bfloat16",
            "--grad-checkpoint",
            "--dry-run",
        ]
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "dry-run"
    assert payload["topology"]["fsdp2_shard_degree"] == 8
    assert payload["topology"]["world_size"] == 8
    assert payload["workload"]["seq_len"] == 2048
    assert payload["workload"]["use_compile"] is False
    assert payload["nproc_per_node"] == 8
    assert payload["profiling"] == {"enabled": True, "steps": 2}
    assert payload["peak_tflops"] is None


def test_timing_summary_uses_nearest_rank_p90():
    summary = bench.summarize_timings([5.0, 1.0, 3.0, 2.0, 4.0])

    assert summary["count"] == 5
    assert summary["mean_ms"] == pytest.approx(3.0)
    assert summary["median_ms"] == pytest.approx(3.0)
    assert summary["p90_ms"] == pytest.approx(5.0)
    assert summary["min_ms"] == pytest.approx(1.0)
    assert summary["max_ms"] == pytest.approx(5.0)
    assert summary["stddev_ms"] == pytest.approx(1.5811388, rel=1e-5)


def test_benchmark_runs_the_real_step_loop_on_the_truncated_cpu_profile():
    profile = load_sft_config(SMOKE_CONFIG_PATH)
    config = profile.build_model_config(REPO_ROOT)
    torch.manual_seed(0)
    model = TurboLingbotVLAV2ForConditionalGeneration(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = LingbotVLAV2SFTLoss(model.model.action_head)

    result = bench.benchmark_steps(
        model,
        [optimizer],
        loss_fn,
        config,
        batch_size=1,
        seq_len=32,
        warmup_steps=1,
        measure_steps=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert result["warmup_steps"] == 1
    assert result["measure_steps"] == 2
    assert result["step_time_ms"]["count"] == 2
    assert result["step_time_ms"]["median_ms"] > 0.0
    assert len(result["step_time_samples_ms"]) == 2
    assert result["tokens_per_second"] > 0.0
    assert result["loss"]["finite"]
    assert isinstance(result["loss"]["first"], float)


def test_bench_dry_run_rejects_a_zero_profile_window(tmp_path):
    result = _run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--topology-config",
            str(PROFILE_PATH),
            "--report",
            str(tmp_path / "candidate.json"),
            "--seq-len",
            "2048",
            "--fsdp-shard",
            "16",
            "--profile-steps",
            "0",
            "--dry-run",
        ]
    )

    assert result.returncode == 2
    assert "profile steps" in result.stderr


def test_build_report_carries_mfu_and_profiling(plan):
    step_time = {
        "count": 10,
        "mean_ms": 100.0,
        "median_ms": 100.0,
        "p90_ms": 110.0,
        "min_ms": 90.0,
        "max_ms": 110.0,
        "stddev_ms": 1.0,
    }
    benchmark = {
        "warmup_steps": 3,
        "measure_steps": 10,
        "warmup_seconds": 1.0,
        "step_time_ms": step_time,
        "local_step_time_ms": step_time,
        "cluster_step_time_ms": step_time,
        "step_time_samples_ms": [100.0],
        "tokens_per_second": 20.0,
        "loss": {"first": 1.0, "last": 0.5, "finite": True},
    }
    mfu = {"mfu": 0.5, "parameters": 4_400_000_000}
    profiling = {"enabled": True, "steps": 2, "collective_share": 0.1}

    report = bench.build_report(
        plan,
        benchmark=benchmark,
        environment={"device": "cuda"},
        mfu=mfu,
        profiling=profiling,
    )

    assert report["mfu"] is mfu
    assert report["profiling"] is profiling
    assert report["steps"]["tokens_per_second"] == 20.0
    assert report["topology"]["fsdp2_shard_degree"] == 16


def test_default_trace_path_sits_next_to_the_report():
    assert bench.default_trace_path("reports/perf/run.json") == (
        "reports/perf/run.trace.json"
    )


def test_profiler_window_records_a_trace_on_cpu(tmp_path):
    profile = load_sft_config(SMOKE_CONFIG_PATH)
    config = profile.build_model_config(REPO_ROOT)
    torch.manual_seed(0)
    model = TurboLingbotVLAV2ForConditionalGeneration(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = LingbotVLAV2SFTLoss(model.model.action_head)
    trace = tmp_path / "tiny.trace.json"

    summary = bench.profile_steps(
        model,
        [optimizer],
        loss_fn,
        config,
        batch_size=1,
        seq_len=16,
        steps=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=0,
        rank=0,
        trace_path=str(trace),
    )

    assert summary["enabled"] is True
    assert summary["steps"] == 1
    assert summary["trace"] == str(trace)
    assert summary["device_time_ms_per_step"] >= 0.0
    assert summary["collective_share"] == 0.0
    assert trace.is_file()


def test_report_writing_creates_the_parent_directory(tmp_path):
    destination = tmp_path / "nested" / "deeper" / "report.json"

    written = bench.write_report(destination, {"schema_version": 1})

    assert written == destination
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "schema_version": 1
    }
