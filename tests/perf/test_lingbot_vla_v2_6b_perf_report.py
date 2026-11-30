"""Tests for the LingBot-VLA-V2 GPU search report aggregation.

Synthetic benchmark reports stand in for GPU runs, so the ranking, speedup
and markdown output are checked on a laptop CPU.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from torchturbo.models.lingbot_vla_v2_6b.perf_metrics import compute_mfu

REPO_ROOT = Path(__file__).resolve().parents[2]
PERF_REPORT_SCRIPT = REPO_ROOT / "tools/lingbot_vla_v2_6b/perf_report.py"


def _load_perf_report_module():
    spec = importlib.util.spec_from_file_location(
        "lingbot_perf_report", PERF_REPORT_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


perf_report = _load_perf_report_module()
load_reports = perf_report.load_reports
render_markdown = perf_report.render_markdown
summarize_reports = perf_report.summarize_reports


def _report(
    shard: int,
    *,
    median_ms: float,
    p90_ms: float | None = None,
    tokens_per_second: float = 100.0,
    checkpointing: bool = True,
    use_compile: bool = True,
) -> dict:
    return {
        "schema_version": 1,
        "model": {
            "key": "lingbot_vla_v2_6b",
            "config_path": "hf/lingbot-vla-v2-6b",
            "batch_size": 1,
            "num_layers": None,
            "action_dim": 8,
        },
        "workload": {
            "seq_len": 2048,
            "dtype": "bfloat16",
            "activation_checkpointing": checkpointing,
            "use_compile": use_compile,
        },
        "topology": {
            "world_size": 16,
            "fsdp2_shard_degree": shard,
            "ep_size": 1,
            "sp_size": 1,
        },
        "steps": {
            "step_time_ms": {
                "median_ms": median_ms,
                "p90_ms": median_ms if p90_ms is None else p90_ms,
            },
            "tokens_per_second": tokens_per_second,
        },
        "mfu": compute_mfu(
            4_400_000_000, 2048, median_ms, 989.4, peak_source="override"
        ),
    }


def _run(command: list[str]) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHON": sys.executable}
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_summary_ranks_by_median_step_time_and_computes_speedup():
    baseline = _report(16, median_ms=100.0)
    reports = [
        baseline,
        _report(8, median_ms=80.0, tokens_per_second=125.0),
        _report(4, median_ms=120.0),
    ]

    summary = summarize_reports(reports, baseline)

    assert summary["count"] == 3
    assert summary["best"]["name"] == "fsdp2-shard-8-ckpt-compile"
    assert [
        candidate["fsdp2_shard_degree"]
        for candidate in summary["candidates"]
    ] == [8, 16, 4]
    assert summary["candidates"][0]["speedup_vs_baseline"] == pytest.approx(
        1.25
    )
    assert summary["candidates"][1]["speedup_vs_baseline"] == pytest.approx(
        1.0
    )
    assert summary["baseline"]["name"] == "fsdp2-shard-16-ckpt-compile"
    assert summary["best"]["tokens_per_second"] == 125.0
    assert summary["best"]["mfu"] is not None


def test_summary_without_a_baseline_has_no_speedup():
    summary = summarize_reports([_report(16, median_ms=100.0)])

    assert summary["baseline"] is None
    assert summary["candidates"][0]["speedup_vs_baseline"] is None


def test_summary_rejects_duplicate_candidates():
    report = _report(8, median_ms=80.0)

    with pytest.raises(ValueError, match="duplicate"):
        summarize_reports([report, dict(report)])


def test_summary_rejects_mixed_model_keys():
    first = _report(8, median_ms=80.0)
    second = _report(4, median_ms=90.0)
    second["model"]["key"] = "another_model"

    with pytest.raises(ValueError, match="model keys"):
        summarize_reports([first, second])


def test_load_reports_ignores_trace_files(tmp_path):
    report = _report(8, median_ms=80.0)
    (tmp_path / "candidate.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "candidate.trace.json").write_text(
        "not a report", encoding="utf-8"
    )

    reports = load_reports(tmp_path)

    assert len(reports) == 1
    assert reports[0]["_path"].endswith("candidate.json")


def test_render_markdown_lists_every_candidate():
    summary = summarize_reports(
        [_report(8, median_ms=80.0), _report(16, median_ms=100.0)],
        _report(16, median_ms=100.0),
    )

    markdown = render_markdown(summary)

    assert "lingbot_vla_v2_6b GPU search summary" in markdown
    assert "fsdp2-shard-8-ckpt-compile" in markdown
    assert "1.25x" in markdown
    assert "Best: fsdp2-shard-8-ckpt-compile" in markdown


def test_cli_writes_json_and_markdown(tmp_path):
    reports_dir = tmp_path / "search"
    reports_dir.mkdir()
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(_report(16, median_ms=100.0)), encoding="utf-8"
    )
    (reports_dir / "a.json").write_text(
        json.dumps(_report(8, median_ms=80.0)), encoding="utf-8"
    )
    (reports_dir / "b.json").write_text(
        json.dumps(_report(16, median_ms=100.0)), encoding="utf-8"
    )
    output = tmp_path / "summary.json"
    markdown = tmp_path / "summary.md"

    result = _run(
        [
            sys.executable,
            str(PERF_REPORT_SCRIPT),
            "--reports-dir",
            str(reports_dir),
            "--baseline",
            str(baseline_path),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ]
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["best"]["name"] == "fsdp2-shard-8-ckpt-compile"
    assert summary["candidates"][0]["speedup_vs_baseline"] == pytest.approx(
        1.25
    )
    assert "fsdp2-shard-8-ckpt-compile" in markdown.read_text(encoding="utf-8")


def test_cli_fails_on_a_malformed_report(tmp_path):
    reports_dir = tmp_path / "search"
    reports_dir.mkdir()
    (reports_dir / "broken.json").write_text("{}", encoding="utf-8")

    result = _run(
        [
            sys.executable,
            str(PERF_REPORT_SCRIPT),
            "--reports-dir",
            str(reports_dir),
            "--output",
            str(tmp_path / "summary.json"),
        ]
    )

    assert result.returncode == 1
    assert "FAIL:" in result.stderr


def test_cli_fails_on_a_missing_reports_directory(tmp_path):
    result = _run(
        [
            sys.executable,
            str(PERF_REPORT_SCRIPT),
            "--reports-dir",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "summary.json"),
        ]
    )

    assert result.returncode == 1
    assert "not found" in result.stderr
