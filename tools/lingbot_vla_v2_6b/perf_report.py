#!/usr/bin/env python3
"""Rank LingBot-VLA-V2 GPU search reports into one performance summary.

The parallel-degree search runs one benchmark per candidate and each run
writes a JSON report under ``reports/perf/search/``. This tool reads those
reports, orders the candidates by median step time, computes the speedup
against the baseline topology and renders an optional markdown table.

The tool only reads local reports and runs on a laptop CPU; it never launches
a benchmark. Trace files written next to a report (``*.trace.json``) are
ignored.

Exit codes: ``0`` the summary was written, ``1`` the inputs are invalid or
missing.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Reports and traces are machine-readable; mute the package auto-discovery
# warning before torchturbo is imported.
logging.disable(logging.WARNING)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.models.lingbot_vla_v2_6b.perf_config import (  # noqa: E402
    BASELINE_REPORT_PATH,
    PerfCandidate,
)

SUMMARY_SCHEMA_VERSION = 1
DEFAULT_REPORTS_DIR = "reports/perf/search"
DEFAULT_OUTPUT_PATH = "reports/perf/lingbot_vla_v2_6b_summary.json"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank LingBot-VLA-V2 GPU benchmark reports."
    )
    parser.add_argument(
        "--reports-dir",
        default=DEFAULT_REPORTS_DIR,
        help="Directory with one JSON report per search candidate.",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help=f"Baseline report path (for example {BASELINE_REPORT_PATH}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Destination JSON summary.",
    )
    parser.add_argument(
        "--markdown",
        default=None,
        help="Optional markdown table destination.",
    )
    return parser.parse_args(argv)


def _require(report: dict[str, Any], path: str) -> None:
    """Validate the fields the ranking reads."""
    try:
        candidate = PerfCandidate(
            fsdp2_shard_degree=int(report["topology"]["fsdp2_shard_degree"]),
            activation_checkpointing=bool(
                report["workload"]["activation_checkpointing"]
            ),
            use_compile=bool(report["workload"]["use_compile"]),
        )
        report["steps"]["step_time_ms"]["median_ms"]
        report["steps"]["step_time_ms"]["p90_ms"]
        report["steps"]["tokens_per_second"]
        report["model"]["key"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: missing or invalid field {error}") from error
    # Touch the candidate so an invalid shard degree surfaces here, not later.
    _ = candidate.name


def _entry(report: dict[str, Any]) -> dict[str, Any]:
    candidate = PerfCandidate(
        fsdp2_shard_degree=int(report["topology"]["fsdp2_shard_degree"]),
        activation_checkpointing=bool(
            report["workload"]["activation_checkpointing"]
        ),
        use_compile=bool(report["workload"]["use_compile"]),
    )
    step_time = report["steps"]["step_time_ms"]
    mfu = report.get("mfu") or {}
    return {
        "name": candidate.name,
        "fsdp2_shard_degree": candidate.fsdp2_shard_degree,
        "activation_checkpointing": candidate.activation_checkpointing,
        "use_compile": candidate.use_compile,
        "step_time_ms_median": float(step_time["median_ms"]),
        "step_time_ms_p90": float(step_time["p90_ms"]),
        "tokens_per_second": float(report["steps"]["tokens_per_second"]),
        "mfu": mfu.get("mfu"),
        "parameters": mfu.get("parameters"),
    }


def load_reports(reports_dir: str | Path) -> list[dict[str, Any]]:
    """Load every candidate report from a directory.

    Args:
        reports_dir: Directory holding the benchmark reports.

    Returns:
        The parsed reports, with the source path recorded under ``_path``.

    Raises:
        FileNotFoundError: If the directory does not exist.
        ValueError: If a file is not a JSON object or misses a read field.
    """
    directory = Path(reports_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"reports directory not found: {directory}")
    reports: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith(".trace.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: invalid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: report must be a JSON object")
        _require(payload, str(path))
        payload["_path"] = str(path)
        reports.append(payload)
    return reports


def summarize_reports(
    reports: list[dict[str, Any]],
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank reports by median step time and compute baseline speedups.

    Args:
        reports: Candidate reports.
        baseline: Optional baseline report used for the speedup column.

    Returns:
        The summary with ``baseline``, ``best`` and ordered ``candidates``.

    Raises:
        ValueError: If the list is empty, mixes model keys, or repeats a
            candidate.
    """
    if not reports:
        raise ValueError("at least one report is required")
    for report in reports:
        _require(report, report.get("_path", "<memory>"))
    model_keys = {report["model"]["key"] for report in reports}
    if len(model_keys) != 1:
        raise ValueError(
            f"reports mix model keys: {sorted(model_keys)}"
        )

    entries = [_entry(report) for report in reports]
    names = [entry["name"] for entry in entries]
    if len(set(names)) != len(names):
        duplicates = sorted(
            {name for name in names if names.count(name) > 1}
        )
        raise ValueError(f"duplicate candidates: {duplicates}")
    entries.sort(key=lambda entry: (entry["step_time_ms_median"], entry["name"]))

    baseline_entry = None
    baseline_ms = None
    if baseline is not None:
        baseline_entry = _entry(baseline)
        baseline_ms = baseline_entry["step_time_ms_median"]

    for entry in entries:
        entry["speedup_vs_baseline"] = (
            baseline_ms / entry["step_time_ms_median"]
            if baseline_ms is not None
            else None
        )

    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "model": {"key": model_keys.pop()},
        "baseline": baseline_entry,
        "best": entries[0],
        "count": len(entries),
        "candidates": entries,
    }


def _format_mfu(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"


def _format_speedup(value: Any) -> str:
    return f"{value:.2f}x" if isinstance(value, (int, float)) else "n/a"


def render_markdown(summary: dict[str, Any]) -> str:
    """Render the ranking summary as a markdown table."""
    lines = [
        f"# {summary['model']['key']} GPU search summary",
        "",
        f"Candidates: {summary['count']}",
        "",
        "| Rank | Candidate | Median step (ms) | p90 (ms) | Tokens/s | MFU | Speedup |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, entry in enumerate(summary["candidates"], 1):
        lines.append(
            f"| {rank} | {entry['name']} | "
            f"{entry['step_time_ms_median']:.3f} | "
            f"{entry['step_time_ms_p90']:.3f} | "
            f"{entry['tokens_per_second']:.1f} | "
            f"{_format_mfu(entry['mfu'])} | "
            f"{_format_speedup(entry['speedup_vs_baseline'])} |"
        )
    best = summary["best"]
    lines.extend(
        [
            "",
            f"Best: {best['name']} "
            f"({best['step_time_ms_median']:.3f} ms, "
            f"{best['tokens_per_second']:.1f} tokens/s)",
        ]
    )
    return "\n".join(lines) + "\n"


def _write(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    """Write the search summary and return the process exit code."""
    args = _parse_args(argv)
    try:
        reports = load_reports(args.reports_dir)
        baseline = None
        if args.baseline is not None:
            baseline_path = Path(args.baseline)
            try:
                baseline = json.loads(
                    baseline_path.read_text(encoding="utf-8")
                )
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"baseline report not found: {baseline_path}"
                ) from error
            _require(baseline, str(baseline_path))
        summary = summarize_reports(reports, baseline)
    except (FileNotFoundError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    destination = _write(
        args.output, json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(f"summary: {destination}")
    if args.markdown is not None:
        markdown = _write(args.markdown, render_markdown(summary))
        print(f"markdown: {markdown}")
    best = summary["best"]
    print(
        f"best: {best['name']}"
        f" median_step_ms={best['step_time_ms_median']:.3f}"
        f" tokens_per_second={best['tokens_per_second']:.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
