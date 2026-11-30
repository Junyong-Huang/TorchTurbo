#!/usr/bin/env python3
"""Resolve the LingBot-VLA-V2 GPU parallel-degree search space.

The tool reads ``configs/perf/lingbot_vla_v2_6b_gpu.yaml`` and prints the
baseline topology, the candidate grid and the benchmark command for each
candidate. It never launches a run: the grid is executed on the GPU cluster
by the L3 acceptance command, one candidate at a time.

``--check`` additionally asserts that the baseline still resolves to the L3
acceptance command (FSDP2 shard 16, bf16, activation checkpointing,
``torch.compile``, 2048 tokens). The check runs on a laptop CPU because it
only reads the checkpoint config, never the 28 GB weights.

Exit codes: ``0`` the profile resolves, ``1`` the profile is invalid or the
``--check`` assertions fail.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# This resolver prints machine-readable JSON on stdout. The package
# auto-discovery warning for unrelated models would corrupt it, so
# logging is muted before torchturbo is imported.
logging.disable(logging.WARNING)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.models.lingbot_vla_v2_6b.perf_config import (  # noqa: E402
    BASELINE_REPORT_PATH,
    SEARCH_REPORT_DIR,
    PerfPlan,
    load_perf_plan,
)

# The L3 acceptance command from the adaptation brief. The check keeps the
# checked-in profile from drifting away from it.
ACCEPTANCE_COMMAND = (
    "bash scripts/bench/lingbot_vla_v2_6b.sh --fsdp-shard 16 --bf16"
    " --grad-checkpoint --use-compile --seq-len 2048"
    f" --report {BASELINE_REPORT_PATH}"
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve the LingBot-VLA-V2 GPU performance profile."
    )
    parser.add_argument(
        "--config",
        default="configs/perf/lingbot_vla_v2_6b_gpu.yaml",
        help="Path to the GPU performance profile YAML.",
    )
    parser.add_argument(
        "--report",
        default=BASELINE_REPORT_PATH,
        help="Report path used in the printed baseline command.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert that the baseline matches the L3 acceptance command.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the resolved profile as JSON.",
    )
    parser.add_argument(
        "--emit-commands",
        action="store_true",
        help="Print one benchmark command per search candidate.",
    )
    return parser.parse_args(argv)


def _check_baseline(plan: PerfPlan, report_path: str) -> None:
    """Assert the baseline topology against the L3 acceptance command.

    Raises:
        AssertionError: If the baseline or any reference switch drifts.
    """
    baseline = plan.baseline_candidate()
    assert baseline.fsdp2_shard_degree == 16, baseline
    assert baseline.activation_checkpointing, baseline
    assert baseline.use_compile, baseline
    assert plan.workload.seq_len == 2048, plan.workload
    assert plan.workload.dtype == "bfloat16", plan.workload
    assert plan.topology.sp_size == 1, plan.topology
    assert plan.topology.ep_size == 1, plan.topology
    command = plan.bench_command(baseline, report_path)
    assert command == ACCEPTANCE_COMMAND, (
        f"baseline command drifted:\n  got:      {command}\n"
        f"  expected: {ACCEPTANCE_COMMAND}"
    )


def _print_summary(plan: PerfPlan, report_path: str) -> None:
    baseline = plan.baseline_candidate()
    workload = plan.workload
    topology = plan.topology
    print(
        "baseline:"
        f" name={baseline.name}"
        f" fsdp2_shard_degree={baseline.fsdp2_shard_degree}"
        f" activation_checkpointing={int(baseline.activation_checkpointing)}"
        f" use_compile={int(baseline.use_compile)}"
    )
    print(
        "workload:"
        f" seq_len={workload.seq_len}"
        f" dtype={workload.dtype}"
        f" sp_size={topology.sp_size}"
        f" ep_size={topology.ep_size}"
        f" world_size={topology.world_size}"
    )
    print(
        f"search: {len(plan.search_candidates())} candidates"
        f" world_size={plan.search.world_size}"
    )
    print(f"baseline command: {plan.bench_command(baseline, report_path)}")


def _print_commands(plan: PerfPlan) -> None:
    for candidate in plan.search_candidates():
        report_path = f"{SEARCH_REPORT_DIR}/{candidate.name}.json"
        print(plan.bench_command(candidate, report_path))


def main(argv: list[str] | None = None) -> int:
    """Resolve the profile and return the process exit code."""
    args = _parse_args(argv)
    try:
        plan = load_perf_plan(args.config)
    except (FileNotFoundError, ValueError) as error:
        print(f"FAIL: invalid performance profile: {error}")
        return 1

    if args.check:
        try:
            _check_baseline(plan, args.report)
        except AssertionError as error:
            print(f"FAIL: {error}")
            return 1

    if args.json:
        payload = {
            **plan.to_dict(),
            "candidates": [
                candidate.to_dict() for candidate in plan.search_candidates()
            ],
            "baseline_command": plan.bench_command(
                plan.baseline_candidate(), args.report
            ),
            "check_passed": args.check,
        }
        if args.emit_commands:
            payload["commands"] = [
                plan.bench_command(
                    candidate,
                    f"{SEARCH_REPORT_DIR}/{candidate.name}.json",
                )
                for candidate in plan.search_candidates()
            ]
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    _print_summary(plan, args.report)
    if args.emit_commands:
        _print_commands(plan)
    if args.check:
        print("check: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
