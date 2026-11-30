"""Convergence analysis and short SFT run tests for LingBot-VLA-V2 6B.

The unit tests pin the curve arithmetic: leading/trailing window means, the
relative drop, the smoothed slope and the per-series thresholds. The
end-to-end tests run the real CPU convergence tool on the truncated 2-layer
profile, so they fail if the short SFT loop stops decreasing the loss or if
the tool stops writing its curve and markdown report.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from torchturbo.models.lingbot_vla_v2_6b.convergence import (
    ConvergenceCriteria,
    assess_convergence,
    summarize_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "sft" / "convergence.py"


def test_decreasing_curve_trend() -> None:
    trend = summarize_curve("total", [8.0, 7.0, 6.0, 5.0], window=2)

    assert trend.name == "total"
    assert trend.first_mean == pytest.approx(7.5)
    assert trend.last_mean == pytest.approx(5.5)
    assert trend.relative_drop == pytest.approx(2.0 / 7.5)
    assert trend.slope < 0.0


def test_window_is_clamped_to_half_the_curve() -> None:
    trend = summarize_curve("total", [10.0, 9.0, 8.0, 7.0], window=100)

    assert trend.first_mean == pytest.approx(9.5)
    assert trend.last_mean == pytest.approx(7.5)


def test_flat_curve_fails_the_drop_check_only() -> None:
    curve = {"total": [5.0] * 20, "language": [4.0] * 20}
    report = assess_convergence(
        curve, ConvergenceCriteria(window=5, min_relative_drop=0.1)
    )

    assert not report.passed
    assert {check.name for check in report.failed_checks()} == {
        "total relative drop",
        "language relative drop",
    }
    assert all(
        check.passed
        for check in report.checks
        if check.name.endswith("slope")
    )


def test_rising_action_curve_fails_both_action_checks() -> None:
    curve = {
        "total": [8.0, 7.0, 6.0, 5.0],
        "action": [1.0, 1.05, 1.1, 1.15],
    }
    report = assess_convergence(
        curve, ConvergenceCriteria(window=2, min_relative_drop=0.1)
    )

    assert not report.passed
    assert {check.name for check in report.failed_checks()} == {
        "action relative drop",
        "action slope",
    }
    action_trend = report.trends[-1]
    assert action_trend.name == "action"
    assert action_trend.relative_drop < 0.0
    assert action_trend.slope > 0.0


def test_action_threshold_is_independent_of_the_language_threshold() -> None:
    curve = {
        "total": [8.0, 7.0, 6.0, 5.0],
        "language": [7.0, 6.0, 5.0, 4.0],
        "action": [1.00, 0.99, 0.98, 0.97],
    }
    relaxed = assess_convergence(
        curve,
        ConvergenceCriteria(
            window=2,
            min_relative_drop=0.1,
            action_min_relative_drop=0.01,
        ),
    )
    strict = assess_convergence(
        curve,
        ConvergenceCriteria(
            window=2,
            min_relative_drop=0.1,
            action_min_relative_drop=0.05,
        ),
    )

    assert relaxed.passed
    assert not strict.passed
    assert [check.name for check in strict.failed_checks()] == [
        "action relative drop"
    ]


def test_missing_total_series_is_rejected() -> None:
    with pytest.raises(ValueError, match="total"):
        assess_convergence({"language": [4.0, 3.0, 2.0, 1.0]})


def test_single_step_curve_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least two steps"):
        summarize_curve("total", [1.0])


def test_non_finite_loss_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        summarize_curve("total", [1.0, math.nan, 0.5])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"min_relative_drop": -0.1},
        {"min_relative_drop": 1.5},
        {"action_min_relative_drop": 2.0},
    ],
)
def test_invalid_criteria_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ConvergenceCriteria(**kwargs)


def test_cli_verifies_the_short_sft_curve(tmp_path: Path) -> None:
    report = tmp_path / "convergence.md"
    curve_path = tmp_path / "convergence.json"
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--steps",
            "120",
            "--window",
            "20",
            "--report",
            str(report),
            "--json",
            str(curve_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(curve_path.read_text(encoding="utf-8"))
    assert data["verdict"] == "PASS"
    assert data["setup"]["steps"] == 120
    assert data["setup"]["layers"] == 2
    assert len(data["curve"]["total"]) == 120
    for name in ("total", "language", "action"):
        assert all(math.isfinite(value) for value in data["curve"][name])
    assert data["checks"]
    assert all(check["passed"] for check in data["checks"])
    assert "CONVERGENCE PASS" in result.stdout

    markdown = report.read_text(encoding="utf-8")
    assert "## Loss curve" in markdown
    assert "## Verdict" in markdown
    assert "PASS: short SFT convergence" in markdown


def test_cli_reports_a_failed_curve(tmp_path: Path) -> None:
    report = tmp_path / "convergence.md"
    curve_path = tmp_path / "convergence.json"
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--steps",
            "6",
            "--window",
            "1",
            "--min-relative-drop",
            "0.99",
            "--report",
            str(report),
            "--json",
            str(curve_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    data = json.loads(curve_path.read_text(encoding="utf-8"))
    assert data["verdict"] == "FAIL"
    assert any(not check["passed"] for check in data["checks"])
    assert "CONVERGENCE FAIL" in result.stdout
