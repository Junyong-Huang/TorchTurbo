"""Convergence analysis for the LingBot-VLA-V2 short SFT run.

The CPU verification path runs a short SFT pass on the truncated 2-layer
profile and records the total, language and flow-matching action losses at
every optimizer step. This module turns those series into the evidence the
verification script needs:

* a moving average removes the step-to-step noise of batch-1 SGD,
* the leading and trailing window means give the relative loss drop,
* a least-squares slope on the smoothed curve checks that the trend is
  negative rather than a single lucky last step.

The arithmetic lives here, apart from the training loop, so it can be checked
without building the model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

DEFAULT_WINDOW = 10
DEFAULT_MIN_RELATIVE_DROP = 0.10

# Series that the short SFT run records. ``action`` carries its own threshold
# because the flow-matching term is noisier than the language cross-entropy.
CURVE_SERIES = ("total", "language", "action")
ACTION_SERIES = "action"


@dataclass(frozen=True)
class CurveTrend:
    """Smoothed trend of one recorded loss series.

    Attributes:
        name: Series name, e.g. ``total``.
        first_mean: Mean of the leading window.
        last_mean: Mean of the trailing window.
        slope: Least-squares slope per step of the moving-average curve.
        relative_drop: ``(first_mean - last_mean) / abs(first_mean)``.
    """

    name: str
    first_mean: float
    last_mean: float
    slope: float
    relative_drop: float


@dataclass(frozen=True)
class ConvergenceCriteria:
    """Thresholds applied to every recorded loss series.

    Attributes:
        window: Leading and trailing mean window, in optimizer steps.
        min_relative_drop: Required relative drop of the total and language
            losses.
        action_min_relative_drop: Required relative drop of the action loss.
            Zero by default: the flow-matching term only has to improve.
    """

    window: int = DEFAULT_WINDOW
    min_relative_drop: float = DEFAULT_MIN_RELATIVE_DROP
    action_min_relative_drop: float = 0.0

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be positive, got {self.window}")
        for name, value in (
            ("min_relative_drop", self.min_relative_drop),
            ("action_min_relative_drop", self.action_min_relative_drop),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def min_drop_for(self, name: str) -> float:
        """Return the required relative drop for one series."""
        if name == ACTION_SERIES:
            return self.action_min_relative_drop
        return self.min_relative_drop


@dataclass(frozen=True)
class CheckResult:
    """One pass/fail convergence or evaluation check."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConvergenceReport:
    """Trends and checks derived from one short SFT run."""

    trends: tuple[CurveTrend, ...]
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        """Whether every convergence check passed."""
        return all(check.passed for check in self.checks)

    def failed_checks(self) -> tuple[CheckResult, ...]:
        """Return the checks that did not pass."""
        return tuple(check for check in self.checks if not check.passed)


def _moving_average(values: Sequence[float], window: int) -> list[float]:
    if window == 1:
        return list(values)
    return [
        fmean(values[index : index + window])
        for index in range(len(values) - window + 1)
    ]


def _least_squares_slope(values: Sequence[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    mean_x = (count - 1) / 2
    mean_y = fmean(values)
    numerator = sum(
        (index - mean_x) * (value - mean_y)
        for index, value in enumerate(values)
    )
    denominator = sum((index - mean_x) ** 2 for index in range(count))
    return numerator / denominator


def summarize_curve(
    name: str, values: Sequence[float], *, window: int = DEFAULT_WINDOW
) -> CurveTrend:
    """Summarize one loss series with a moving average and window means.

    Args:
        name: Series name used in error messages and reports.
        values: Per-step loss values, one per optimizer step.
        window: Moving-average and mean window. Clamped to half the series
            length so the leading and trailing windows never overlap.

    Returns:
        The trend of the series.

    Raises:
        ValueError: If the series has fewer than two steps, a non-positive
            window, or a non-finite value.
    """
    series = tuple(float(value) for value in values)
    if len(series) < 2:
        raise ValueError(
            f"{name} curve needs at least two steps, got {len(series)}"
        )
    if window < 1:
        raise ValueError(f"{name} window must be positive, got {window}")
    for step, value in enumerate(series):
        if not math.isfinite(value):
            raise ValueError(
                f"{name} curve has a non-finite loss at step {step + 1}: "
                f"{value}"
            )
    window = max(1, min(window, len(series) // 2))
    first_mean = fmean(series[:window])
    last_mean = fmean(series[-window:])
    slope = _least_squares_slope(_moving_average(series, window))
    if first_mean == 0.0:
        relative_drop = 0.0
    else:
        relative_drop = (first_mean - last_mean) / abs(first_mean)
    return CurveTrend(
        name=name,
        first_mean=first_mean,
        last_mean=last_mean,
        slope=slope,
        relative_drop=relative_drop,
    )


def assess_convergence(
    curve: Mapping[str, Sequence[float]],
    criteria: ConvergenceCriteria = ConvergenceCriteria(),
) -> ConvergenceReport:
    """Assess a short SFT loss curve against the convergence thresholds.

    Args:
        curve: Mapping from series name to per-step losses. ``total`` is
            required; ``language`` and ``action`` are checked when present.
        criteria: Windows and thresholds applied to every series.

    Returns:
        The per-series trends and a drop check plus a slope check per series.

    Raises:
        ValueError: If ``total`` is missing, a series is too short, or a value
            is not finite.
    """
    if "total" not in curve:
        raise ValueError("curve must include the 'total' series")
    trends = []
    checks = []
    for name in CURVE_SERIES:
        if name not in curve:
            continue
        trend = summarize_curve(name, curve[name], window=criteria.window)
        trends.append(trend)
        min_drop = criteria.min_drop_for(name)
        drop_passed = trend.relative_drop >= min_drop
        checks.append(
            CheckResult(
                name=f"{name} relative drop",
                passed=drop_passed,
                detail=(
                    f"{trend.relative_drop:.4f} >= {min_drop:.4f}"
                    f" (first={trend.first_mean:.6f},"
                    f" last={trend.last_mean:.6f})"
                ),
            )
        )
        slope_passed = trend.slope <= 0.0
        checks.append(
            CheckResult(
                name=f"{name} slope",
                passed=slope_passed,
                detail=f"{trend.slope:.6f} <= 0.000000",
            )
        )
    return ConvergenceReport(trends=tuple(trends), checks=tuple(checks))


__all__ = [
    "ACTION_SERIES",
    "CURVE_SERIES",
    "ConvergenceCriteria",
    "ConvergenceReport",
    "CheckResult",
    "CurveTrend",
    "assess_convergence",
    "summarize_curve",
]
