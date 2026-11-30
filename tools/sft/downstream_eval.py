"""Downstream evaluation for the LingBot-VLA-V2 short SFT run.

The CPU verification path cannot run the official RoboTwin success-rate
evaluation, so the downstream signal is the action chunk predicted by the
official Euler sampler on held-out synthetic samples:

* ``action_mae`` / ``action_mse``: sampled action chunk against the
  ground-truth action chunk over the supervised action elements,
* ``flow_matching_mse``: the official flow-matching velocity loss at a fixed
  noise/time,
* ``language_ce``: the masked causal cross-entropy of the SFT objective.

The TorchTurbo path and the official reference path in
``_official_eval_reference.py`` compute the same metrics from independent
code, so the verification script can (a) check that they agree and (b) use the
reference implementation at the initial weights as the official baseline.

Held-out samples are synthetic VLA samples whose indices start at
``EVAL_SAMPLE_OFFSET``; the short SFT run only sees indices ``0..num_samples``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
_TOOL_DIR = Path(__file__).resolve().parent
for _path in (_REPO_SRC, _TOOL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _official_eval_reference import (  # noqa: E402
    flow_matching_mse,
    language_cross_entropy as reference_language_cross_entropy,
    sample_actions,
    suffix_velocity,
)
from smoke_data import make_sample  # noqa: E402
from torchturbo.models.lingbot_vla_v2_6b.convergence import (  # noqa: E402
    CheckResult,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_data import (  # noqa: E402
    LingbotVLAV2SFTCollator,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_loss import (  # noqa: E402
    language_cross_entropy,
)

EVAL_SAMPLE_COUNT = 8
EVAL_SAMPLE_OFFSET = 100
DEFAULT_ATOL = 1e-5
METRIC_NAMES = (
    "action_mae",
    "action_mse",
    "flow_matching_mse",
    "language_ce",
)


@dataclass(frozen=True)
class EvalMetrics:
    """Downstream metrics of one model state and one metric path."""

    action_mae: float
    action_mse: float
    flow_matching_mse: float
    language_ce: float

    def as_dict(self) -> dict[str, float]:
        """Return the metrics as a JSON-ready mapping."""
        return {name: float(getattr(self, name)) for name in METRIC_NAMES}


@dataclass(frozen=True)
class EvalBatch:
    """One held-out sample plus its fixed flow-matching noise/time."""

    batch: dict[str, torch.Tensor]
    noise: torch.Tensor
    time: torch.Tensor


@dataclass(frozen=True)
class Evaluation:
    """Turbo and official reference metrics for the same model state.

    Attributes:
        turbo: Metrics from the TorchTurbo action head.
        reference: Metrics from the transcribed official implementation.
        num_samples: Number of held-out samples.
        num_steps: Configured flow-matching integration steps.
        euler_steps: Steps the official Euler loop actually executed.
    """

    turbo: EvalMetrics
    reference: EvalMetrics
    num_samples: int
    num_steps: int
    euler_steps: int

    def agreement(self) -> dict[str, float]:
        """Return the absolute Turbo/reference difference per metric."""
        return {
            name: abs(
                getattr(self.turbo, name) - getattr(self.reference, name)
            )
            for name in METRIC_NAMES
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the evaluation as a JSON-ready mapping."""
        return {
            "num_samples": self.num_samples,
            "num_steps": self.num_steps,
            "euler_steps": self.euler_steps,
            "turbo": self.turbo.as_dict(),
            "reference": self.reference.as_dict(),
            "agreement": self.agreement(),
        }


def build_eval_batches(
    config: Any,
    collator: LingbotVLAV2SFTCollator,
    *,
    count: int = EVAL_SAMPLE_COUNT,
    offset: int = EVAL_SAMPLE_OFFSET,
    seed: int = 0,
) -> list[EvalBatch]:
    """Build the held-out evaluation samples with fixed flow targets.

    Args:
        config: Truncated VLA config supplying the action widths and image
            geometry.
        collator: SFT collator that encodes one sample into model inputs.
        count: Number of held-out samples.
        offset: First synthetic sample index; the training run uses ``0``.
        seed: Run seed mixed into the per-sample flow target.

    Returns:
        One batch per held-out sample, each with its fixed noise/time.
    """
    batches = []
    for index in range(offset, offset + count):
        sample = make_sample(config, index, image_size=config.image_size)
        generator = torch.Generator().manual_seed(seed * 1000 + index)
        noise = torch.randn(
            (1, config.chunk_size, config.max_action_dim),
            generator=generator,
        )
        time = torch.rand((1,), generator=generator)
        batches.append(
            EvalBatch(
                batch=collator([sample]),
                noise=noise,
                time=time,
            )
        )
    return batches


def _move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    moved = {}
    for key, value in batch.items():
        if value.is_floating_point():
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device=device)
    return moved


def _turbo_sample_actions(
    head: Any,
    state: torch.Tensor,
    noise: torch.Tensor,
    num_steps: int,
) -> tuple[torch.Tensor, int]:
    """Run the official Euler loop through the TorchTurbo action head."""
    dt = torch.tensor(
        -1.0 / num_steps, dtype=noise.dtype, device=noise.device
    )
    x_t = noise
    time = torch.tensor(1.0, dtype=noise.dtype, device=noise.device)
    steps = 0
    while time >= -dt / 2:
        steps += 1
        suffix = head.embed_suffix(
            state, x_t, time.expand(noise.shape[0])
        )
        velocity = head.projections.action_out_proj(
            suffix.embs[:, -head.chunk_size :]
        )
        x_t = x_t + dt * velocity
        time = time + dt
    return x_t, steps


def _action_errors(
    predicted: torch.Tensor,
    target: torch.Tensor,
    actions_mask: torch.Tensor,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the masked MAE and MSE over the supervised action elements."""
    difference = (
        predicted[:, :, :action_dim] - target[:, :, :action_dim]
    )
    mask = actions_mask[:, :, :action_dim].to(difference.dtype)
    count = mask.sum().clamp(min=1)
    return (
        (difference.abs() * mask).sum() / count,
        (difference.square() * mask).sum() / count,
    )


def _evaluate_sample(
    model: Any,
    head: Any,
    item: EvalBatch,
    *,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Evaluate one held-out sample through both metric paths."""
    batch = _move_batch(item.batch, device, dtype)
    noise = item.noise.to(device=device, dtype=dtype)
    time = item.time.to(device=device, dtype=dtype)
    state = batch["state"]
    actions = batch["actions"]
    actions_mask = batch["actions_mask"]

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
    )
    language_turbo, _ = language_cross_entropy(
        outputs.logits, batch["labels"]
    )
    language_reference = reference_language_cross_entropy(
        outputs.logits, batch["labels"]
    )

    head_output = head(
        state,
        actions,
        noise=noise,
        time=time,
        actions_mask=actions_mask,
    )
    time_expanded = time[:, None, None]
    noisy_actions = time_expanded * noise + (1 - time_expanded) * actions
    reference_velocity = suffix_velocity(
        state,
        noisy_actions,
        time,
        head.projections,
        chunk_size=head.chunk_size,
    )
    flow_turbo = head_output["loss"]
    flow_reference = flow_matching_mse(
        reference_velocity,
        noise,
        actions,
        action_dim=head.action_dim,
        actions_mask=actions_mask,
    )

    sampled_turbo, turbo_steps = _turbo_sample_actions(
        head, state, noise, num_steps
    )
    sampled_reference, reference_steps = sample_actions(
        state,
        noise,
        head.projections,
        num_steps=num_steps,
        chunk_size=head.chunk_size,
    )
    if not turbo_steps == reference_steps == num_steps:
        raise ValueError(
            "Euler loops disagree: turbo="
            f"{turbo_steps}, reference={reference_steps}, expected={num_steps}"
        )

    mae_turbo, mse_turbo = _action_errors(
        sampled_turbo, actions, actions_mask, head.action_dim
    )
    mae_reference, mse_reference = _action_errors(
        sampled_reference, actions, actions_mask, head.action_dim
    )
    turbo = {
        "action_mae": float(mae_turbo),
        "action_mse": float(mse_turbo),
        "flow_matching_mse": float(flow_turbo),
        "language_ce": float(language_turbo),
    }
    reference = {
        "action_mae": float(mae_reference),
        "action_mse": float(mse_reference),
        "flow_matching_mse": float(flow_reference),
        "language_ce": float(language_reference),
    }
    return turbo, reference, turbo_steps


def evaluate(
    model: Any,
    batches: list[EvalBatch],
    *,
    num_steps: int,
    dtype: torch.dtype,
) -> Evaluation:
    """Evaluate one model state through the Turbo and reference paths.

    Args:
        model: VLA model with the flow-matching action head.
        batches: Held-out samples built by :func:`build_eval_batches`.
        num_steps: Flow-matching integration steps (``config.num_steps``).
        dtype: Model dtype.

    Returns:
        The averaged metrics of both paths and the Euler step count.

    Raises:
        ValueError: If the two Euler loops execute a different step count.
    """
    if not batches:
        raise ValueError("evaluation needs at least one held-out batch")
    head = model.model.action_head
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    turbo_totals = {name: 0.0 for name in METRIC_NAMES}
    reference_totals = {name: 0.0 for name in METRIC_NAMES}
    euler_steps = 0
    try:
        with torch.no_grad():
            for item in batches:
                turbo, reference, steps = _evaluate_sample(
                    model,
                    head,
                    item,
                    device=device,
                    dtype=dtype,
                    num_steps=num_steps,
                )
                for name in METRIC_NAMES:
                    turbo_totals[name] += turbo[name]
                    reference_totals[name] += reference[name]
                euler_steps = steps
    finally:
        model.train(was_training)

    count = len(batches)
    return Evaluation(
        turbo=EvalMetrics(
            **{name: value / count for name, value in turbo_totals.items()}
        ),
        reference=EvalMetrics(
            **{name: value / count for name, value in reference_totals.items()}
        ),
        num_samples=count,
        num_steps=num_steps,
        euler_steps=euler_steps,
    )


def reference_agreement_checks(
    agreement: dict[str, float],
    *,
    atol: float,
    label: str,
) -> tuple[CheckResult, ...]:
    """Build one Turbo/reference agreement check per metric.

    Args:
        agreement: Maximum Turbo/reference difference per metric.
        atol: Maximum accepted difference.
        label: Eval set label used in the check names.

    Returns:
        One check per metric.
    """
    checks = []
    for name in METRIC_NAMES:
        difference = agreement[name]
        checks.append(
            CheckResult(
                name=f"{label} {name} reference agreement",
                passed=difference <= atol,
                detail=f"{difference:.3e} <= {atol:.3e}",
            )
        )
    return tuple(checks)


def improvement_checks(
    baseline: EvalMetrics,
    trained: EvalMetrics,
    *,
    label: str,
) -> tuple[CheckResult, ...]:
    """Build the baseline-to-trained improvement checks.

    The flow-matching loss is the official action objective and a proper
    scoring rule, so it is gated. The sampled action MAE/MSE are reported but
    not gated: a sample drawn from the action marginal is compared against the
    paired ground-truth action, which is not monotone in model quality.

    Args:
        baseline: Official reference metrics at the initial weights.
        trained: TorchTurbo metrics after the short SFT run.
        label: Eval set label used in the check names.

    Returns:
        The flow-matching loss and language cross-entropy checks.
    """
    return (
        CheckResult(
            name=f"{label} flow-matching MSE improvement",
            passed=trained.flow_matching_mse < baseline.flow_matching_mse,
            detail=(
                f"{trained.flow_matching_mse:.6f} < "
                f"{baseline.flow_matching_mse:.6f}"
            ),
        ),
        CheckResult(
            name=f"{label} language CE improvement",
            passed=trained.language_ce < baseline.language_ce,
            detail=(
                f"{trained.language_ce:.6f} < {baseline.language_ce:.6f}"
            ),
        ),
    )


__all__ = [
    "DEFAULT_ATOL",
    "EVAL_SAMPLE_COUNT",
    "EVAL_SAMPLE_OFFSET",
    "EvalBatch",
    "EvalMetrics",
    "Evaluation",
    "METRIC_NAMES",
    "build_eval_batches",
    "evaluate",
    "improvement_checks",
    "reference_agreement_checks",
]
