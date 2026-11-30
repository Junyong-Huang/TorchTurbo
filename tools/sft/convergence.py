#!/usr/bin/env python3
"""Short SFT convergence run for LingBot-VLA-V2 6B.

The verification script starts from the CPU smoke profile
(``configs/sft/lingbot_vla_v2_6b_smoke.yaml``: truncated 2-layer text stack,
1-layer vision tower, fp32, eager attention, eager token-MoE, no compile,
single process), trains it for a short optimizer budget on the synthetic
``camera_wrist_right`` VLA samples, and records the total, language and
flow-matching action losses at every step.

Unlike the one-pass smoke run, the flow-matching noise and time of each
synthetic sample are fixed before the loop, so every epoch regresses the same
targets and the curve measures optimization rather than resampled noise. The
run then summarizes the curve through
:mod:`torchturbo.models.lingbot_vla_v2_6b.convergence` and fails unless every
recorded series drops and trends down.

With ``--eval`` the run also evaluates held-out synthetic samples before and
after the short SFT: the action chunk sampled with the official Euler loop,
the flow-matching loss and the language cross-entropy. ``--baseline official``
computes the baseline with the transcribed official implementation at the
initial weights and checks that the TorchTurbo path agrees, so the report
compares the adapted model against the official metric path.

The 28 GB checkpoint is never downloaded. The run is the CPU-truncated
protocol; the full GPU profile needs the cluster resource approval and the
GPU SFT profile that the adaptation records as a known limitation.

Exit codes: ``0`` verification passed, ``1`` a convergence or eval check
failed, ``2`` the profile or arguments are invalid.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import transformers

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
_TOOL_DIR = Path(__file__).resolve().parent
for _path in (_REPO_SRC, _TOOL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from downstream_eval import (  # noqa: E402
    EVAL_SAMPLE_COUNT,
    EVAL_SAMPLE_OFFSET,
    METRIC_NAMES,
    Evaluation,
    build_eval_batches,
    evaluate,
    improvement_checks,
    reference_agreement_checks,
)
from smoke_data import SyntheticVLATokenizer, build_dataset  # noqa: E402
from torchturbo.models.lingbot_vla_v2_6b.convergence import (  # noqa: E402
    CheckResult,
    ConvergenceCriteria,
    ConvergenceReport,
    assess_convergence,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (  # noqa: E402
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_config import (  # noqa: E402
    LingbotVLAV2SFTConfig,
    load_sft_config,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_data import (  # noqa: E402
    LingbotVLAV2SFTCollator,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_loss import (  # noqa: E402
    LingbotVLAV2SFTLoss,
)

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
DEFAULT_STEPS = 120
DEFAULT_BATCH_SIZE = 2
DEFAULT_WINDOW = 20
DEFAULT_MIN_RELATIVE_DROP = 0.10
DEFAULT_REPORT = "reports/convergence/lingbot_vla_v2_6b.md"
DEFAULT_JSON = "reports/convergence/lingbot_vla_v2_6b.json"
DEFAULT_ATOL = 1e-5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LingBot-VLA-V2 short SFT convergence check."
    )
    parser.add_argument(
        "--config",
        default="configs/sft/lingbot_vla_v2_6b_smoke.yaml",
        help="Path to the SFT smoke YAML.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Optimizer step budget.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Samples per step.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=2,
        help="Truncated text layer count.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for the run."
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW,
        help="Leading/trailing mean window and moving-average width.",
    )
    parser.add_argument(
        "--min-relative-drop",
        type=float,
        default=DEFAULT_MIN_RELATIVE_DROP,
        help="Required relative drop of the total and language losses.",
    )
    parser.add_argument(
        "--action-min-relative-drop",
        type=float,
        default=0.0,
        help="Required relative drop of the flow-matching action loss.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run the held-out downstream evaluation before and after the "
        "short SFT.",
    )
    parser.add_argument(
        "--baseline",
        choices=("official",),
        default=None,
        help="Baseline for the downstream eval; only the official reference "
        "implementation is supported. Requires --eval.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=EVAL_SAMPLE_COUNT,
        help="Short SFT task sample count for the task eval.",
    )
    parser.add_argument(
        "--eval-offset",
        type=int,
        default=0,
        help="First short SFT task sample index for the task eval.",
    )
    parser.add_argument(
        "--held-out-samples",
        type=int,
        default=EVAL_SAMPLE_COUNT,
        help="Held-out synthetic sample count for the unseen eval.",
    )
    parser.add_argument(
        "--held-out-offset",
        type=int,
        default=EVAL_SAMPLE_OFFSET,
        help="First held-out synthetic sample index; must not overlap the "
        "task samples.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Flow-matching Euler steps; defaults to config.num_steps.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help="Maximum Turbo/reference metric difference for the eval.",
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT,
        help="Markdown report path; pass an empty string to skip it.",
    )
    parser.add_argument(
        "--json",
        default=DEFAULT_JSON,
        help="JSON curve path; pass an empty string to skip it.",
    )
    return parser.parse_args(argv)


def _override_profile(
    profile: LingbotVLAV2SFTConfig, args: argparse.Namespace
) -> LingbotVLAV2SFTConfig:
    model = profile.model
    training = profile.training
    if args.layers is not None:
        model = replace(model, num_layers=args.layers)
    if args.batch_size is not None:
        training = replace(training, batch_size=args.batch_size)
    if args.steps is not None:
        training = replace(training, max_steps=args.steps)
    return LingbotVLAV2SFTConfig(
        model=model, data=profile.data, training=training
    )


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


def _fixed_targets(
    count: int,
    *,
    chunk_size: int,
    max_action_dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, torch.Tensor]]:
    """Draw one fixed flow-matching noise/time pair per synthetic sample.

    Fixing the target per sample makes repeated epochs optimize the same
    regression problem, so the recorded curve reflects the optimizer rather
    than the noise draw.
    """
    targets = []
    for index in range(count):
        generator = torch.Generator().manual_seed(seed * 1000 + index)
        targets.append(
            {
                "noise": torch.randn(
                    (chunk_size, max_action_dim), generator=generator
                ).to(device=device, dtype=dtype),
                "time": torch.rand((1,), generator=generator).to(
                    device=device, dtype=dtype
                ),
            }
        )
    return targets


def _stack_targets(
    targets: list[dict[str, torch.Tensor]],
    indices: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    noise = torch.stack([targets[index]["noise"] for index in indices])
    time = torch.stack(
        [targets[index]["time"].reshape(()) for index in indices]
    )
    return (
        noise.to(device=device, dtype=dtype),
        time.to(device=device, dtype=dtype),
    )


def _train(
    model: Any,
    profile: LingbotVLAV2SFTConfig,
    config: Any,
    collator: LingbotVLAV2SFTCollator,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> tuple[list[float], list[float], list[float]]:
    training = profile.training
    model.train()
    dataset = build_dataset(
        config,
        num_samples=profile.data.num_samples,
        image_size=profile.data.image_size,
    )
    loss_fn = LingbotVLAV2SFTLoss(
        model.model.action_head,
        language_loss_weight=training.language_loss_weight,
        action_loss_weight=training.action_loss_weight,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.learning_rate,
        betas=training.optimizer.betas,
        eps=training.optimizer.eps,
        weight_decay=training.weight_decay,
    )
    targets = _fixed_targets(
        len(dataset),
        chunk_size=config.chunk_size,
        max_action_dim=config.max_action_dim,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    losses: list[float] = []
    language_losses: list[float] = []
    action_losses: list[float] = []
    for step in range(training.max_steps):
        start = step * training.batch_size
        indices = [
            (start + offset) % len(dataset)
            for offset in range(training.batch_size)
        ]
        batch = _move_batch(
            collator([dataset[index] for index in indices]), device, dtype
        )
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch["image_grid_thw"],
        )
        noise, time = _stack_targets(targets, indices, device, dtype)
        result = loss_fn(
            outputs.logits,
            batch["labels"],
            batch["state"],
            batch["actions"],
            batch["actions_mask"],
            noise=noise,
            time=time,
        )
        optimizer.zero_grad(set_to_none=True)
        result["loss"].backward()
        optimizer.step()

        loss_value = float(result["loss"].detach())
        language_value = float(result["language_loss"].detach())
        action_value = float(result["action_loss"].detach())
        losses.append(loss_value)
        language_losses.append(language_value)
        action_losses.append(action_value)
        print(
            f"step {step + 1}/{training.max_steps}"
            f" loss={loss_value:.6f}"
            f" language={language_value:.6f}"
            f" action={action_value:.6f}"
        )
    return losses, language_losses, action_losses


@dataclass(frozen=True)
class EvalSummary:
    """Task and held-out evaluation of the short SFT run.

    Attributes:
        baseline_label: Baseline implementation name (``official``).
        task_initial: Both metric paths on the short SFT task samples at the
            initial weights.
        task_trained: Both metric paths on the task samples after the run.
        held_out_initial: Both metric paths on unseen samples at the initial
            weights.
        held_out_trained: Both metric paths on unseen samples after the run.
        task_agreement: Maximum Turbo/reference difference on the task
            samples.
        held_out_agreement: Maximum Turbo/reference difference on the unseen
            samples.
        checks: Reference-agreement and task-improvement checks.
        atol: Maximum accepted Turbo/reference difference.
    """

    baseline_label: str
    task_initial: Evaluation
    task_trained: Evaluation
    held_out_initial: Evaluation
    held_out_trained: Evaluation
    task_agreement: dict[str, float]
    held_out_agreement: dict[str, float]
    checks: tuple[CheckResult, ...]
    atol: float

    @property
    def passed(self) -> bool:
        """Whether every eval check passed."""
        return all(check.passed for check in self.checks)

    def failed_checks(self) -> tuple[CheckResult, ...]:
        """Return the eval checks that did not pass."""
        return tuple(check for check in self.checks if not check.passed)

    def to_dict(self) -> dict[str, Any]:
        """Return the eval summary as a JSON-ready mapping."""
        return {
            "baseline": self.baseline_label,
            "atol": self.atol,
            "task": {
                "initial": self.task_initial.to_dict(),
                "trained": self.task_trained.to_dict(),
            },
            "held_out": {
                "initial": self.held_out_initial.to_dict(),
                "trained": self.held_out_trained.to_dict(),
            },
            "task_agreement": self.task_agreement,
            "held_out_agreement": self.held_out_agreement,
            "checks": [asdict(check) for check in self.checks],
        }


def _max_agreement(
    initial: Evaluation, trained: Evaluation
) -> dict[str, float]:
    """Return the largest Turbo/reference difference across both states."""
    initial_agreement = initial.agreement()
    trained_agreement = trained.agreement()
    return {
        name: max(initial_agreement[name], trained_agreement[name])
        for name in METRIC_NAMES
    }


def _summarize_eval(
    args: argparse.Namespace,
    task_initial: Evaluation,
    held_out_initial: Evaluation,
    task_trained: Evaluation,
    held_out_trained: Evaluation,
) -> EvalSummary:
    task_agreement = _max_agreement(task_initial, task_trained)
    held_out_agreement = _max_agreement(
        held_out_initial, held_out_trained
    )
    checks = (
        reference_agreement_checks(
            task_agreement, atol=args.atol, label="task"
        )
        + reference_agreement_checks(
            held_out_agreement, atol=args.atol, label="held-out"
        )
        + improvement_checks(
            task_initial.reference,
            task_trained.turbo,
            label="task",
        )
    )
    return EvalSummary(
        baseline_label=args.baseline or "official",
        task_initial=task_initial,
        task_trained=task_trained,
        held_out_initial=held_out_initial,
        held_out_trained=held_out_trained,
        task_agreement=task_agreement,
        held_out_agreement=held_out_agreement,
        checks=checks,
        atol=args.atol,
    )


def _setup_payload(
    args: argparse.Namespace,
    profile: LingbotVLAV2SFTConfig,
) -> dict[str, Any]:
    training = profile.training
    return {
        "profile": "cpu-truncated",
        "config_path": args.config,
        "device": training.device,
        "dtype": training.dtype,
        "layers": profile.model.num_layers,
        "vision_layers": profile.model.num_vision_layers,
        "batch_size": training.batch_size,
        "steps": training.max_steps,
        "learning_rate": training.learning_rate,
        "seed": args.seed,
        "window": args.window,
        "min_relative_drop": args.min_relative_drop,
        "action_min_relative_drop": args.action_min_relative_drop,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def _curve_table(curve: dict[str, list[float]], rows: int = 12) -> list[str]:
    total = curve["total"]
    stride = max(1, math.ceil(len(total) / rows))
    lines = [
        "| step | total | language | action |",
        "| --- | --- | --- | --- |",
    ]
    for index in range(0, len(total), stride):
        lines.append(
            f"| {index + 1} | {total[index]:.6f} |"
            f" {curve['language'][index]:.6f} |"
            f" {curve['action'][index]:.6f} |"
        )
    return lines


def _eval_table_lines(
    initial: Evaluation, trained: Evaluation
) -> list[str]:
    baseline = initial.reference
    turbo = trained.turbo
    lines = [
        "| metric | official baseline (init) | turbo short SFT | delta |",
        "| --- | --- | --- | --- |",
    ]
    for name in METRIC_NAMES:
        baseline_value = getattr(baseline, name)
        trained_value = getattr(turbo, name)
        lines.append(
            f"| {name} | {baseline_value:.6f} | {trained_value:.6f} |"
            f" {trained_value - baseline_value:+.6f} |"
        )
    return lines


def _eval_report_lines(summary: EvalSummary) -> list[str]:
    lines = [
        "",
        "## Downstream eval",
        "",
        "Baseline: the official reference implementation",
        f"(`{summary.baseline_label}`) evaluated at the initial weights.",
        "The 28 GB pretrained checkpoint is not downloaded, so the baseline",
        "is the official metric path on the adaptation initial state, not the",
        "released pretrained policy. The official RoboTwin success-rate",
        "evaluation needs the simulator and the full checkpoint; the offline",
        "proxy below is the action chunk sampled with the official Euler",
        "loop, the flow-matching loss and the language cross-entropy.",
        "",
        "### Task eval (samples used by the short SFT)",
        "",
    ]
    lines.extend(_eval_table_lines(summary.task_initial, summary.task_trained))
    lines.extend(
        [
            "",
            "Improvement checks are gated on this set: the short SFT is",
            "expected to fit the synthetic task samples. The flow-matching",
            "loss is gated because it is the official action objective; the",
            "sampled action MAE/MSE are reported but not gated, because a",
            "sample from the action marginal is compared with the paired",
            "ground-truth action.",
            "",
            "### Held-out eval (unseen samples; reported, not gated)",
            "",
        ]
    )
    lines.extend(
        _eval_table_lines(summary.held_out_initial, summary.held_out_trained)
    )
    lines.extend(
        [
            "",
            "The CPU projection-only action head has no observation",
            "conditioning, so the held-out action metrics are recorded for",
            "completeness and are not gated; the held-out language",
            "cross-entropy is the generalization signal of this CPU path.",
            "",
            "### Reference agreement",
            "",
            "| metric | task abs diff (init) | task abs diff (trained) |"
            " held-out abs diff (init) | held-out abs diff (trained) |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    task_init = summary.task_initial.agreement()
    task_trained = summary.task_trained.agreement()
    held_out_init = summary.held_out_initial.agreement()
    held_out_trained = summary.held_out_trained.agreement()
    for name in METRIC_NAMES:
        lines.append(
            f"| {name} | {task_init[name]:.3e} | {task_trained[name]:.3e} |"
            f" {held_out_init[name]:.3e} | {held_out_trained[name]:.3e} |"
        )
    lines.extend(
        [
            "",
            "Flow-matching Euler steps per sample: "
            f"{summary.task_trained.euler_steps} (configured"
            f" {summary.task_trained.num_steps}). The TorchTurbo and reference"
            " paths execute the same steps.",
            "",
            "### Eval checks",
            "",
        ]
    )
    for check in summary.checks:
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"- {status}: {check.name} ({check.detail})")
    return lines


def _render_report(
    setup: dict[str, Any],
    curve: dict[str, list[float]],
    report: ConvergenceReport,
    eval_summary: EvalSummary | None,
) -> str:
    lines = [
        "# LingBot-VLA-V2 6B short-SFT convergence report",
        "",
        "Scope: CPU-truncated profile (truncated text stack, fp32, eager",
        "attention, eager token-MoE fallback, no compile, single process,",
        "random initialization; the 28 GB checkpoint is not downloaded).",
        "The run optimizes the combined language cross-entropy and",
        "flow-matching action loss on the synthetic `camera_wrist_right` VLA",
        "samples. The full scale GPU protocol requires the cluster resource",
        "approval and is not covered by this report.",
        "",
        "## Setup",
        "",
        "| field | value |",
        "| --- | --- |",
    ]
    for key in (
        "profile",
        "config_path",
        "device",
        "dtype",
        "layers",
        "vision_layers",
        "batch_size",
        "steps",
        "learning_rate",
        "seed",
        "window",
        "min_relative_drop",
        "action_min_relative_drop",
        "torch",
        "transformers",
        "python",
        "platform",
    ):
        lines.append(f"| {key} | {setup[key]} |")

    lines.extend(["", "## Loss curve", ""])
    lines.extend(_curve_table(curve))

    lines.extend(
        [
            "",
            "## Trend",
            "",
            "| series | first mean | last mean | relative drop | slope/step |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for trend in report.trends:
        lines.append(
            f"| {trend.name} | {trend.first_mean:.6f} |"
            f" {trend.last_mean:.6f} | {trend.relative_drop:.4f} |"
            f" {trend.slope:.6f} |"
        )

    lines.extend(["", "## Checks", ""])
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"- {status}: {check.name} ({check.detail})")

    if eval_summary is not None:
        lines.extend(_eval_report_lines(eval_summary))

    passed = report.passed and (
        eval_summary is None or eval_summary.passed
    )
    verdict = "PASS" if passed else "FAIL"
    scope = (
        "short SFT convergence and downstream eval"
        if eval_summary is not None
        else "short SFT convergence"
    )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"{verdict}: {scope} on the CPU-truncated profile.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text(path: str, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _validate_eval_args(args: argparse.Namespace) -> str | None:
    """Return an error message for an invalid eval configuration."""
    if not args.eval and args.baseline is not None:
        return "--baseline requires --eval"
    if args.eval_samples < 1:
        return f"--eval-samples must be positive, got {args.eval_samples}"
    if args.eval_offset < 0:
        return f"--eval-offset must be non-negative, got {args.eval_offset}"
    if args.held_out_samples < 1:
        return (
            "--held-out-samples must be positive, got "
            f"{args.held_out_samples}"
        )
    if args.held_out_offset < 0:
        return (
            "--held-out-offset must be non-negative, got "
            f"{args.held_out_offset}"
        )
    task_end = args.eval_offset + args.eval_samples
    held_out_end = args.held_out_offset + args.held_out_samples
    overlaps = (
        args.eval_offset < held_out_end and args.held_out_offset < task_end
    )
    if args.eval and overlaps:
        return (
            "the held-out samples must not overlap the short SFT task "
            f"samples ({args.eval_offset}..{task_end - 1} and "
            f"{args.held_out_offset}..{held_out_end - 1})"
        )
    if args.atol < 0:
        return f"--atol must be non-negative, got {args.atol}"
    return None


def _run(args: argparse.Namespace) -> int:
    try:
        criteria = ConvergenceCriteria(
            window=args.window,
            min_relative_drop=args.min_relative_drop,
            action_min_relative_drop=args.action_min_relative_drop,
        )
        profile = _override_profile(load_sft_config(args.config), args)
        profile.validate()
    except (ValueError, FileNotFoundError) as error:
        print(f"FAIL: invalid convergence profile: {error}")
        return 2
    eval_error = _validate_eval_args(args)
    if eval_error is not None:
        print(f"FAIL: {eval_error}")
        return 2

    config = profile.build_model_config(_REPO_ROOT)
    training = profile.training
    device = torch.device(training.device)
    dtype = DTYPES[training.dtype]
    num_steps = (
        args.num_steps
        if args.num_steps is not None
        else int(config.num_steps)
    )
    if num_steps < 1:
        print(f"FAIL: --num-steps must be positive, got {num_steps}")
        return 2
    torch.manual_seed(args.seed)

    model = TurboLingbotVLAV2ForConditionalGeneration(config)
    model.to(device=device)
    if dtype != torch.float32:
        model.to(dtype=dtype)
    collator = LingbotVLAV2SFTCollator(
        config,
        SyntheticVLATokenizer(),
        max_length=config.text_config.max_position_embeddings,
    )

    print(
        "convergence setup:"
        f" device={device.type} dtype={training.dtype}"
        f" layers={profile.model.num_layers}"
        f" vision_layers={profile.model.num_vision_layers}"
        f" batch={training.batch_size} steps={training.max_steps}"
        f" lr={training.learning_rate} seed={args.seed}"
        f" window={criteria.window}"
        f" eval={'on' if args.eval else 'off'}"
    )

    task_batches: list[Any] = []
    held_out_batches: list[Any] = []
    task_initial = None
    held_out_initial = None
    if args.eval:
        task_batches = build_eval_batches(
            config,
            collator,
            count=args.eval_samples,
            offset=args.eval_offset,
            seed=args.seed,
        )
        held_out_batches = build_eval_batches(
            config,
            collator,
            count=args.held_out_samples,
            offset=args.held_out_offset,
            seed=args.seed,
        )
        task_initial = evaluate(
            model, task_batches, num_steps=num_steps, dtype=dtype
        )
        held_out_initial = evaluate(
            model, held_out_batches, num_steps=num_steps, dtype=dtype
        )
        for label, evaluation, offset in (
            ("task", task_initial, args.eval_offset),
            ("held-out", held_out_initial, args.held_out_offset),
        ):
            print(
                f"eval baseline {label}: samples={evaluation.num_samples}"
                f" offset={offset}"
                f" euler_steps={evaluation.euler_steps}"
                f" action_mae={evaluation.reference.action_mae:.6f}"
                f" flow_matching_mse="
                f"{evaluation.reference.flow_matching_mse:.6f}"
                f" language_ce={evaluation.reference.language_ce:.6f}"
            )

    total_losses, language_losses, action_losses = _train(
        model, profile, config, collator, device, dtype, args.seed
    )
    curve = {
        "total": total_losses,
        "language": language_losses,
        "action": action_losses,
    }
    try:
        report = assess_convergence(curve, criteria)
    except ValueError as error:
        print(f"FAIL: cannot assess the convergence curve: {error}")
        return 1

    eval_summary = None
    if args.eval:
        task_trained = evaluate(
            model, task_batches, num_steps=num_steps, dtype=dtype
        )
        held_out_trained = evaluate(
            model, held_out_batches, num_steps=num_steps, dtype=dtype
        )
        eval_summary = _summarize_eval(
            args,
            task_initial,
            held_out_initial,
            task_trained,
            held_out_trained,
        )
        for label, evaluation in (
            ("task", task_trained),
            ("held-out", held_out_trained),
        ):
            print(
                f"eval trained {label}:"
                f" action_mae={evaluation.turbo.action_mae:.6f}"
                f" flow_matching_mse="
                f"{evaluation.turbo.flow_matching_mse:.6f}"
                f" language_ce={evaluation.turbo.language_ce:.6f}"
            )

    setup = _setup_payload(args, profile)
    passed = report.passed and (
        eval_summary is None or eval_summary.passed
    )
    artifact = {
        "model_key": "lingbot_vla_v2_6b",
        "setup": setup,
        "curve": curve,
        "trends": [asdict(trend) for trend in report.trends],
        "checks": [asdict(check) for check in report.checks],
        "verdict": "PASS" if passed else "FAIL",
    }
    if eval_summary is not None:
        artifact["eval"] = eval_summary.to_dict()
    if args.json:
        _write_text(args.json, json.dumps(artifact, indent=2) + "\n")
        print(f"wrote {args.json}")
    if args.report:
        _write_text(
            args.report, _render_report(setup, curve, report, eval_summary)
        )
        print(f"wrote {args.report}")

    for trend in report.trends:
        print(
            f"trend {trend.name}: first_mean={trend.first_mean:.6f}"
            f" last_mean={trend.last_mean:.6f}"
            f" drop={trend.relative_drop:.4f}"
            f" slope={trend.slope:.6f}"
        )
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"check {check.name}: {status} ({check.detail})")
    if eval_summary is not None:
        for label, initial, trained in (
            ("task", eval_summary.task_initial, eval_summary.task_trained),
            (
                "held-out",
                eval_summary.held_out_initial,
                eval_summary.held_out_trained,
            ),
        ):
            for name in METRIC_NAMES:
                baseline_value = getattr(initial.reference, name)
                trained_value = getattr(trained.turbo, name)
                print(
                    f"eval {label} {name}:"
                    f" baseline={baseline_value:.6f}"
                    f" trained={trained_value:.6f}"
                    f" delta={trained_value - baseline_value:+.6f}"
                )
        for check in eval_summary.checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"eval check {check.name}: {status} ({check.detail})")

    if not passed:
        failed = len(report.failed_checks())
        if eval_summary is not None:
            failed += len(eval_summary.failed_checks())
        label = (
            "VERIFICATION FAIL"
            if eval_summary is not None
            else "CONVERGENCE FAIL"
        )
        print(f"{label}: {failed} check(s) failed")
        return 1
    print(
        f"CONVERGENCE PASS steps={training.max_steps}"
        f" total={curve['total'][0]:.6f}->{curve['total'][-1]:.6f}"
        f" language={curve['language'][0]:.6f}->{curve['language'][-1]:.6f}"
        f" action={curve['action'][0]:.6f}->{curve['action'][-1]:.6f}"
    )
    if eval_summary is not None:
        print(
            "EVAL PASS"
            f" task_samples={eval_summary.task_trained.num_samples}"
            f" held_out_samples={eval_summary.held_out_trained.num_samples}"
            f" euler_steps={eval_summary.task_trained.euler_steps}"
            f" task_action_mae="
            f"{eval_summary.task_initial.reference.action_mae:.6f}->"
            f"{eval_summary.task_trained.turbo.action_mae:.6f}"
            f" held_out_language_ce="
            f"{eval_summary.held_out_initial.reference.language_ce:.6f}->"
            f"{eval_summary.held_out_trained.turbo.language_ce:.6f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the short SFT convergence check and return an exit code."""
    return _run(_parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
