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

The 28 GB checkpoint is never downloaded. The run is the CPU-truncated
protocol; the full GPU profile needs the cluster resource approval and the
GPU SFT profile that the adaptation records as a known limitation.

Exit codes: ``0`` convergence verified, ``1`` a convergence check failed,
``2`` the profile or arguments are invalid.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict, replace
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

from smoke_data import SyntheticVLATokenizer, build_dataset  # noqa: E402
from torchturbo.models.lingbot_vla_v2_6b.convergence import (  # noqa: E402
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
    profile: LingbotVLAV2SFTConfig,
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> tuple[list[float], list[float], list[float]]:
    training = profile.training
    model = TurboLingbotVLAV2ForConditionalGeneration(config)
    model.to(device=device)
    if dtype != torch.float32:
        model.to(dtype=dtype)
    model.train()

    tokenizer = SyntheticVLATokenizer()
    collator = LingbotVLAV2SFTCollator(
        config,
        tokenizer,
        max_length=config.text_config.max_position_embeddings,
    )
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


def _render_report(
    setup: dict[str, Any],
    curve: dict[str, list[float]],
    report: ConvergenceReport,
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

    verdict = "PASS" if report.passed else "FAIL"
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"{verdict}: short SFT convergence on the CPU-truncated profile.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text(path: str, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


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

    config = profile.build_model_config(_REPO_ROOT)
    training = profile.training
    device = torch.device(training.device)
    dtype = DTYPES[training.dtype]
    torch.manual_seed(args.seed)

    print(
        "convergence setup:"
        f" device={device.type} dtype={training.dtype}"
        f" layers={profile.model.num_layers}"
        f" vision_layers={profile.model.num_vision_layers}"
        f" batch={training.batch_size} steps={training.max_steps}"
        f" lr={training.learning_rate} seed={args.seed}"
        f" window={criteria.window}"
    )

    total_losses, language_losses, action_losses = _train(
        profile, config, device, dtype, args.seed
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

    setup = _setup_payload(args, profile)
    artifact = {
        "model_key": "lingbot_vla_v2_6b",
        "setup": setup,
        "curve": curve,
        "trends": [asdict(trend) for trend in report.trends],
        "checks": [asdict(check) for check in report.checks],
        "verdict": "PASS" if report.passed else "FAIL",
    }
    if args.json:
        _write_text(args.json, json.dumps(artifact, indent=2) + "\n")
        print(f"wrote {args.json}")
    if args.report:
        _write_text(args.report, _render_report(setup, curve, report))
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

    if not report.passed:
        print(
            "CONVERGENCE FAIL:"
            f" {len(report.failed_checks())} check(s) failed"
        )
        return 1
    print(
        f"CONVERGENCE PASS steps={training.max_steps}"
        f" total={curve['total'][0]:.6f}->{curve['total'][-1]:.6f}"
        f" language={curve['language'][0]:.6f}->{curve['language'][-1]:.6f}"
        f" action={curve['action'][0]:.6f}->{curve['action'][-1]:.6f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the short SFT convergence check and return an exit code."""
    return _run(_parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
