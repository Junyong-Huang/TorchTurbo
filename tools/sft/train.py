#!/usr/bin/env python3
"""CPU SFT smoke run for LingBot-VLA-V2 6B.

The run builds the truncated 2-layer VLA profile from
``configs/sft/lingbot_vla_v2_6b_smoke.yaml`` with random weights, feeds
synthetic ``camera_wrist_right`` images plus joint state and action chunks
through the SFT collator, and optimizes the combined language + flow-matching
action loss for a few AdamW steps.

The 28 GB checkpoint is never downloaded. The action expert stack is not built
for the smoke run, so the flow-matching head consumes its suffix embeddings
(the CPU projection-only path); the token-MoE stack is validated by its own
checks. Compile, fused kernels and gradient checkpointing stay disabled.

Exit codes: ``0`` all requested checks pass, ``1`` a loss check fails, ``2``
the profile or model setup is invalid.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
for _path in (_REPO_SRC, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from smoke_data import SyntheticVLATokenizer, build_dataset  # noqa: E402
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
DECREASE_WINDOW = 5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LingBot-VLA-V2 SFT smoke on CPU."
    )
    parser.add_argument(
        "--config", required=True, help="Path to the SFT smoke YAML."
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Optimizer step budget."
    )
    parser.add_argument(
        "--layers", type=int, default=None, help="Truncated text layer count."
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Samples per step."
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, e.g. cpu. Defaults to the profile device.",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPES),
        default=None,
        help="Model dtype. The CPU smoke requires fp32.",
    )
    parser.add_argument(
        "--check-loss-finite",
        action="store_true",
        help="Fail unless every recorded step loss is finite.",
    )
    parser.add_argument(
        "--check-loss-decrease",
        action="store_true",
        help="Fail unless the trailing loss mean is below the leading mean.",
    )
    return parser.parse_args(argv)


def _override_profile(
    profile: LingbotVLAV2SFTConfig, args: argparse.Namespace
) -> LingbotVLAV2SFTConfig:
    model = profile.model
    training = profile.training
    if args.layers is not None:
        model = replace(model, num_layers=args.layers)
    if args.dtype is not None:
        model = replace(model, dtype=args.dtype)
        training = replace(training, dtype=args.dtype)
    if args.device is not None:
        training = replace(training, device=args.device)
    if args.batch_size is not None:
        training = replace(training, batch_size=args.batch_size)
    if args.max_steps is not None:
        training = replace(training, max_steps=args.max_steps)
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


def _loss_decrease(
    losses: list[float], window: int = DECREASE_WINDOW
) -> tuple[bool, float, float]:
    """Compare the leading and trailing loss means."""
    if len(losses) < 2:
        return False, losses[0], losses[-1]
    window = min(window, len(losses) // 2)
    first = fmean(losses[:window])
    last = fmean(losses[-window:])
    return last < first, first, last


def _run(args: argparse.Namespace) -> int:
    try:
        profile = _override_profile(load_sft_config(args.config), args)
        profile.validate()
    except (ValueError, FileNotFoundError) as error:
        print(f"FAIL: invalid smoke profile: {error}")
        return 2

    config = profile.build_model_config(_REPO_ROOT)
    training = profile.training
    device = torch.device(training.device)
    dtype = DTYPES[training.dtype]
    torch.manual_seed(training.seed)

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
    generator = torch.Generator(device=device)

    print(
        "smoke setup:"
        f" device={device.type} dtype={training.dtype}"
        f" layers={profile.model.num_layers}"
        f" vision_layers={profile.model.num_vision_layers}"
        f" batch={training.batch_size} steps={training.max_steps}"
        f" ep={training.ep_size} sp={training.sp_size}"
        f" compile={'on' if training.compile else 'off'}"
        " moe=eager"
    )

    losses: list[float] = []
    for step in range(training.max_steps):
        generator.manual_seed(training.seed + 1000 + step)
        start = step * training.batch_size
        indices = [
            (start + offset) % len(dataset)
            for offset in range(training.batch_size)
        ]
        batch = _move_batch(collator([dataset[i] for i in indices]), device, dtype)

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch["image_grid_thw"],
        )
        noise = torch.randn(
            batch["actions"].shape,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        time = torch.full(
            (batch["actions"].shape[0],),
            0.5,
            device=device,
            dtype=dtype,
        )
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
        losses.append(loss_value)
        print(
            f"step {step + 1}/{training.max_steps}"
            f" loss={loss_value:.6f}"
            f" language={float(result['language_loss'].detach()):.6f}"
            f" action={float(result['action_loss'].detach()):.6f}"
        )
        if not math.isfinite(loss_value):
            print(f"FAIL: non-finite loss at step {step + 1}: {loss_value}")
            return 1

    if args.check_loss_finite:
        if not all(math.isfinite(value) for value in losses):
            print("FAIL: check-loss-finite found a non-finite loss")
            return 1
        print("check-loss-finite: PASS")

    if args.check_loss_decrease:
        decreased, first, last = _loss_decrease(losses)
        if not decreased:
            print(
                "FAIL: check-loss-decrease"
                f" first_mean={first:.6f} last_mean={last:.6f}"
            )
            return 1
        print(
            "check-loss-decrease: PASS"
            f" first_mean={first:.6f} last_mean={last:.6f}"
        )

    print(
        f"SMOKE PASS steps={training.max_steps}"
        f" first_loss={losses[0]:.6f} last_loss={losses[-1]:.6f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the smoke and return the process exit code."""
    return _run(_parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
