#!/usr/bin/env python3
"""Check the LingBot-VLA-V2 flow-matching action head on CPU.

The check builds the action-head projections from the checkpoint config with
random weights (the 28 GB checkpoint is never downloaded) and verifies the
shape contract on a synthetic VLA batch:

* the suffix embeddings carry ``1 + chunk_size`` tokens, all action
  dimensions padded to ``max_action_dim``,
* the predicted velocity is ``[batch, chunk_size, max_action_dim]`` and the
  embodiment action slice is ``[batch, chunk_size, action_dim]``,
* the output projection consumes exactly the last ``chunk_size`` hidden
  positions, matching the official ``suffix_out[:, -n_action_steps:]``.

The action expert is not part of this slice: the check feeds the suffix
embeddings (the input the expert consumes) as the projection input, so the
head is validated independently of the token-MoE stack.

``--check-loss-finite`` additionally verifies the flow-matching loss against
the official ``mse(noise - actions, velocity)[:, :, :action_dim].mean()``
formula. ``--check-grad`` backpropagates the loss, verifies every projection
receives a finite nonzero gradient, and smokes a few SGD steps to confirm the
loss decreases.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from torchturbo.models.lingbot_vla_v2_6b.action_head import (  # noqa: E402
    ActionHeadProjections,
    FlowMatchingActionHead,
)
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    load_vla_config,
)

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# Projections on the direct loss path of the head. ``state_proj`` only reaches
# the loss through the action expert (the state token is attended by the action
# tokens), so it is smoked separately.
ACTION_PROJECTION_NAMES = (
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp_in",
    "action_time_mlp_out",
)
GRADIENT_SMOKE_STEPS = 5
GRADIENT_SMOKE_LR = 0.01


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the flow-matching action head on CPU."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the checkpoint config.json or its directory.",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    parser.add_argument(
        "--action-dim", type=int, default=None, help="Loss-bearing action width."
    )
    parser.add_argument(
        "--max-action-dim",
        type=int,
        default=None,
        help="Checkpoint action projection width.",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=None, help="Action horizon."
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device, e.g. cpu or cuda:0."
    )
    parser.add_argument(
        "--dtype", choices=sorted(DTYPES), default="fp32", help="Model dtype."
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--check-loss-finite",
        action="store_true",
        help="Check that the flow-matching loss is finite.",
    )
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="Check that the action-head projections receive nonzero gradients.",
    )
    return parser.parse_args(argv)


def _build_head(
    args: argparse.Namespace, device: torch.device, dtype: torch.dtype
) -> FlowMatchingActionHead:
    config = load_vla_config(
        args.config,
        num_layers=1,
        num_vision_layers=1,
        dtype=str(dtype).removeprefix("torch."),
        attn_implementation="eager",
    )
    if args.action_dim is not None:
        config.action_dim = args.action_dim
    if args.max_action_dim is not None:
        config.max_action_dim = args.max_action_dim
    if args.chunk_size is not None:
        config.chunk_size = args.chunk_size
    if config.action_dim > config.max_action_dim:
        raise SystemExit(
            f"FAIL: action_dim {config.action_dim} exceeds max_action_dim "
            f"{config.max_action_dim}"
        )

    torch.manual_seed(args.seed)
    projections = ActionHeadProjections.build(config)
    for module in (
        projections.state_proj,
        projections.action_in_proj,
        projections.action_out_proj,
        projections.action_time_mlp_in,
        projections.action_time_mlp_out,
    ):
        module.to(device=device, dtype=dtype)
    return FlowMatchingActionHead(config, projections)


def _gradient_abs_sum(
    head: FlowMatchingActionHead, name: str, *, expert_standin: bool = False
) -> float:
    """Return the absolute gradient sum of one projection, failing on misuse."""
    total = 0.0
    for parameter in getattr(head.projections, name).parameters():
        gradient = parameter.grad
        if gradient is None:
            label = " (expert mix stand-in)" if expert_standin else ""
            raise SystemExit(f"FAIL: {name} received no gradient{label}")
        if not torch.isfinite(gradient).all():
            raise SystemExit(f"FAIL: {name} gradient is not finite")
        total += gradient.abs().sum().item()
    if total == 0.0:
        raise SystemExit(f"FAIL: {name} gradient is all zeros")
    return total


def main(argv: list[str] | None = None) -> int:
    """Run the action-head check and return a process exit code."""
    args = _parse_args(argv)
    dtype = DTYPES[args.dtype]
    device = torch.device(args.device)

    head = _build_head(args, device, dtype)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    state = torch.randn(
        args.batch_size, head.max_state_dim, generator=generator, dtype=dtype
    ).to(device)
    actions = torch.randn(
        args.batch_size,
        head.chunk_size,
        head.max_action_dim,
        generator=generator,
        dtype=dtype,
    ).to(device)
    # Only the embodiment dimensions carry supervised actions.
    actions[:, :, head.action_dim :] = 0
    noise = torch.randn(
        actions.shape, generator=generator, dtype=dtype
    ).to(device)
    time = torch.rand(args.batch_size, generator=generator, dtype=dtype).to(device)

    out = head(state, actions, noise=noise, time=time)
    expected_actions = (args.batch_size, head.chunk_size, head.action_dim)
    expected_velocity = (args.batch_size, head.chunk_size, head.max_action_dim)

    if tuple(out["actions"].shape) != expected_actions:
        raise SystemExit(
            f"FAIL: actions shape {tuple(out['actions'].shape)} != "
            f"{expected_actions}"
        )
    if tuple(out["velocity"].shape) != expected_velocity:
        raise SystemExit(
            f"FAIL: velocity shape {tuple(out['velocity'].shape)} != "
            f"{expected_velocity}"
        )
    if not torch.isfinite(out["velocity"]).all():
        raise SystemExit("FAIL: velocity contains non-finite values")
    if not torch.allclose(
        out["actions"], out["velocity"][:, :, : head.action_dim]
    ):
        raise SystemExit("FAIL: actions are not the leading velocity slice")
    if out["velocity"].dtype != dtype:
        raise SystemExit(
            f"FAIL: velocity dtype {out['velocity'].dtype} != {dtype}"
        )

    # The output projection must consume the last chunk_size hidden positions.
    context_len = 3
    hidden_states = torch.randn(
        args.batch_size,
        context_len + head.chunk_size,
        head.expert_hidden_size,
        generator=generator,
        dtype=dtype,
    ).to(device)
    sliced = head(
        state, actions, noise=noise, time=time, hidden_states=hidden_states
    )
    expected = head.projections.action_out_proj(hidden_states[:, -head.chunk_size :])
    if not torch.allclose(sliced["velocity"], expected, atol=1e-6):
        raise SystemExit("FAIL: the head does not consume the last chunk positions")

    if args.check_loss_finite:
        expected_loss = torch.nn.functional.mse_loss(
            noise - actions, out["velocity"], reduction="none"
        )[:, :, : head.action_dim].mean()
        if not torch.isfinite(out["loss"]):
            raise SystemExit(f"FAIL: loss is not finite: {out['loss'].item()}")
        if out["loss"].item() <= 0:
            raise SystemExit(
                f"FAIL: loss must be positive for random actions, got "
                f"{out['loss'].item()}"
            )
        if not torch.allclose(out["loss"], expected_loss, atol=1e-6):
            raise SystemExit(
                f"FAIL: loss {out['loss'].item():.6f} != official formula "
                f"{expected_loss.item():.6f}"
            )
        metrics = out["metrics"]
        if metrics["loss"].shape != () or not torch.isfinite(metrics["loss"]):
            raise SystemExit("FAIL: metrics['loss'] must be a finite scalar")
        if tuple(metrics["batch_mean_loss"].shape) != (args.batch_size,):
            raise SystemExit(
                "FAIL: metrics['batch_mean_loss'] shape "
                f"{tuple(metrics['batch_mean_loss'].shape)} != "
                f"{(args.batch_size,)}"
            )
        if not torch.isfinite(metrics["batch_mean_loss"]).all():
            raise SystemExit("FAIL: batch_mean_loss contains non-finite values")
    if args.check_grad:
        projection_parameters = [
            parameter
            for module_name in ACTION_PROJECTION_NAMES
            for parameter in getattr(head.projections, module_name).parameters()
        ]
        state_parameters = list(head.projections.state_proj.parameters())
        if not out["loss"].requires_grad:
            raise SystemExit("FAIL: loss does not require gradients")
        out["loss"].backward()
        gradient_norms = {
            name: _gradient_abs_sum(head, name) for name in ACTION_PROJECTION_NAMES
        }

        # The state token is attended by the action tokens inside the action
        # expert, which is not part of this slice. Mix the suffix embeddings to
        # smoke the state_proj gradient wiring in the meantime.
        for parameter in projection_parameters + state_parameters:
            parameter.grad = None
        suffix = head.embed_suffix(state, out["noisy_actions"], time)
        expert_standin = suffix.embs.clone()
        expert_standin[:, 1:] = expert_standin[:, 1:] + suffix.embs[:, :1]
        standin = head(
            state,
            actions,
            noise=noise,
            time=time,
            hidden_states=expert_standin,
        )
        standin["loss"].backward()
        gradient_norms["state_proj"] = _gradient_abs_sum(
            head, "state_proj", expert_standin=True
        )

        # Numeric smoke: a few SGD steps on the same deterministic batch must
        # reduce the flow-matching loss.
        for parameter in projection_parameters + state_parameters:
            parameter.grad = None
        optimizer = torch.optim.SGD(projection_parameters, lr=GRADIENT_SMOKE_LR)
        initial_loss = out["loss"].item()
        for _ in range(GRADIENT_SMOKE_STEPS):
            optimizer.zero_grad()
            step_loss = head(state, actions, noise=noise, time=time)["loss"]
            step_loss.backward()
            optimizer.step()
        final_loss = head(state, actions, noise=noise, time=time)["loss"].item()
        if not final_loss < initial_loss:
            raise SystemExit(
                f"FAIL: {GRADIENT_SMOKE_STEPS} SGD steps did not reduce the "
                f"loss ({initial_loss:.6f} -> {final_loss:.6f})"
            )
        for parameter in projection_parameters + state_parameters:
            parameter.grad = None

    print(
        f"batch={args.batch_size} chunk_size={head.chunk_size} "
        f"action_dim={head.action_dim} max_action_dim={head.max_action_dim} "
        f"max_state_dim={head.max_state_dim} "
        f"expert_hidden_size={head.expert_hidden_size}"
    )
    print(f"device={device} dtype={args.dtype} seed={args.seed}")
    print(f"actions_shape={tuple(out['actions'].shape)}")
    print(f"velocity_shape={tuple(out['velocity'].shape)}")
    print(f"velocity_abs_max={out['velocity'].abs().max().item():.6f}")
    if args.check_loss_finite:
        print(f"loss={out['loss'].item():.6f}")
        print(f"loss_type={head.loss_type}")
        print(
            "batch_mean_loss="
            f"{[round(v, 6) for v in out['metrics']['batch_mean_loss'].tolist()]}"
        )
        print("PASS: flow-matching loss is finite and matches the official formula")
    if args.check_grad:
        print(
            "gradient_abs_sum="
            f"{{{', '.join(f'{k}: {v:.4f}' for k, v in gradient_norms.items())}}}"
        )
        print(
            f"sgd_{GRADIENT_SMOKE_STEPS}_steps_loss={initial_loss:.6f}->"
            f"{final_loss:.6f}"
        )
        print("PASS: action-head projections receive finite nonzero gradients")
    print("PASS: flow-matching action head shapes are wired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
