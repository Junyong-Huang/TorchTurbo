#!/usr/bin/env python3
"""Align the LingBot-VLA-V2 token-MoE logits with the official reference.

The tool builds truncated action-expert MoE blocks from the checkpoint config
(never the 28 GB weights) and compares them with the reference computation
transcribed from the official ``Qwen2TokenMoeBlock``. The checkpoint config
requests ``moe_implementation="fused"``; on CPU the block must resolve to the
eager reference fallback, so the run also proves the fallback policy.

For every layer the tool checks:

* the requested backend resolves to ``eager`` on CPU;
* the top-k selection and the routed weights match the reference router;
* the output matches the official eager formulation within ``--atol``;
* the grouped-dispatch formulation agrees as a second reference.

A non-zero exit code means a check failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_TOOL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOL_DIR.parents[1]
_REPO_SRC = _REPO_ROOT / "src"
for _path in (_REPO_SRC, _TOOL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _moe_reference import (  # noqa: E402
    reference_moe_forward_eager,
    reference_moe_forward_grouped,
    reference_router,
    reference_weights_from_block,
)
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.moe import (  # noqa: E402
    MOE_BACKEND_EAGER,
    build_action_expert_mlp,
)

VISION_LAYERS = 1
BATCH_SIZE = 2
DEFAULT_TOKENS = 8


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align LingBot-VLA-V2 token-MoE logits with the reference."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the checkpoint config.json or its directory.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=2,
        help="Number of truncated action-expert MoE layers to build.",
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device, e.g. cpu or cuda:0."
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-3,
        help="Max absolute output difference against the reference.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--tokens",
        type=int,
        default=DEFAULT_TOKENS,
        help="Tokens per truncated layer.",
    )
    return parser.parse_args(argv)


def _load_config(args: argparse.Namespace):
    config = load_vla_config(args.config, num_layers=2, num_vision_layers=VISION_LAYERS)
    config.num_action_expert_layers = args.layers
    config.moe_layers = tuple(range(args.layers))
    return config


def main(argv: list[str] | None = None) -> int:
    """Run the alignment check and return a process exit code."""
    args = _parse_args(argv)
    device = torch.device(args.device)
    config = _load_config(args)

    print(
        f"config={args.config} device={device} layers={args.layers} "
        f"experts={config.num_experts} topk={config.moe_top_k} "
        f"scaling={config.routed_scaling_factor} "
        f"activation={config.router_activation} "
        f"implementation={config.moe_implementation} "
        f"atol={args.atol:.1e} seed={args.seed}"
    )

    hidden_size = config.expert_hidden_size
    failures: list[str] = []
    for layer_idx in range(args.layers):
        torch.manual_seed(args.seed + layer_idx)
        block = build_action_expert_mlp(config, layer_idx).to(device)
        block.eval()
        torch.manual_seed(args.seed + 100 + layer_idx)
        hidden_states = torch.randn(
            BATCH_SIZE, args.tokens, hidden_size, device=device
        )

        requested_backend = block.moe_implementation
        active_backend = block.backend_for(device)
        # On CPU a fused request must resolve to the eager reference path.
        fallback_ok = (
            requested_backend == MOE_BACKEND_EAGER
            or active_backend == MOE_BACKEND_EAGER
        )

        with torch.inference_mode():
            output, router_logits = block(hidden_states)
            reference_weights = reference_weights_from_block(block)
            reference_output, reference_logits = reference_moe_forward_eager(
                hidden_states,
                reference_weights,
                top_k=config.moe_top_k,
                num_experts=config.num_experts,
                activation=config.router_activation,
                norm_topk_prob=config.norm_topk_prob,
                routed_scaling_factor=config.routed_scaling_factor,
                use_shared_expert_gate=config.use_shared_expert_gate,
            )
            grouped_output, _ = reference_moe_forward_grouped(
                hidden_states,
                reference_weights,
                top_k=config.moe_top_k,
                num_experts=config.num_experts,
                activation=config.router_activation,
                norm_topk_prob=config.norm_topk_prob,
                routed_scaling_factor=config.routed_scaling_factor,
                use_shared_expert_gate=config.use_shared_expert_gate,
            )
            routing_weights, selected_experts, _ = block.route(hidden_states)
            expected_weights, expected_selected, _ = reference_router(
                hidden_states,
                reference_weights,
                top_k=config.moe_top_k,
                activation=config.router_activation,
                norm_topk_prob=config.norm_topk_prob,
                routed_scaling_factor=config.routed_scaling_factor,
            )

        max_abs_diff = (output - reference_output).abs().max().item()
        grouped_abs_diff = (output - grouped_output).abs().max().item()
        router_abs_diff = (router_logits - reference_logits).abs().max().item()
        weights_abs_diff = (routing_weights - expected_weights).abs().max().item()
        output_scale = reference_output.abs().max().item()

        print(
            f"layer={layer_idx} requested={requested_backend} "
            f"active={active_backend} tokens={BATCH_SIZE * args.tokens} "
            f"reference_abs_max={output_scale:.6e} "
            f"max_abs_diff={max_abs_diff:.3e} "
            f"grouped_abs_diff={grouped_abs_diff:.3e} "
            f"router_abs_diff={router_abs_diff:.3e} "
            f"weights_abs_diff={weights_abs_diff:.3e}"
        )

        if not fallback_ok:
            failures.append(f"layer{layer_idx}:backend")
        if not torch.isfinite(output).all():
            failures.append(f"layer{layer_idx}:nonfinite")
        if not torch.equal(selected_experts, expected_selected):
            failures.append(f"layer{layer_idx}:topk")
        if weights_abs_diff > 1e-6:
            failures.append(f"layer{layer_idx}:weights")
        if router_abs_diff > 1e-5:
            failures.append(f"layer{layer_idx}:router_logits")
        if max_abs_diff > args.atol:
            failures.append(f"layer{layer_idx}:logits")
        if grouped_abs_diff > args.atol:
            failures.append(f"layer{layer_idx}:grouped_logits")

    if failures:
        print(f"FAIL: {len(failures)} check(s) failed: {failures}")
        return 1
    print(
        "PASS: token-MoE logits match the official eager and grouped reference "
        "implementations; CPU resolved the fused request to eager"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
