#!/usr/bin/env python3
"""Validate the LingBot-VLA-V2 action-expert token-MoE routing and structure.

The tool builds truncated token-MoE blocks from the checkpoint config (never
the 28 GB weights), initializes them with a fixed seed and checks the
CPU-relevant contract:

* the fused expert parameter shapes match the checkpoint layout;
* top-k selection matches the reference sigmoid router;
* the routed weights are normalized and scaled by ``routed_scaling_factor``;
* the block output matches the official eager reference computation.

The reference path lives in ``_moe_reference.py`` and is transcribed from the
official ``Qwen2TokenMoeBlock``. A non-zero exit code means a check failed.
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
    reference_router,
    reference_weights_from_block,
)
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (  # noqa: E402
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.moe import (  # noqa: E402
    build_action_expert_mlp,
)

VISION_LAYERS = 1
BATCH_SIZE = 2
DEFAULT_TOKENS = 8
DEFAULT_ATOL = 1e-5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check LingBot-VLA-V2 token-MoE routing and structure."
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
        "--topk", type=int, default=4, help="Routed experts per token."
    )
    parser.add_argument(
        "--num-experts", type=int, default=32, help="Routed expert count."
    )
    parser.add_argument(
        "--routed-scaling-factor",
        type=float,
        default=4.0,
        help="Scale applied to the normalized routed weights.",
    )
    parser.add_argument(
        "--activation",
        choices=("sigmoid", "softmax"),
        default="sigmoid",
        help="Router score activation.",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=DEFAULT_TOKENS,
        help="Tokens per truncated layer.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help="Max absolute output difference against the reference.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args(argv)


def _load_config(args: argparse.Namespace):
    config = load_vla_config(args.config, num_layers=2, num_vision_layers=VISION_LAYERS)
    config.num_action_expert_layers = args.layers
    config.moe_layers = tuple(range(args.layers))
    config.num_experts = args.num_experts
    config.moe_top_k = args.topk
    config.routed_scaling_factor = args.routed_scaling_factor
    config.router_activation = args.activation
    return config


def _expected_shapes(config) -> dict[str, tuple[int, ...]]:
    hidden = config.expert_hidden_size
    routed = config.token_moe_intermediate_size
    shared = config.token_shared_intermediate_size
    experts = config.num_experts
    return {
        "gate.weight": (experts, hidden),
        "experts.gate_proj": (experts, routed, hidden),
        "experts.up_proj": (experts, routed, hidden),
        "experts.down_proj": (experts, hidden, routed),
        "shared_expert.gate_proj.weight": (shared, hidden),
        "shared_expert.up_proj.weight": (shared, hidden),
        "shared_expert.down_proj.weight": (hidden, shared),
    }


class _Checker:
    """Collect check results and print one line per check."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, name: str, passed: bool, detail: str = "") -> None:
        status = "PASS" if passed else "FAIL"
        suffix = f" {detail}" if detail else ""
        print(f"  {name}={status}{suffix}")
        if not passed:
            self.failures.append(name)


def _check_layer(
    checker: _Checker,
    block,
    config,
    hidden_states: torch.Tensor,
    args: argparse.Namespace,
) -> None:
    state_dict = block.state_dict()
    expected_shapes = _expected_shapes(config)
    shape_errors = [
        f"{name}: {tuple(state_dict[name].shape)} != {shape}"
        for name, shape in expected_shapes.items()
        if name not in state_dict or tuple(state_dict[name].shape) != shape
    ]
    checker.check(
        "expert_weight_shapes",
        not shape_errors,
        "; ".join(shape_errors),
    )

    with torch.inference_mode():
        reference_weights = reference_weights_from_block(block)
        expected_weights, expected_selected, expected_logits = reference_router(
            hidden_states,
            reference_weights,
            top_k=args.topk,
            activation=args.activation,
            norm_topk_prob=block.norm_topk_prob,
            routed_scaling_factor=args.routed_scaling_factor,
        )
        routing_weights, selected_experts, router_logits = block.route(hidden_states)
        output, block_router_logits = block(hidden_states)
        reference_output, _ = reference_moe_forward_eager(
            hidden_states,
            reference_weights,
            top_k=args.topk,
            num_experts=args.num_experts,
            activation=args.activation,
            norm_topk_prob=block.norm_topk_prob,
            routed_scaling_factor=args.routed_scaling_factor,
            use_shared_expert_gate=block.use_shared_expert_gate,
        )

    checker.check(
        "router_logits_fp32",
        router_logits.dtype == torch.float32,
        f"dtype={router_logits.dtype}",
    )
    checker.check(
        "topk_selection",
        torch.equal(selected_experts, expected_selected),
        f"shape={tuple(selected_experts.shape)}",
    )
    sorted_indices = torch.sort(selected_experts, dim=-1).values
    checker.check(
        "topk_unique_in_range",
        selected_experts.min().item() >= 0
        and selected_experts.max().item() < args.num_experts
        and not torch.any(sorted_indices[:, 1:] == sorted_indices[:, :-1]),
    )
    checker.check(
        "routed_weights",
        torch.allclose(routing_weights, expected_weights, atol=1e-6),
        f"max_abs_diff={(routing_weights - expected_weights).abs().max().item():.3e}",
    )
    row_sums = routing_weights.sum(dim=-1)
    checker.check(
        "routed_scaling",
        torch.allclose(
            row_sums,
            torch.full_like(row_sums, args.routed_scaling_factor),
            atol=1e-5,
        ),
        f"weight_sum={row_sums.mean().item():.6f} "
        f"expected={args.routed_scaling_factor}",
    )
    if args.activation == "sigmoid":
        scores = torch.sigmoid(router_logits)
        checker.check(
            "sigmoid_scores",
            bool(((scores > 0.0) & (scores < 1.0)).all()),
        )
    max_abs_diff = (output - reference_output).abs().max().item()
    checker.check(
        "output_vs_reference",
        max_abs_diff <= args.atol,
        f"max_abs_diff={max_abs_diff:.3e} atol={args.atol:.1e}",
    )
    checker.check(
        "router_logits_vs_reference",
        torch.allclose(block_router_logits, expected_logits, atol=1e-6),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the routing and structure checks and return an exit code."""
    args = _parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = _load_config(args)

    print(
        f"device={device} layers={args.layers} topk={args.topk} "
        f"num_experts={args.num_experts} "
        f"routed_scaling_factor={args.routed_scaling_factor} "
        f"activation={args.activation} seed={args.seed}"
    )
    checker = _Checker()
    checker.check(
        "moe_layers",
        config.moe_layers == tuple(range(args.layers)),
        f"layers={config.moe_layers}",
    )

    hidden_states = torch.randn(
        BATCH_SIZE, args.tokens, config.expert_hidden_size, device=device
    )
    for layer_idx in range(args.layers):
        torch.manual_seed(args.seed + layer_idx)
        block = build_action_expert_mlp(config, layer_idx).to(device)
        block.eval()
        print(
            f"layer={layer_idx} hidden={config.expert_hidden_size} "
            f"experts={config.num_experts} top_k={block.top_k} "
            f"tokens={BATCH_SIZE * args.tokens}"
        )
        checker.check(
            "layer_index",
            block.layer_idx == layer_idx,
            f"block.layer_idx={block.layer_idx}",
        )
        checker.check("block_topk", block.top_k == args.topk)
        _check_layer(checker, block, config, hidden_states, args)

    if checker.failures:
        print(f"FAIL: {len(checker.failures)} check(s) failed: {checker.failures}")
        return 1
    print(
        "PASS: token-MoE routing, expert shapes, routed scaling and output "
        "match the reference MoE implementation"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
