#!/usr/bin/env python3
"""Convert LingBot-VLA-V2 6B weights between checkpoint and engine names.

The public checkpoint is 25.5 GB, so the CPU acceptance path never downloads
it: ``--tiny`` builds a random-initialized checkpoint with the real key layout
and routes it through the production mapping table. A real checkpoint
directory (safetensors index plus shards) is also supported.

The conversion is bidirectional:

* HF -> engine classifies every tensor (backbone, action expert, fused routed
  experts, action head), drops the optional distillation heads and, at EP>1,
  slices fused experts on the expert dimension into reserved per-rank keys;
* engine -> HF rebuilds the checkpoint names and, at EP>1, concatenates the
  per-rank expert shards.

``--roundtrip`` converts HF -> engine -> HF and requires an exact result.
A non-zero exit code means a check failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

_TOOL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOL_DIR.parents[1]
_REPO_SRC = _REPO_ROOT / "src"
for _path in (_REPO_SRC, _TOOL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _tiny_checkpoint import (  # noqa: E402
    TinyCheckpointDims,
    build_tiny_checkpoint,
    describe_tiny_checkpoint,
)
from torchturbo.models.lingbot_vla_v2_6b.weight_map import (  # noqa: E402
    RULE_ACTION_EXPERT,
    RULE_ACTION_HEAD,
    RULE_BACKBONE,
    RULE_FUSED_EXPERT,
    LingbotWeightMap,
    build_engine_state_dict,
    classify_key,
    compare_hf_state_dict,
    split_virtual_expert_key,
)

CHECKPOINT_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
REQUIRED_RULES = (
    RULE_BACKBONE,
    RULE_ACTION_EXPERT,
    RULE_FUSED_EXPERT,
    RULE_ACTION_HEAD,
)
DIRECTIONS = ("auto", "hf-to-engine", "engine-to-hf")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LingBot-VLA-V2 6B weights between HF and engine "
        "names."
    )
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Generate a random tiny checkpoint instead of reading one.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=2,
        help="Layer count of the generated checkpoint (with --tiny).",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="Hidden width of the generated checkpoint (with --tiny).",
    )
    parser.add_argument(
        "--roundtrip",
        action="store_true",
        help="Convert back and require byte-exact HF -> engine -> HF equality.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory. Defaults to a new temporary directory.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Checkpoint directory holding model.safetensors or its index.",
    )
    parser.add_argument(
        "--direction",
        choices=DIRECTIONS,
        default="auto",
        help="Conversion direction; auto sniffs reserved EP keys.",
    )
    parser.add_argument(
        "--ep-size",
        type=int,
        default=1,
        help="Expert-parallel world size. The adapter materializes EP=1; "
        "larger values only exercise the reserved shard mapping.",
    )
    parser.add_argument(
        "--ep-rank",
        type=int,
        default=0,
        help="Expert-parallel rank in [0, ep_size).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for --tiny."
    )
    return parser.parse_args(argv)


def _save_checkpoint(
    state_dict: dict[str, torch.Tensor], directory: Path
) -> Path:
    """Save tensors as ``model.safetensors`` plus a compatible index file."""
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        key: tensor.detach().contiguous()
        for key, tensor in sorted(state_dict.items())
    }
    path = directory / CHECKPOINT_FILE
    save_file(tensors, str(path))
    total_size = sum(
        tensor.numel() * tensor.element_size() for tensor in tensors.values()
    )
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {key: CHECKPOINT_FILE for key in tensors},
    }
    (directory / INDEX_FILE).write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _load_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    """Load a single-file checkpoint or every shard named by the index."""
    single_file = directory / CHECKPOINT_FILE
    if single_file.is_file():
        return load_file(str(single_file))

    index_path = directory / INDEX_FILE
    if not index_path.is_file():
        raise FileNotFoundError(
            f"{directory} has neither {CHECKPOINT_FILE} nor {INDEX_FILE}"
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))
    state: dict[str, torch.Tensor] = {}
    for shard_name in sorted(set(index["weight_map"].values())):
        state.update(load_file(str(directory / shard_name)))
    return state


def _detect_direction(state_dict: dict[str, torch.Tensor]) -> str:
    """Return the conversion direction of a loaded state dict."""
    for key in state_dict:
        if split_virtual_expert_key(key) is not None:
            return "engine-to-hf"
    return "hf-to-engine"


def _check_tiny_layout(state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Return failures of the generated checkpoint's structural contract."""
    failures = []
    for key, tensor in state_dict.items():
        if classify_key(key) == RULE_FUSED_EXPERT and tensor.ndim != 3:
            failures.append(
                f"fused expert {key} must be 3D, got shape {tuple(tensor.shape)}"
            )
    return failures


def _write_report(directory: Path, report: dict[str, object]) -> Path:
    path = directory / "conversion_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.out is None:
        raise SystemExit("--out is required")
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.tiny:
        dims = TinyCheckpointDims(
            layers=args.layers,
            hidden_size=args.hidden_size,
            seed=args.seed,
        )
        source_state = build_tiny_checkpoint(dims)
        source_dir = output_dir / "tiny_hf"
        _save_checkpoint(source_state, source_dir)
        (source_dir / "tiny_checkpoint.json").write_text(
            json.dumps(describe_tiny_checkpoint(dims), indent=2) + "\n",
            encoding="utf-8",
        )
        direction = "hf-to-engine"
        print(
            f"tiny checkpoint: layers={dims.layers} "
            f"hidden_size={dims.hidden_size} tensors={len(source_state)} "
            f"elements={sum(t.numel() for t in source_state.values())}"
        )
    else:
        if args.source is None:
            raise SystemExit("--source is required unless --tiny is given")
        source_state = _load_checkpoint(Path(args.source))
        direction = (
            args.direction
            if args.direction != "auto"
            else _detect_direction(source_state)
        )
        print(f"source: {args.source} tensors={len(source_state)}")

    if args.tiny:
        failures = _check_tiny_layout(source_state)
        if failures:
            for failure in failures:
                print(f"FAIL: {failure}")
            return 1

    mapper = LingbotWeightMap(ep_size=args.ep_size, ep_rank=args.ep_rank)

    if direction == "hf-to-engine":
        converted, plan = mapper.hf_to_engine(source_state)
        target_dir = output_dir / "engine"
        _save_checkpoint(converted, target_dir)
    else:
        converted, plan = mapper.engine_to_hf(source_state)
        target_dir = output_dir / "hf"
        _save_checkpoint(converted, target_dir)

    missing_rules = [
        rule for rule in REQUIRED_RULES if plan.counts.get(rule, 0) == 0
    ]
    if missing_rules:
        print(f"FAIL: conversion covered no tensors for rules {missing_rules}")
        return 1

    print(
        f"{direction}: tensors={len(converted)} "
        f"counts={ {rule: plan.counts.get(rule, 0) for rule in REQUIRED_RULES} } "
        f"optional_dropped={len(plan.optional_keys)} "
        f"ep_size={args.ep_size} ep_rank={args.ep_rank}"
    )
    print(f"output: {target_dir}")

    roundtrip_result = None
    if args.roundtrip:
        if direction != "hf-to-engine":
            raise SystemExit("--roundtrip requires an HF -> engine conversion")
        restored_state = build_engine_state_dict(
            source_state, ep_size=args.ep_size
        )
        restored_hf, _ = LingbotWeightMap(ep_size=args.ep_size).engine_to_hf(
            restored_state
        )
        roundtrip_dir = output_dir / "roundtrip_hf"
        _save_checkpoint(restored_hf, roundtrip_dir)
        roundtrip_result = compare_hf_state_dict(
            source_state, restored_hf, ep_size=args.ep_size
        )

        print(
            f"roundtrip: tensors={roundtrip_result.tensor_count} "
            f"max_abs_diff={roundtrip_result.max_abs_diff:.1f} "
            f"exact={roundtrip_result.exact}"
        )
        if roundtrip_result.dropped_optional:
            print(
                "optional keys dropped: "
                + ", ".join(roundtrip_result.dropped_optional)
            )
        if not roundtrip_result.exact:
            report = _write_report(
                output_dir,
                {
                    "mode": "tiny" if args.tiny else "checkpoint",
                    "direction": direction,
                    "plan": plan.as_dict(),
                    "roundtrip": roundtrip_result.as_dict(),
                },
            )
            print(f"FAIL: roundtrip is not exact; report={report}")
            return 1

    report = _write_report(
        output_dir,
        {
            "mode": "tiny" if args.tiny else "checkpoint",
            "direction": direction,
            "ep_size": args.ep_size,
            "ep_rank": args.ep_rank,
            "plan": plan.as_dict(),
            "roundtrip": (
                roundtrip_result.as_dict() if roundtrip_result else None
            ),
        },
    )
    print(f"report: {report}")
    print(
        f"PASS: {direction} mapping covered backbone, action expert, fused "
        f"experts and action head at EP={args.ep_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
