"""Weight-conversion tests for the LingBot-VLA-V2 6B adaptation.

The public checkpoint is 25.5 GB, so these tests never download it. They use:

* the safetensors key/shape summary recorded from the public checkpoint, to
  prove that every real key classifies into a mapped section;
* a random tiny checkpoint with the real module tree, to prove an exact
  HF -> engine -> HF roundtrip;
* the reserved EP>1 mapping, to prove that fused experts split on the expert
  dimension and rejoin exactly (EP=1 keeps them whole).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from torchturbo.models.lingbot_vla_v2_6b.weight_map import (
    RULE_ACTION_EXPERT,
    RULE_ACTION_HEAD,
    RULE_BACKBONE,
    RULE_FUSED_EXPERT,
    RULE_OPTIONAL,
    ExpertShardError,
    LingbotWeightMap,
    UnknownWeightKeyError,
    WeightMapError,
    build_engine_state_dict,
    classify_key,
    compare_hf_state_dict,
    roundtrip_hf_state_dict,
    split_virtual_expert_key,
)

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "lingbot_vla_v2_6b"
CHECKPOINT_SUMMARY = (
    ROOT / "tests" / "fixtures" / "lingbot_vla_v2_6b" / "checkpoint_summary.json"
)
CONVERT_TOOL = TOOLS / "convert_weights.py"


def _load_tiny_helper():
    """Load the tool-side tiny checkpoint helper without a package import."""
    spec = importlib.util.spec_from_file_location(
        "lingbot_tiny_checkpoint", TOOLS / "_tiny_checkpoint.py"
    )
    module = importlib.util.module_from_spec(spec)
    # ``from __future__ import annotations`` makes dataclass inspect the
    # defining module, so it must be visible in sys.modules while executing.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[spec.name]
        raise
    return module


_tiny = _load_tiny_helper()
TinyCheckpointDims = _tiny.TinyCheckpointDims
build_tiny_checkpoint = _tiny.build_tiny_checkpoint


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads(CHECKPOINT_SUMMARY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tiny_state() -> dict[str, torch.Tensor]:
    return build_tiny_checkpoint(
        TinyCheckpointDims(layers=2, hidden_size=64, seed=0)
    )


@pytest.fixture(scope="module")
def fused_expert_keys(tiny_state) -> list[str]:
    return [
        key for key in tiny_state if classify_key(key) == RULE_FUSED_EXPERT
    ]


def test_real_checkpoint_keys_all_classify(summary):
    tensors = summary["tensors"]
    plan = LingbotWeightMap().plan(tensors)

    # Pinned safetensors summary: one representative layer plus the vision,
    # embedding and action-head tensors.
    assert plan.counts == {
        RULE_BACKBONE: 31,
        RULE_ACTION_EXPERT: 19,
        RULE_FUSED_EXPERT: 3,
        RULE_ACTION_HEAD: 10,
    }
    assert plan.optional_keys == ()
    assert classify_key(
        "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.experts.gate_proj"
    ) == RULE_FUSED_EXPERT
    assert classify_key(
        "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.shared_expert.up_proj.weight"
    ) == RULE_ACTION_EXPERT
    assert classify_key(
        "model.qwenvl_with_expert.qwenvl.model.visual.merger.linear_fc1.weight"
    ) == RULE_BACKBONE
    assert classify_key("model.action_time_mlp_out.bias") == RULE_ACTION_HEAD


def test_real_fused_expert_tensors_are_3d(summary):
    for key, shape in summary["tensors"].items():
        if classify_key(key) == RULE_FUSED_EXPERT:
            assert len(shape) == 3, key


def test_full_36_layer_expert_stack_classifies(summary):
    template = [
        key for key in summary["tensors"] if ".layers.0." in key
    ]
    assert template

    keys = {
        key.replace(".layers.0.", f".layers.{layer}.")
        for layer in range(36)
        for key in template
    }
    plan = LingbotWeightMap().plan(keys)

    assert plan.counts[RULE_FUSED_EXPERT] == 36 * 3
    # Every MoE layer carries 18 non-fused action-expert tensors: the AdaNorm
    # pairs, attention, router, shared expert and correction bias.
    assert plan.counts[RULE_ACTION_EXPERT] == 36 * 18
    assert plan.counts[RULE_BACKBONE] == 36 * 8


def test_tiny_checkpoint_has_every_section(tiny_state):
    plan = LingbotWeightMap().plan(tiny_state)
    assert plan.counts == {
        RULE_BACKBONE: 50,
        RULE_ACTION_EXPERT: 37,
        RULE_FUSED_EXPERT: 6,
        RULE_ACTION_HEAD: 10,
    }


def test_ep1_keeps_fused_experts_whole(tiny_state, fused_expert_keys):
    engine, plan = LingbotWeightMap(ep_size=1).hf_to_engine(tiny_state)

    assert len(fused_expert_keys) == 6
    for key in fused_expert_keys:
        assert key in engine
        assert torch.equal(engine[key], tiny_state[key])
        assert engine[key].shape == tiny_state[key].shape
        assert engine[key].ndim == 3
    assert not any(split_virtual_expert_key(key) for key in engine)
    assert plan.counts[RULE_FUSED_EXPERT] == 6
    assert plan.ep_size == 1


def test_reverse_direction_keeps_ep1_names(tiny_state):
    engine, _ = LingbotWeightMap(ep_size=1).hf_to_engine(tiny_state)
    restored, plan = LingbotWeightMap(ep_size=1).engine_to_hf(engine)

    assert set(restored) == set(tiny_state)
    assert plan.counts[RULE_FUSED_EXPERT] == 6
    for key, tensor in tiny_state.items():
        assert torch.equal(restored[key], tensor)


def test_tiny_roundtrip_is_exact(tiny_state):
    result = roundtrip_hf_state_dict(tiny_state, ep_size=1)

    assert result.exact is True
    assert result.tensor_count == len(tiny_state)
    assert result.max_abs_diff == 0.0
    assert result.dropped_optional == ()
    assert result.ep_size == 1


def test_optional_heads_are_dropped_not_copied(tiny_state):
    state = dict(tiny_state)
    optional_keys = (
        "model.depth_align_head.weight",
        "model.future_video_align_head.bias",
    )
    state[optional_keys[0]] = torch.randn(7)
    state[optional_keys[1]] = torch.randn(7)

    engine, plan = LingbotWeightMap().hf_to_engine(state)
    assert all(key not in engine for key in optional_keys)
    assert plan.optional_keys == tuple(sorted(optional_keys))

    result = roundtrip_hf_state_dict(state, ep_size=1)
    assert result.exact is True
    assert result.dropped_optional == tuple(sorted(optional_keys))


def test_unknown_keys_fail_loudly():
    with pytest.raises(UnknownWeightKeyError, match="unmapped"):
        classify_key("model.not_a_checkpoint_section.weight")
    with pytest.raises(UnknownWeightKeyError, match="expected one of"):
        classify_key(
            "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.experts.mystery"
        )
    with pytest.raises(UnknownWeightKeyError, match="unmapped"):
        LingbotWeightMap().hf_to_engine(
            {"model.not_a_checkpoint_section.weight": torch.randn(2)}
        )


def test_non_tensor_value_fails_loudly():
    with pytest.raises(WeightMapError, match="must be a tensor"):
        LingbotWeightMap().hf_to_engine({"model.state_proj.weight": 1.0})


def test_ep2_reserved_split_and_merge(tiny_state, fused_expert_keys):
    engine = build_engine_state_dict(tiny_state, ep_size=2)

    assert not any(
        key in engine for key in fused_expert_keys
    ), "EP>1 must use virtual shard keys"
    assert sum(
        1 for key in engine if key.endswith("__ep0")
    ) == len(fused_expert_keys)

    for key in fused_expert_keys:
        shard0 = engine[f"{key}__ep0"]
        shard1 = engine[f"{key}__ep1"]
        assert shard0.shape[0] == tiny_state[key].shape[0] // 2
        assert torch.equal(
            torch.cat([shard0, shard1], dim=0), tiny_state[key]
        )

    restored, _ = LingbotWeightMap(ep_size=2).engine_to_hf(engine)
    assert set(restored) == set(tiny_state)
    for key in fused_expert_keys:
        assert torch.equal(restored[key], tiny_state[key])


def test_ep2_roundtrip_is_exact(tiny_state):
    result = roundtrip_hf_state_dict(tiny_state, ep_size=2)

    assert result.exact is True
    assert result.max_abs_diff == 0.0
    assert result.ep_size == 2
    assert result.tensor_count == len(tiny_state)


def test_ep2_rejects_indivisible_expert_count():
    state = build_tiny_checkpoint(
        TinyCheckpointDims(layers=1, hidden_size=32, num_experts=31)
    )
    with pytest.raises(ExpertShardError, match="not divisible"):
        LingbotWeightMap(ep_size=2).hf_to_engine(state)


def test_ep2_rejects_missing_shards(tiny_state, fused_expert_keys):
    engine = build_engine_state_dict(tiny_state, ep_size=2)
    del engine[f"{fused_expert_keys[0]}__ep1"]

    with pytest.raises(ExpertShardError, match="missing shards"):
        LingbotWeightMap(ep_size=2).engine_to_hf(engine)


def test_virtual_key_is_rejected_at_ep1(tiny_state, fused_expert_keys):
    engine = build_engine_state_dict(tiny_state, ep_size=2)
    single_rank = {
        key: tensor
        for key, tensor in engine.items()
        if not key.endswith("__ep1")
    }
    with pytest.raises(ExpertShardError, match="only valid for EP>1"):
        LingbotWeightMap(ep_size=1).engine_to_hf(single_rank)


def test_action_head_mapping_is_identity(tiny_state):
    modules = (
        "state_proj",
        "action_in_proj",
        "action_out_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
    )
    engine, _ = LingbotWeightMap().hf_to_engine(tiny_state)
    for module in modules:
        for suffix in ("weight", "bias"):
            key = f"model.{module}.{suffix}"
            assert classify_key(key) == RULE_ACTION_HEAD
            assert torch.equal(engine[key], tiny_state[key])
    # The checkpoint projection widths stay at 55 and the hidden width is the
    # expert width, not the Qwen3-VL backbone width.
    assert engine["model.action_in_proj.weight"].shape == (64, 55)
    assert engine["model.action_out_proj.weight"].shape == (55, 64)


def test_conversion_cli_roundtrip(tmp_path):
    output_dir = tmp_path / "roundtrip"
    completed = subprocess.run(
        [
            sys.executable,
            str(CONVERT_TOOL),
            "--tiny",
            "--layers",
            "2",
            "--hidden-size",
            "64",
            "--roundtrip",
            "--out",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "PASS" in completed.stdout

    report = json.loads(
        (output_dir / "conversion_report.json").read_text(encoding="utf-8")
    )
    assert report["plan"]["counts"] == {
        RULE_BACKBONE: 50,
        RULE_ACTION_EXPERT: 37,
        RULE_FUSED_EXPERT: 6,
        RULE_ACTION_HEAD: 10,
        RULE_OPTIONAL: 0,
    }
    assert report["roundtrip"]["exact"] is True
    assert report["roundtrip"]["max_abs_diff"] == 0.0

    engine_state = load_file(
        str(output_dir / "engine" / "model.safetensors")
    )
    restored_state = load_file(
        str(output_dir / "roundtrip_hf" / "model.safetensors")
    )
    assert set(engine_state) == set(restored_state)
    assert len(engine_state) == 103
    for key in engine_state:
        assert torch.equal(engine_state[key], restored_state[key])


def test_conversion_cli_engine_to_hf(tmp_path):
    _ = subprocess.run(
        [
            sys.executable,
            str(CONVERT_TOOL),
            "--tiny",
            "--layers",
            "1",
            "--hidden-size",
            "32",
            "--out",
            str(tmp_path / "source"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    engine_dir = tmp_path / "source" / "engine"

    completed = subprocess.run(
        [
            sys.executable,
            str(CONVERT_TOOL),
            "--source",
            str(engine_dir),
            "--direction",
            "engine-to-hf",
            "--out",
            str(tmp_path / "reverse"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "PASS" in completed.stdout
    converted = load_file(
        str(tmp_path / "reverse" / "hf" / "model.safetensors")
    )
    assert len(converted) > 0
    assert "model.state_proj.weight" in converted


def test_ep1_engine_to_hf_optional_key_is_rejected(tiny_state):
    engine, _ = LingbotWeightMap().hf_to_engine(tiny_state)
    engine = dict(engine)
    engine["model.depth_align_head.weight"] = torch.randn(4)

    with pytest.raises(WeightMapError, match="must not appear"):
        LingbotWeightMap().engine_to_hf(engine)
