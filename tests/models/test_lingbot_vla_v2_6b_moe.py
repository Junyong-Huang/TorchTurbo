"""Token-MoE tests for the LingBot-VLA-V2 action expert.

The tests exercise the MoE block against an independent transcription of the
official ``Qwen2TokenMoeBlock`` math: fp32 router logits, sigmoid/softmax
scores, bias-only top-k selection, normalized routed weights scaled by
``routed_scaling_factor`` and a shared expert added to every token.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (
    LingbotVLAV2Config,
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.moe import (
    EXPERT_PARALLEL_SHARD_DIMS,
    MOE_BACKEND_EAGER,
    MOE_BACKEND_FUSED,
    ExpertParallelLayout,
    LingbotTokenMoe,
    build_action_expert_mlp,
    is_token_moe_layer,
    resolve_moe_backend,
)

ROOT = Path(__file__).resolve().parents[2]
HF_CONFIG = ROOT / "hf" / "lingbot-vla-v2-6b" / "config.json"
CHECKPOINT_SUMMARY = (
    ROOT / "tests" / "fixtures" / "lingbot_vla_v2_6b" / "checkpoint_summary.json"
)

EXPERT_LAYER_PREFIX = (
    "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp."
)


def tiny_config(**overrides) -> LingbotVLAV2Config:
    """Build a small VLA config carrying the token-MoE fields."""
    text_config = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "rope_scaling": {
            "rope_type": "default",
            "mrope_section": [2, 2, 2],
            "mrope_interleaved": True,
        },
        "dtype": "float32",
    }
    vision_config = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 16,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [0],
        "dtype": "float32",
    }
    kwargs = {
        "text_config": text_config,
        "vision_config": vision_config,
        "dtype": "float32",
        "expert_hidden_size": 16,
        "token_moe_intermediate_size": 8,
        "token_shared_intermediate_size": 8,
        "num_experts": 4,
        "moe_top_k": 2,
        "router_activation": "sigmoid",
        "routed_scaling_factor": 4.0,
        "use_shared_expert_gate": False,
        "num_action_expert_layers": 2,
        "moe_layers": (0, 1),
    }
    kwargs.update(overrides)
    return LingbotVLAV2Config(**kwargs)


def build_block(config: LingbotVLAV2Config, layer_idx: int = 0, seed: int = 0):
    torch.manual_seed(seed)
    return LingbotTokenMoe(config, layer_idx=layer_idx)


def reference_route(
    block: LingbotTokenMoe, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent router transcription of the official MoE block."""
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = F.linear(flat.float(), block.gate.weight.float())
    if block.router_activation == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = F.softmax(logits, dim=1, dtype=torch.float)
    scores_for_choice = scores + block.e_score_correction_bias.unsqueeze(0)
    _, selected = torch.topk(scores_for_choice, block.top_k, dim=-1)
    weights = scores.gather(1, selected)
    if block.norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * block.routed_scaling_factor
    return weights, selected, logits


def reference_expert(
    block: LingbotTokenMoe, expert_idx: int, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Compute one routed expert directly from the fused tensors."""
    gate = F.linear(hidden_states, block.experts.gate_proj[expert_idx])
    up = F.linear(hidden_states, block.experts.up_proj[expert_idx])
    return F.linear(F.silu(gate) * up, block.experts.down_proj[expert_idx])


def reference_forward(
    block: LingbotTokenMoe, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Full reference forward, independent of the block expert loop."""
    batch_size, sequence_length, hidden_size = hidden_states.shape
    flat = hidden_states.reshape(-1, hidden_size)
    weights, selected, _ = reference_route(block, hidden_states)
    output = torch.zeros_like(flat)
    for token in range(flat.shape[0]):
        for slot in range(selected.shape[1]):
            expert_idx = int(selected[token, slot])
            expert_output = reference_expert(
                block, expert_idx, flat[token : token + 1]
            )
            output[token] += expert_output[0] * weights[token, slot]
    shared = block.shared_expert(flat)
    if block.shared_expert_gate is not None:
        shared = torch.sigmoid(block.shared_expert_gate(flat)) * shared
    output = output + shared
    return output.reshape(batch_size, sequence_length, hidden_size)


def test_build_action_expert_mlp_selects_moe_layers():
    config = tiny_config(num_action_expert_layers=3, moe_layers=(0, 2))
    assert is_token_moe_layer(config, 0)
    assert not is_token_moe_layer(config, 1)
    assert isinstance(build_action_expert_mlp(config, 0), LingbotTokenMoe)
    assert isinstance(build_action_expert_mlp(config, 2), LingbotTokenMoe)
    with pytest.raises(ValueError, match="not a token-MoE layer"):
        build_action_expert_mlp(config, 1)


def test_router_selects_topk_sigmoid_scores():
    block = build_block(tiny_config())
    hidden = torch.randn(2, 5, 16)

    weights, selected, logits = block.route(hidden)
    expected_weights, expected_selected, expected_logits = reference_route(
        block, hidden
    )

    assert logits.shape == (10, 4)
    assert torch.equal(selected, expected_selected)
    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(logits, expected_logits, atol=1e-6)
    assert selected.shape == (10, 2)


def test_router_keeps_topk_entries_unique_and_in_range():
    block = build_block(tiny_config())
    _, selected, _ = block.route(torch.randn(3, 7, 16))

    assert selected.min().item() >= 0
    assert selected.max().item() < block.num_experts
    sorted_indices = torch.sort(selected, dim=-1).values
    assert not torch.any(sorted_indices[:, 1:] == sorted_indices[:, :-1])


def test_routed_scaling_applies_after_normalization():
    block = build_block(tiny_config(routed_scaling_factor=4.0))
    weights, _, _ = block.route(torch.randn(4, 3, 16))

    row_sums = weights.sum(dim=-1)
    assert torch.allclose(
        row_sums, torch.full_like(row_sums, 4.0), atol=1e-5
    )
    # Unnormalized sigmoid scores are below 1, so scaled weights stay <= 4.
    assert torch.all(weights <= 4.0 + 1e-5)


def test_router_bias_changes_selection_not_scores():
    block = build_block(tiny_config())
    with torch.no_grad():
        block.e_score_correction_bias.copy_(
            torch.tensor([0.0, 0.0, 0.0, 10.0])
        )
    hidden = torch.randn(1, 6, 16)
    weights, selected, _ = block.route(hidden)

    # The biased expert is always selected, but the weight uses the unbiased
    # sigmoid score of the selected expert.
    assert torch.all((selected == 3).any(dim=-1))
    expected_weights, expected_selected, _ = reference_route(block, hidden)
    assert torch.equal(selected, expected_selected)
    assert torch.allclose(weights, expected_weights, atol=1e-6)


def test_softmax_router_selects_topk_softmax_scores():
    block = build_block(tiny_config(router_activation="softmax"))
    hidden = torch.randn(2, 4, 16)
    weights, selected, logits = block.route(hidden)
    expected_weights, expected_selected, _ = reference_route(block, hidden)

    assert torch.equal(selected, expected_selected)
    assert torch.allclose(weights, expected_weights, atol=1e-6)
    row_sums = F.softmax(logits, dim=-1).sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)


def test_expert_and_shared_parameter_shapes():
    block = build_block(tiny_config())
    assert block.gate.weight.shape == (4, 16)
    assert block.experts.gate_proj.shape == (4, 8, 16)
    assert block.experts.up_proj.shape == (4, 8, 16)
    assert block.experts.down_proj.shape == (4, 16, 8)
    assert block.shared_expert.gate_proj.weight.shape == (8, 16)
    assert block.shared_expert.up_proj.weight.shape == (8, 16)
    assert block.shared_expert.down_proj.weight.shape == (16, 8)
    assert block.e_score_correction_bias.shape == (4,)


def test_expert_shapes_match_checkpoint_fixture():
    tensors = json.loads(CHECKPOINT_SUMMARY.read_text())["tensors"]
    checkpoint_shapes = {
        name[len(EXPERT_LAYER_PREFIX) :]: shape
        for name, shape in tensors.items()
        if name.startswith(EXPERT_LAYER_PREFIX)
    }
    config = load_vla_config(
        HF_CONFIG, num_layers=2, num_vision_layers=1
    )
    block = build_block(config)
    state_dict = block.state_dict()

    for name, shape in checkpoint_shapes.items():
        assert name in state_dict, f"missing checkpoint module key mlp.{name}"
        assert list(state_dict[name].shape) == shape, name

    assert list(state_dict["gate.weight"].shape) == [32, 768]
    assert list(state_dict["experts.gate_proj"].shape) == [32, 512, 768]
    assert list(state_dict["experts.down_proj"].shape) == [32, 768, 512]
    assert list(state_dict["shared_expert.down_proj.weight"].shape) == [768, 704]


def test_forward_matches_independent_reference():
    block = build_block(tiny_config(), seed=7)
    hidden = torch.randn(2, 5, 16)

    output, router_logits = block(hidden)
    expected = reference_forward(block, hidden)

    assert output.shape == hidden.shape
    assert router_logits.shape == (10, 4)
    assert torch.allclose(output, expected, atol=1e-6)


def test_forward_with_shared_expert_gate():
    block = build_block(tiny_config(use_shared_expert_gate=True), seed=3)
    hidden = torch.randn(1, 4, 16)

    output, _ = block(hidden)
    expected = reference_forward(block, hidden)

    assert block.shared_expert_gate.weight.shape == (1, 16)
    assert "shared_expert_gate.weight" in block.state_dict()
    assert torch.allclose(output, expected, atol=1e-6)


def test_forward_backward_reaches_router_and_experts():
    block = build_block(tiny_config())
    hidden = torch.randn(2, 6, 16, requires_grad=True)

    output, router_logits = block(hidden)
    (output.pow(2).mean() + router_logits.pow(2).mean()).backward()

    assert hidden.grad is not None
    assert block.gate.weight.grad is not None
    assert block.experts.gate_proj.grad is not None
    assert block.experts.up_proj.grad is not None
    assert block.experts.down_proj.grad is not None
    assert block.shared_expert.gate_proj.weight.grad is not None
    assert block.shared_expert.up_proj.weight.grad is not None
    assert block.shared_expert.down_proj.weight.grad is not None


def test_expert_parallel_layout_is_ep1_and_reserves_sharding():
    block = build_block(tiny_config())

    assert block.num_local_experts == 4
    assert block.local_expert_indices == (0, 1, 2, 3)
    assert block.expert_parallel.ep_size == 1
    assert EXPERT_PARALLEL_SHARD_DIMS == {
        "gate_proj": 0,
        "up_proj": 0,
        "down_proj": 0,
    }

    layout = block.shard_experts(ep_size=1, ep_rank=0)
    assert isinstance(layout, ExpertParallelLayout)
    with pytest.raises(NotImplementedError, match="EP>1"):
        block.shard_experts(ep_size=2, ep_rank=0)
    with pytest.raises(NotImplementedError, match="Expert parallel > 1"):
        ExpertParallelLayout(num_experts=4, ep_size=2, ep_rank=1)


def test_config_validation_rejects_invalid_moe_fields():
    with pytest.raises(ValueError, match="router_activation"):
        build_block(tiny_config(router_activation="relu"))
    with pytest.raises(ValueError, match="moe_implementation"):
        build_block(tiny_config(moe_implementation="marlin"))
    with pytest.raises(ValueError, match="top_k"):
        build_block(tiny_config(moe_top_k=5))


def test_model_exposes_action_expert_moe_factory():
    model = TurboLingbotVLAV2ForConditionalGeneration(tiny_config())

    block = model.model.build_action_expert_mlp(0)
    assert isinstance(block, LingbotTokenMoe)
    assert block.layer_idx == 0
    assert block.num_experts == 4


def test_resolve_moe_backend_falls_back_on_cpu():
    cpu = torch.device("cpu")
    cuda = torch.device("cuda")

    assert resolve_moe_backend(MOE_BACKEND_EAGER, cpu) == MOE_BACKEND_EAGER
    assert resolve_moe_backend(MOE_BACKEND_FUSED, cpu) == MOE_BACKEND_EAGER
    assert resolve_moe_backend(MOE_BACKEND_FUSED, cuda) == MOE_BACKEND_FUSED
    assert resolve_moe_backend(MOE_BACKEND_EAGER, cuda) == MOE_BACKEND_EAGER
    with pytest.raises(ValueError, match="moe_implementation"):
        resolve_moe_backend("marlin", cpu)


def test_cpu_fused_request_uses_reference_backend():
    fused_config = tiny_config(moe_implementation="fused")
    block = build_block(fused_config)
    eager_block = build_block(tiny_config(moe_implementation="eager"))
    hidden = torch.randn(2, 4, 16)

    assert block.moe_implementation == MOE_BACKEND_FUSED
    assert block.backend_for(torch.device("cpu")) == MOE_BACKEND_EAGER

    fused_output, fused_logits = block(hidden)
    eager_output, eager_logits = eager_block(hidden)
    assert torch.allclose(fused_output, eager_output, atol=1e-7)
    assert torch.allclose(fused_logits, eager_logits, atol=1e-7)
    assert torch.allclose(fused_output, reference_forward(block, hidden), atol=1e-6)


def test_fused_group_gemm_path_is_reserved_for_gpu():
    block = build_block(tiny_config(moe_implementation="fused"))
    hidden = torch.randn(1, 3, 16)
    weights, selected, _ = block.route(hidden)
    with pytest.raises(NotImplementedError, match="GPU L3/L4"):
        block._fused_expert_forward(
            hidden.reshape(-1, 16), weights, selected
        )


def test_config_matches_official_moe_fields():
    config = load_vla_config(HF_CONFIG, num_layers=2, num_vision_layers=1)

    assert config.num_action_expert_layers == 36
    assert config.moe_layers == tuple(range(36))
    assert config.num_experts == 32
    assert config.moe_top_k == 4
    assert config.router_activation == "sigmoid"
    assert config.routed_scaling_factor == 4.0
    assert config.moe_implementation == "fused"
    assert config.norm_topk_prob is True
    assert config.expert_hidden_size == 768
    assert config.token_moe_intermediate_size == 512
    assert config.token_shared_intermediate_size == 704
    assert config.use_shared_expert_gate is False


def test_all_36_layers_build_at_checkpoint_prefix():
    config = tiny_config(
        num_action_expert_layers=36, moe_layers=tuple(range(36))
    )

    class ExpertStack(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Module() for _ in range(36)]
            )
            for layer_idx in range(36):
                self.layers[layer_idx].mlp = build_action_expert_mlp(
                    config, layer_idx
                )

    stack = ExpertStack()
    checkpoint_root = "model.qwenvl_with_expert.qwen_expert.model"
    keys = {f"{checkpoint_root}.{name}" for name in stack.state_dict()}
    for layer_idx in range(36):
        prefix = f"{checkpoint_root}.layers.{layer_idx}.mlp"
        assert f"{prefix}.gate.weight" in keys
        assert f"{prefix}.experts.gate_proj" in keys
        assert f"{prefix}.experts.up_proj" in keys
        assert f"{prefix}.experts.down_proj" in keys
        assert f"{prefix}.shared_expert.down_proj.weight" in keys
        assert f"{prefix}.e_score_correction_bias" in keys
        assert stack.layers[layer_idx].mlp.layer_idx == layer_idx
    assert sum(key.endswith(".mlp.gate.weight") for key in keys) == 36


def test_real_config_moe_parameter_count_matches_checkpoint():
    tensors = json.loads(CHECKPOINT_SUMMARY.read_text())["tensors"]
    checkpoint_elements = sum(
        int(torch.tensor(shape).prod().item())
        for name, shape in tensors.items()
        if name.startswith(EXPERT_LAYER_PREFIX)
    )
    config = load_vla_config(
        HF_CONFIG, num_layers=2, num_vision_layers=1
    )
    block = build_block(config)
    module_elements = sum(parameter.numel() for parameter in block.parameters())

    assert module_elements == checkpoint_elements
    assert block.e_score_correction_bias.numel() == 32


@pytest.mark.parametrize("scaling_factor", [4.0, 1.0])
def test_router_scaling_with_checkpoint_expert_count(scaling_factor):
    block = build_block(
        tiny_config(
            num_experts=32,
            moe_top_k=4,
            routed_scaling_factor=scaling_factor,
        )
    )
    weights, selected, _ = block.route(torch.randn(3, 5, 16))

    assert selected.shape == (15, 4)
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.full((15,), scaling_factor),
        atol=1e-5,
    )


def test_norm_topk_prob_disabled_keeps_raw_scores():
    block = build_block(
        tiny_config(num_experts=32, moe_top_k=4, norm_topk_prob=False)
    )
    hidden = torch.randn(2, 4, 16)
    weights, selected, router_logits = block.route(hidden)

    scores = torch.sigmoid(router_logits)
    expected = scores.gather(1, selected) * block.routed_scaling_factor
    assert torch.allclose(weights, expected, atol=1e-6)
    # Without renormalization every selected weight is one raw sigmoid score
    # times the scaling factor, so each entry stays below the scaling factor
    # and the row sum is not pinned to it.
    assert torch.all(weights < block.routed_scaling_factor)
    assert not torch.allclose(
        weights.sum(dim=-1),
        torch.full((weights.shape[0],), block.routed_scaling_factor),
        atol=1e-3,
    )


def test_router_softmax_with_checkpoint_expert_count():
    block = build_block(
        tiny_config(num_experts=32, moe_top_k=4, router_activation="softmax")
    )
    hidden = torch.randn(2, 4, 16)
    weights, selected, router_logits = block.route(hidden)

    scores = F.softmax(router_logits, dim=-1)
    expected_selected = torch.topk(scores, 4, dim=-1).indices
    assert torch.equal(selected, expected_selected)
    assert torch.allclose(
        weights.sum(dim=-1), torch.full((8,), 4.0), atol=1e-5
    )


def test_forward_is_deterministic_and_finite():
    block = build_block(tiny_config())
    block.eval()
    hidden = torch.randn(2, 3, 16)

    with torch.no_grad():
        first_output, first_logits = block(hidden)
        second_output, second_logits = block(hidden)

    assert torch.equal(first_output, second_output)
    assert torch.equal(first_logits, second_logits)
    assert torch.isfinite(first_output).all()
    assert torch.isfinite(first_logits).all()


def test_e_score_correction_bias_is_a_checkpoint_buffer():
    block = build_block(tiny_config(num_experts=32, moe_top_k=4))
    state_dict = block.state_dict()

    assert "e_score_correction_bias" in state_dict
    assert state_dict["e_score_correction_bias"].shape == (32,)
    assert state_dict["e_score_correction_bias"].dtype == torch.float32


def test_cpu_fallback_backward_reaches_routed_experts():
    block = build_block(tiny_config(moe_implementation="fused"))
    hidden = torch.randn(2, 4, 16, requires_grad=True)

    output, _ = block(hidden)
    output.pow(2).mean().backward()

    for parameter in (
        block.gate.weight,
        block.experts.gate_proj,
        block.experts.up_proj,
        block.experts.down_proj,
        block.shared_expert.gate_proj.weight,
        block.shared_expert.up_proj.weight,
        block.shared_expert.down_proj.weight,
    ):
        assert parameter.grad is not None
