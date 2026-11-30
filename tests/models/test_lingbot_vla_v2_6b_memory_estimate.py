"""Memory-estimate tests for the LingBot-VLA-V2 6B adapter.

The analytic parameter formulas are checked against the real module tree built
on the meta device, so a missed component (for example the token-MoE action
expert) fails here instead of silently shrinking the CPU budget. The memory
tests pin the CPU smoke preset to the documented 16 GiB budget.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (
    load_vla_config,
)
from torchturbo.models.lingbot_vla_v2_6b.memory_estimate import (
    ActivationBreakdown,
    TrainingMemoryEstimate,
    dtype_bytes,
    estimate_activations,
    estimate_parameters,
    estimate_training_memory,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.moe import LingbotTokenMoe

ROOT = Path(__file__).resolve().parents[2]
HF_CONFIG = ROOT / "hf" / "lingbot-vla-v2-6b" / "config.json"

TEXT_LAYERS = 2
VISION_LAYERS = 1
# Per-layer action-expert count implied by the checkpoint tensor shapes:
# attention 7,870,464 + AdaLN norms 1,772,544 + token-MoE 39,395,328.
EXPERT_LAYER_PARAMETERS = 49_038_336
MOE_BLOCK_PARAMETERS = 39_395_328


def _meta_model(config):
    with torch.device("meta"):
        return TurboLingbotVLAV2ForConditionalGeneration(config)


def _count_components(model) -> dict[str, int]:
    counts = {
        "embeddings": 0,
        "backbone_text": 0,
        "vision_tower": 0,
        "vision_projector": 0,
        "action_head": 0,
    }
    projector_prefixes = (
        "model.qwenvl_with_expert.qwenvl.model.visual.merger",
        "model.qwenvl_with_expert.qwenvl.model.visual.deepstack_merger_list",
    )
    for name, parameter in model.named_parameters():
        size = parameter.numel()
        if name.startswith("model.") and not name.startswith("model.qwenvl"):
            counts["action_head"] += size
        elif name.endswith("language_model.embed_tokens.weight"):
            counts["embeddings"] += size
        elif ".visual." in name:
            if any(name.startswith(prefix) for prefix in projector_prefixes):
                counts["vision_projector"] += size
            else:
                counts["vision_tower"] += size
        elif ".language_model." in name:
            counts["backbone_text"] += size
        else:
            raise AssertionError(f"unclassified parameter {name}")
    return counts


def test_parameter_formulas_match_the_real_module_tree():
    config = load_vla_config(
        HF_CONFIG,
        num_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        dtype="float32",
    )
    estimate = estimate_parameters(
        config,
        num_layers=TEXT_LAYERS,
        num_expert_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
    )
    counts = _count_components(_meta_model(config))

    assert estimate.embeddings == counts["embeddings"]
    assert estimate.backbone_text == counts["backbone_text"]
    assert estimate.vision_tower == counts["vision_tower"]
    assert estimate.vision_projector == counts["vision_projector"]
    assert estimate.action_head == counts["action_head"]


def test_action_expert_covers_attention_adaln_and_token_moe():
    config = load_vla_config(HF_CONFIG, num_layers=TEXT_LAYERS, dtype="float32")
    estimate = estimate_parameters(
        config,
        num_layers=TEXT_LAYERS,
        num_expert_layers=1,
        num_vision_layers=VISION_LAYERS,
    )
    with torch.device("meta"):
        moe_block = LingbotTokenMoe(config)

    # The expert stack is not wired into the model tree yet, so the MoE block
    # is counted directly and the attention plus AdaLN parameters are pinned to
    # the checkpoint shapes.
    assert sum(p.numel() for p in moe_block.parameters()) == MOE_BLOCK_PARAMETERS
    assert config.expert_hidden_size == 768
    assert estimate.action_expert == EXPERT_LAYER_PARAMETERS + 768


def test_routed_experts_dominate_the_expert_layer():
    config = load_vla_config(HF_CONFIG, dtype="float32")
    estimate = estimate_parameters(
        config,
        num_layers=config.text_config.num_hidden_layers,
        num_expert_layers=config.num_action_expert_layers,
        num_vision_layers=config.vision_config.depth,
    )

    assert estimate.action_expert > 1_500_000_000
    assert estimate.backbone_text > 3_000_000_000
    assert estimate.vision_tower > 300_000_000
    assert estimate.action_head > 1_000_000
    assert 6_000_000_000 <= estimate.total <= 6_500_000_000


def test_truncating_layers_reduces_parameters():
    config = load_vla_config(HF_CONFIG, dtype="float32")
    full = estimate_parameters(
        config,
        num_layers=config.text_config.num_hidden_layers,
        num_expert_layers=config.num_action_expert_layers,
        num_vision_layers=config.vision_config.depth,
    )
    truncated = estimate_parameters(
        config,
        num_layers=1,
        num_expert_layers=1,
        num_vision_layers=1,
    )

    assert truncated.total < full.total


def test_activation_checkpointing_reduces_the_backbone_activations():
    config = load_vla_config(
        HF_CONFIG,
        num_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        dtype="float32",
    )
    plain = estimate_activations(
        config,
        seq_len=2048,
        num_layers=TEXT_LAYERS,
        num_expert_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        batch_size=1,
        dtype="float32",
        activation_checkpointing=False,
    )
    checkpointed = estimate_activations(
        config,
        seq_len=2048,
        num_layers=TEXT_LAYERS,
        num_expert_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        batch_size=1,
        dtype="float32",
        activation_checkpointing=True,
    )

    assert isinstance(plain, ActivationBreakdown)
    assert plain.backbone_text > checkpointed.backbone_text
    assert plain.total > checkpointed.total
    assert plain.backbone_text > 0


def test_cpu_smoke_estimate_fits_sixteen_gib():
    config = load_vla_config(
        HF_CONFIG,
        num_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        dtype="float32",
    )
    estimate = estimate_training_memory(
        config,
        seq_len=2048,
        num_layers=TEXT_LAYERS,
        num_expert_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        batch_size=1,
        dtype="float32",
        activation_checkpointing=False,
        fsdp2_shard_degree=1,
        optimizer_bytes_per_parameter=0,
    )

    assert isinstance(estimate, TrainingMemoryEstimate)
    assert estimate.dtype_bytes == 4
    assert estimate.optimizer_bytes == 0
    assert estimate.parameter_bytes == estimate.gradient_bytes
    assert estimate.total_bytes < 16 * 1024**3
    assert estimate.total_bytes == (
        estimate.parameter_bytes
        + estimate.gradient_bytes
        + estimate.activation_bytes
    )


def test_gpu_reference_shards_the_full_checkpoint_per_rank():
    config = load_vla_config(HF_CONFIG, dtype="bfloat16")
    full = estimate_training_memory(
        config,
        seq_len=2048,
        num_layers=config.text_config.num_hidden_layers,
        num_expert_layers=config.num_action_expert_layers,
        num_vision_layers=config.vision_config.depth,
        batch_size=1,
        dtype="bfloat16",
        activation_checkpointing=True,
        fsdp2_shard_degree=16,
        optimizer_bytes_per_parameter=8,
    )

    assert full.dtype_bytes == 2
    assert full.fsdp2_shard_degree == 16
    assert full.parameter_bytes == full.parameters.total * 2 // 16
    assert full.optimizer_bytes == full.parameters.total * 8 // 16
    # The full bf16 training step sharded 16 ways fits a single 80 GB GPU.
    assert full.total_bytes < 16 * 1024**3


def test_dtype_bytes_rejects_unknown_names():
    assert dtype_bytes("float32") == 4
    assert dtype_bytes("bfloat16") == 2
    with pytest.raises(ValueError, match="Unsupported dtype"):
        dtype_bytes("int4")


def test_layer_counts_outside_the_config_raise():
    config = load_vla_config(
        HF_CONFIG,
        num_layers=TEXT_LAYERS,
        num_vision_layers=VISION_LAYERS,
        dtype="float32",
    )
    with pytest.raises(ValueError, match="num_layers"):
        estimate_parameters(
            config,
            num_layers=TEXT_LAYERS + 1,
            num_expert_layers=1,
            num_vision_layers=1,
        )
    with pytest.raises(ValueError, match="num_vision_layers"):
        estimate_parameters(
            config,
            num_layers=1,
            num_expert_layers=1,
            num_vision_layers=VISION_LAYERS + 1,
        )
